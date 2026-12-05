/*
 * LingBot-VLA-V2 on HIP, as the upstream PyTorch policy runs it
 * (lingbotvla/models/vla/lingbot_vla/modeling_lingbot_vla_v2.py through
 * deploy/lingbot_vla_v2_policy.py, bf16).
 *
 * Prefix: Qwen3-VL-4B over [vision_start, 64 image tokens, vision_end] per view,
 * the prompt, then 16 learned query rows (current depth/video, future
 * depth/video: fixed at load). Causal attention, interleaved M-RoPE, deepstack
 * into LM layers 0..2. Every layer keeps its post-RoPE K and raw V.
 *
 * Suffix: a 36-layer Qwen2 action expert over 51 rows (state, then 50 actions)
 * whose layer l attends LM layer l's prefix K/V plus its own (the state row
 * sees the prefix and itself, the action rows everything). Layers: adaRMS
 * norms conditioned on the flow time's sinusoid, attention with q/k/v biases
 * and the LM's M-RoPE (no q/k norm), and a sigmoid-routed MoE (32 experts, top
 * 4, weights scaled 4.0) plus an ungated shared expert. Ten Euler steps from
 * t = 1 with t, dt and x_t in bf16, as the policy runs with bf16 state and
 * noise. State and actions are normalised with bounds_99_woclip quantiles.
 *
 * The vision and LM math is src/xr0.c's (llama.cpp's Qwen3-VL mmproj layout).
 * Routed experts run dense: one gate|up GEMM over all experts and one down GEMM
 * over the concatenated expert columns, with the routing weight (0 for experts
 * a row does not select) applied to the activation in between.
 *
 * Numeric contract: BF16 weights, BF16 activations into the GEMM, f32
 * accumulate; norms, RoPE, softmax and the residual stream stay f32.
 * VLA_HIP_EXPERT_I8=1 quantizes the expert's attention, routed and shared
 * expert GEMMs (not the router or the action projections).
 */
#include "lingbot_vla2_internal.h"

#include "gguf.h"
#include "vla_kernels.h"

#include <hip/hip_runtime_api.h>
#include <math.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#define CHECK_HIP(x)                                                                     \
    do {                                                                                 \
        hipError_t e_ = (x);                                                             \
        if (e_ != hipSuccess) {                                                          \
            fprintf(stderr, "vla-hip(lingbot_vla_v2): %s:%d %s: %s\n", __FILE__, __LINE__, \
                    #x, hipGetErrorString(e_));                                          \
            exit(3);                                                                     \
        }                                                                                \
    } while (0)

#define DM_SLACK ((size_t)512 << 10)
#define DM_SLACK_W ((size_t)64 << 10)
#define LB2_GRAPHS 4
#define KV_F32 6
#define KV_F64 12
#define KP "lingbot_vla_v2"
#define MAX_STEPS 32

typedef struct {
    void *p;
    float *scale;
    int grp;
} pw;

typedef struct {
    pw wqkv, wo, wfc1, wfc2;
    float *bqkv, *bo, *bfc1, *bfc2, *ln1w, *ln1b, *ln2w, *ln2b;
} vit_layer;

typedef struct {
    float *nw, *nb, *b1, *b2;
    pw w1, w2;
} merger;

typedef struct {
    pw wqkv, wo, wgu, wdown;
    float *attn_norm, *q_norm, *k_norm, *ffn_norm;
} lm_layer;

typedef struct {
    pw wqkv, wo, router, wgu, wdown, sgu, sdown;
    float *bqkv, *attn_norm, *ffn_norm, *moe_bias;
} ex_layer;

struct lb2_model {
    vla_hip_opts opts;
    gguf_file g, gm;
    hipStream_t stream;
    hipEvent_t ev[4];
    hipGraphExec_t graph[LB2_GRAPHS];
    int gkey[LB2_GRAPHS][3];
    unsigned gused[LB2_GRAPHS], gtick;

    int vit_h, vit_layers, vit_heads, vit_hd, vit_inter, patch, temporal, merge, side, grid;
    int n_patch, num_pos, patch_flat, merged, ntok, ds_idx[3];
    float vit_eps, vit_theta;
    int lm_h, lm_layers, n_q, n_kv, hd, lm_inter, vocab, sections[3];
    int image_token, vs_token, ve_token, eos_token, pad_token;
    float rms_eps, rope_base;
    int vit_flash;

    int eh, ex_layers, ex_q, ex_kv, ex_hd, n_exp, top_k, moe_i, sh_i;
    float ex_eps, route_scale;
    int ah, ad, adp, max_state, steps, nq_tok, rows; /* rows = 1 + ah */
    int slot_arm, slot_eff, n_arm, n_eff, n_raw;
    float st_q01[64], st_q99[64], ac_q01[64], ac_q99[64];
    float tsteps[MAX_STEPS], dt;
    int max_seq, max_views, expert_i8;

    pw patch_w;
    float *patch_b, *pos_rep, *cos_rep, *sin_rep;
    vit_layer *vit;
    merger mg[4];
    int *row, *col;
    lm_layer *lm;
    const uint16_t *tok_emb;
    float *h_query; /* [nq_tok][lm_h], bf16-rounded */
    ex_layer *ex;
    float *ex_norm;
    pw st_proj, ain, tin, tout, aout;
    float *st_b, *ain_b, *tout_b, *aout_b, *d_tb, *d_mod, *d_zero;

    int n_views, seq, n_img;

    uint16_t *d_patch, *d_vb, *d_vgelu, *d_mx, *d_mmid, *d_xb, *d_act, *d_bf, *d_abf;
    float *d_hv, *d_vqkv, *d_stash[3], *d_mf, *d_img_emb, *d_ds[3];
    float *d_h, *d_qkv, *d_q, *d_gu, *d_tmp, *d_scores;
    int32_t *d_pos, *d_img_idx, *d_dpos;
    size_t scores_floats, tmp_floats;
    float **d_ck, **d_cv; /* per layer: prefix rows then the 51 suffix rows */
    float *d_hh, *d_st, *d_ae, *d_mid, *d_x, *d_v, *d_state, *d_logit, *d_w;
    float *h_emb, *h_x;
};

/* ---------------------------------------------------------------------------- */

static void *dmalloc_s(size_t n, size_t slack) {
    void *p = NULL;
    CHECK_HIP(hipMalloc(&p, n + slack));
    CHECK_HIP(hipMemset(p, 0, n + slack));
    CHECK_HIP(hipDeviceSynchronize());
    return p;
}

static void *dmalloc(size_t n) { return dmalloc_s(n, DM_SLACK); }

static void *upload(const void *h, size_t n) {
    void *d = dmalloc_s(n, DM_SLACK_W);
    CHECK_HIP(hipMemcpy(d, h, n, hipMemcpyHostToDevice));
    return d;
}

static const gguf_tensor *need_g(const gguf_file *g, const char *name) {
    const gguf_tensor *t = gguf_find(g, name);
    if (!t) {
        fprintf(stderr, "vla-hip(lingbot_vla_v2): missing tensor %s\n", name);
        exit(2);
    }
    return t;
}

static float *host_f32(const gguf_file *g, const char *name, int64_t expect) {
    const gguf_tensor *t = need_g(g, name);
    if (expect && gguf_nelem(t) != expect) {
        fprintf(stderr, "vla-hip(lingbot_vla_v2): %s has %lld elements, expected %lld\n", name,
                (long long)gguf_nelem(t), (long long)expect);
        exit(2);
    }
    float *h = malloc((size_t)gguf_nelem(t) * 4);
    if (!h || gguf_read_f32(t, h))
        exit(2);
    return h;
}

static float *up_f32(const gguf_file *g, const char *name, int64_t expect) {
    const gguf_tensor *t = need_g(g, name);
    float *h = host_f32(g, name, expect);
    float *d = upload(h, (size_t)gguf_nelem(t) * 4);
    free(h);
    return d;
}

/* f32 vector of n zero-padded to np */
static float *up_f32_pad(const gguf_file *g, const char *name, int n, int np) {
    float *h = host_f32(g, name, n);
    float *p = calloc((size_t)np, 4);
    if (!p)
        exit(2);
    memcpy(p, h, (size_t)n * 4);
    float *d = upload(p, (size_t)np * 4);
    free(h);
    free(p);
    return d;
}

static int kv_floats(const gguf_kv *kv, float *dst, int n) {
    if (!kv || !kv->arr || (int)kv->arr_n != n)
        return -1;
    if (kv->arr_type == KV_F32) {
        const float *s = kv->arr;
        for (int i = 0; i < n; ++i)
            dst[i] = s[i];
        return 0;
    }
    if (kv->arr_type == KV_F64) {
        const double *s = kv->arr;
        for (int i = 0; i < n; ++i)
            dst[i] = (float)s[i];
        return 0;
    }
    return -1;
}

static uint16_t f32_to_bf16(float f) {
    uint32_t u;
    memcpy(&u, &f, 4);
    if ((u & 0x7fffffffu) > 0x7f800000u)
        return (uint16_t)((u >> 16) | 64);
    return (uint16_t)((u + (0x7fffu + ((u >> 16) & 1u))) >> 16);
}

static float bf16_to_f32(uint16_t b) {
    const uint32_t u = (uint32_t)b << 16;
    float f;
    memcpy(&f, &u, 4);
    return f;
}

static float bfr(float f) { return bf16_to_f32(f32_to_bf16(f)); }

/* BF16 as stored, or F16/F32 widened then rounded. The mmproj is F16. */
static uint16_t *up_bf16_cat(const gguf_file *g, const char *const *names, int n, int64_t in) {
    int64_t rows = 0;
    for (int i = 0; i < n; ++i) {
        const gguf_tensor *t = need_g(g, names[i]);
        if ((t->type != GGUF_T_BF16 && t->type != GGUF_T_F16 && t->type != GGUF_T_F32) ||
            t->ne[0] != in) {
            fprintf(stderr, "vla-hip(lingbot_vla_v2): %s: expected f16/bf16 with %lld inputs\n",
                    names[i], (long long)in);
            exit(2);
        }
        rows += gguf_nelem(t) / in;
    }
    uint16_t *d = dmalloc_s((size_t)(rows * in) * 2, DM_SLACK_W);
    int64_t off = 0;
    for (int i = 0; i < n; ++i) {
        const gguf_tensor *t = need_g(g, names[i]);
        const int64_t nelt = gguf_nelem(t);
        if (t->type == GGUF_T_BF16) {
            CHECK_HIP(hipMemcpy(d + off, t->data, t->nbytes, hipMemcpyHostToDevice));
        } else {
            float *h = malloc((size_t)nelt * 4);
            uint16_t *b = malloc((size_t)nelt * 2);
            if (!h || !b || gguf_read_f32(t, h))
                exit(2);
            for (int64_t k = 0; k < nelt; ++k)
                b[k] = f32_to_bf16(h[k]);
            CHECK_HIP(hipMemcpy(d + off, b, (size_t)nelt * 2, hipMemcpyHostToDevice));
            free(h);
            free(b);
        }
        off += nelt;
    }
    return d;
}

static pw pack_dev(lb2_model *m, uint16_t *w, int64_t rows, int64_t in, int i8, int grp,
                   const char *what) {
    pw r = { NULL, NULL, 0 };
    int err;
    if (i8) {
        r.p = dmalloc_s((size_t)(rows * in), DM_SLACK_W);
        r.scale = dmalloc_s((size_t)rows * 4, DM_SLACK_W);
        err = vk_quant_pack_i8(w, r.p, r.scale, (int)rows, (int)in, m->stream);
    } else {
        r.p = dmalloc_s((size_t)(rows * in) * 2, DM_SLACK_W);
        r.grp = grp && rows % (16 * VK_PACK_GROUP) == 0;
        err = r.grp ? vk_pack_bf16_grp(w, r.p, (int)rows, (int)in, m->stream)
                    : vk_pack_bf16(w, r.p, (int)rows, (int)in, m->stream);
    }
    if (err) {
        fprintf(stderr, "vla-hip(lingbot_vla_v2): cannot pack %s (%lld x %lld)\n", what,
                (long long)rows, (long long)in);
        exit(3);
    }
    CHECK_HIP(hipStreamSynchronize(m->stream));
    CHECK_HIP(hipFree(w));
    return r;
}

/* Tensors whose rows are everything past ne[0] (3D expert stacks included), concatenated. */
static pw up_packed(lb2_model *m, const gguf_file *g, const char *const *names, int n, int64_t in,
                    int i8, int grp) {
    int64_t rows = 0;
    for (int i = 0; i < n; ++i)
        rows += gguf_nelem(need_g(g, names[i])) / in;
    uint16_t *w = up_bf16_cat(g, names, n, in);
    return pack_dev(m, w, rows, in, i8, grp, names[0]);
}

static pw up_packed1(lb2_model *m, const gguf_file *g, const char *name, int64_t in, int i8,
                     int grp) {
    return up_packed(m, g, &name, 1, in, i8, grp);
}

/*
 * Columns [c0, c0 + in_p) of a [rows][in_all] weight (zero past in_all),
 * rows zero-padded to rows_p: the 55-wide action / state projections and the
 * action half of action_time_mlp_in.
 */
static pw up_packed_cols(lb2_model *m, const gguf_file *g, const char *name, int64_t in_all,
                         int64_t c0, int64_t in_p, int64_t rows_p, int i8, int grp) {
    const gguf_tensor *t = need_g(g, name);
    if (t->ne[0] != in_all || t->ne[1] > rows_p) {
        fprintf(stderr, "vla-hip(lingbot_vla_v2): %s is %lld x %lld, expected up to %lld x %lld\n",
                name, (long long)t->ne[1], (long long)t->ne[0], (long long)rows_p,
                (long long)in_all);
        exit(2);
    }
    float *h = host_f32(g, name, t->ne[1] * in_all);
    uint16_t *b = calloc((size_t)(rows_p * in_p), 2);
    if (!b)
        exit(2);
    for (int64_t r = 0; r < t->ne[1]; ++r)
        for (int64_t k = 0; k < in_p && c0 + k < in_all; ++k)
            b[r * in_p + k] = f32_to_bf16(h[r * in_all + c0 + k]);
    free(h);
    uint16_t *d = dmalloc_s((size_t)(rows_p * in_p) * 2, DM_SLACK_W);
    CHECK_HIP(hipMemcpy(d, b, (size_t)(rows_p * in_p) * 2, hipMemcpyHostToDevice));
    free(b);
    return pack_dev(m, d, rows_p, in_p, i8, grp, name);
}

/* down_proj [E][H][I] as one [H][E * I] weight: column e * I + i is expert e's input i. */
static pw up_moe_down(lb2_model *m, const char *name, int E, int H, int I, int i8) {
    const gguf_tensor *t = need_g(&m->g, name);
    if (t->type != GGUF_T_BF16 || t->ne[0] != I || t->ne[1] != H || t->ne[2] != E) {
        fprintf(stderr, "vla-hip(lingbot_vla_v2): %s is not bf16 [%d][%d][%d]\n", name, E, H, I);
        exit(2);
    }
    const uint16_t *src = t->data;
    uint16_t *b = malloc((size_t)H * E * I * 2);
    if (!b)
        exit(2);
    for (int e = 0; e < E; ++e)
        for (int o = 0; o < H; ++o)
            memcpy(b + (size_t)o * E * I + (size_t)e * I, src + ((size_t)e * H + o) * I,
                   (size_t)I * 2);
    uint16_t *d = dmalloc_s((size_t)H * E * I * 2, DM_SLACK_W);
    CHECK_HIP(hipMemcpy(d, b, (size_t)H * E * I * 2, hipMemcpyHostToDevice));
    free(b);
    return pack_dev(m, d, H, (int64_t)E * I, i8, 1, name);
}

/* ---------------------------------------------------------------------------- */

static void lin_p(lb2_model *m, const pw *W, const uint16_t *X, int ldx, void *Y, int ldy, int N,
                  int K, int T, const float *bias, int acc, int epi) {
    const size_t es = epi == VK_EPI_F32 ? 4 : 2;
    /* up to 384 rows in one grid (vk_gemm_packed_mid reads each weight once); 192 for the rest */
    const int cap = !W->scale && N % 128 == 0 && K % 128 == 0 ? 384 : 192;
    const int nb = (T + cap - 1) / cap, per = ((T + nb - 1) / nb + 15) / 16 * 16;
    for (int r0 = 0; r0 < T; r0 += per) {
        const int t = T - r0 < per ? T - r0 : per;
        const uint16_t *xr = X + (size_t)r0 * ldx;
        void *yr = (char *)Y + (size_t)r0 * ldy * es;
        const float beta = acc ? 1.f : 0.f;
        if (W->grp) {
            if (t > 64 && !vk_gemm_packed_mid_grp(W->p, xr, ldx, yr, ldy, N, K, t, beta, bias, epi,
                                                  nb == 1, m->stream))
                continue;
            if (!vk_gemm_packed_ex_grp(W->p, xr, ldx, yr, ldy, N, K, t, beta, bias, epi, m->stream))
                continue;
            fprintf(stderr, "vla-hip(lingbot_vla_v2): packed GEMM %dx%d (T=%d) unsupported\n", N,
                    K, t);
            exit(3);
        }
        if (!W->scale && t > 64 &&
            !vk_gemm_packed_mid(W->p, xr, ldx, yr, ldy, N, K, t, beta, bias, epi, m->stream))
            continue;
        if (vk_gemm_packed_ex(W->p, W->scale, xr, ldx, yr, ldy, N, K, t, beta, bias, epi,
                              m->stream)) {
            fprintf(stderr, "vla-hip(lingbot_vla_v2): packed GEMM %dx%d (T=%d) unsupported\n", N,
                    K, t);
            exit(3);
        }
    }
}

static void lin_v(lb2_model *m, const pw *W, const uint16_t *X, int ldx, void *Y, int ldy, int N,
                  int K, int T, const float *bias, int acc, int epi) {
    if (W->grp || vk_gemm_packed_wide(W->p, X, ldx, Y, ldy, N, K, T, acc ? 1.f : 0.f, bias, epi, 0,
                                      m->stream))
        lin_p(m, W, X, ldx, Y, ldy, N, K, T, bias, acc, epi);
}

static int gelu_epi(const lb2_model *m) {
    return m->opts.gelu_fp16_lut ? VK_EPI_GELU_BF16_LUT : VK_EPI_GELU_BF16;
}

/* batch > 1: copies at q + b * zq, k / v + b * zk, out + b * T * Hq * hd (fast path only) */
static void attn(lb2_model *m, const float *q, int q_ld, const float *k, int k_ld, const float *v,
                 int v_ld, uint16_t *out, int out_ld, int T, int S, int Hq, int Hkv, int hd,
                 int causal, int batch, int64_t zq, int64_t zk) {
    const int ow = Hq * hd;
    const float scale = 1.0f / sqrtf((float)hd);
    if (m->vit_flash && !causal && hd == 64 && T >= 128 && out_ld == ow &&
        !vk_flash_attn_wide(q, q_ld, k, k_ld, v, v_ld, out, ow, T, S, Hq, Hkv, hd, scale, batch, zq,
                            zk, (int64_t)T * ow, 1, NULL, 0, m->stream))
        return;
    if (!vk_attn_f32(q, q_ld, k, k_ld, v, v_ld, out, out_ld, T, S, Hq, Hkv, hd, scale, causal,
                     batch, zq, zk, (int64_t)T * out_ld, m->stream))
        return;
    if (batch > 1) {
        for (int b = 0; b < batch; ++b)
            attn(m, q + b * zq, q_ld, k + b * zk, k_ld, v + b * zk, v_ld,
                 out + (size_t)b * T * out_ld, out_ld, T, S, Hq, Hkv, hd, causal, 1, 0, 0);
        return;
    }
    if ((size_t)Hq * T * S > m->scores_floats || (size_t)T * ow > m->tmp_floats || out_ld != ow) {
        fprintf(stderr, "vla-hip(lingbot_vla_v2): attention %d x %d x %d unsupported\n", Hq, T, S);
        exit(3);
    }
    if (causal)
        vk_gqa_attn_f32_causal(q, q_ld, k, k_ld, v, v_ld, m->d_tmp, ow, m->d_scores, T, Hq, Hkv, hd,
                               scale, m->stream);
    else
        vk_gqa_attn_f32(q, q_ld, k, k_ld, v, v_ld, m->d_tmp, ow, m->d_scores, T, S, Hq, Hkv, hd,
                        scale, m->stream);
    vk_f32_to_bf16(m->d_tmp, out, (int64_t)T * ow, m->stream);
}

static void merge_block_coords(int gh, int gw, int mm, int *row, int *col) {
    for (int s = 0; s < gh * gw; ++s) {
        int t = s;
        const int wj = t % mm;
        t /= mm;
        const int wi = t % mm;
        t /= mm;
        const int bc = t % (gw / mm);
        t /= gw / mm;
        row[s] = t * mm + wi;
        col[s] = bc * mm + wj;
    }
}

static void vit_rope_tables(const int *row, const int *col, int S, int hd, double theta, float *cs,
                            float *sn) {
    const int nf = hd / 4;
    double invf[64], emb[256];
    for (int i = 0; i < nf; ++i)
        invf[i] = 1.0 / pow(theta, (double)(2 * i) / (double)(hd / 2));
    for (int s = 0; s < S; ++s) {
        for (int i = 0; i < nf; ++i) {
            emb[i] = (double)row[s] * invf[i];
            emb[nf + i] = (double)col[s] * invf[i];
        }
        for (int i = 0; i < hd / 2; ++i)
            emb[hd / 2 + i] = emb[i];
        for (int i = 0; i < hd; ++i) {
            cs[(size_t)s * hd + i] = (float)cos(emb[i]);
            sn[(size_t)s * hd + i] = (float)sin(emb[i]);
        }
    }
}

static void interp_pos_embed(const float *table, int num_side, int hidden, const int *row,
                             const int *col, int S, int gh, int gw, float *out) {
    const double lim = (double)(num_side - 1);
    for (int s = 0; s < S; ++s) {
        const double hy0 = gh <= 1 ? 0.0 : (double)row[s] * (double)(num_side - 1) / (double)(gh - 1);
        const double wx0 = gw <= 1 ? 0.0 : (double)col[s] * (double)(num_side - 1) / (double)(gw - 1);
        const double hy = hy0 < lim ? hy0 : lim, wx = wx0 < lim ? wx0 : lim;
        const int h0 = (int)floor(hy), w0 = (int)floor(wx);
        const int h1 = h0 + 1 < num_side ? h0 + 1 : num_side - 1;
        const int w1 = w0 + 1 < num_side ? w0 + 1 : num_side - 1;
        const double dh = hy - h0, dw = wx - w0;
        const double c00 = (1 - dh) * (1 - dw), c01 = (1 - dh) * dw, c10 = dh * (1 - dw),
                     c11 = dh * dw;
        const float *t00 = table + ((size_t)h0 * num_side + w0) * hidden;
        const float *t01 = table + ((size_t)h0 * num_side + w1) * hidden;
        const float *t10 = table + ((size_t)h1 * num_side + w0) * hidden;
        const float *t11 = table + ((size_t)h1 * num_side + w1) * hidden;
        for (int c = 0; c < hidden; ++c)
            out[(size_t)s * hidden + c] =
                (float)(c00 * t00[c] + c01 * t01[c] + c10 * t10[c] + c11 * t11[c]);
    }
}

/*
 * Conv3d [hidden, 3, temporal, patch, patch] stored as two ggml conv2d kernels
 * [KW, KH, IC, OC], folded into the GEMM weight [hidden][3 * temporal * patch^2]
 * in the order image_patches writes (channel, temporal, row, col).
 */
static pw load_patch(lb2_model *m) {
    const int ps = m->patch, oc = m->vit_h, ic = 3, tps = m->temporal;
    const int K = ic * tps * ps * ps;
    const gguf_tensor *a = need_g(&m->gm, "v.patch_embd.weight");
    const gguf_tensor *b = need_g(&m->gm, "v.patch_embd.weight.1");
    if (a->ne[0] != ps || a->ne[1] != ps || a->ne[2] != ic || a->ne[3] != oc || b->ne[0] != ps ||
        b->ne[3] != oc || K != m->patch_flat) {
        fprintf(stderr, "vla-hip(lingbot_vla_v2): v.patch_embd.weight is not two [%d,%d,3,%d] convs\n",
                ps, ps, oc);
        exit(2);
    }
    float *fa = host_f32(&m->gm, "v.patch_embd.weight", (int64_t)ps * ps * ic * oc);
    float *fb = host_f32(&m->gm, "v.patch_embd.weight.1", (int64_t)ps * ps * ic * oc);
    const float *src[2] = { fa, fb };
    uint16_t *h = calloc((size_t)oc * K, 2);
    if (!h)
        exit(2);
    for (int t = 0; t < tps; ++t)
        for (int o = 0; o < oc; ++o)
            for (int ch = 0; ch < ic; ++ch)
                for (int dy = 0; dy < ps; ++dy)
                    for (int dx = 0; dx < ps; ++dx) {
                        const size_t si = (size_t)dx + (size_t)ps * (dy + ps * (ch + ic * o));
                        const int k = ch * (tps * ps * ps) + t * (ps * ps) + dy * ps + dx;
                        h[(size_t)o * K + k] = f32_to_bf16(src[t][si]);
                    }
    free(fa);
    free(fb);
    uint16_t *d = dmalloc_s((size_t)oc * K * 2, DM_SLACK_W);
    CHECK_HIP(hipMemcpy(d, h, (size_t)oc * K * 2, hipMemcpyHostToDevice));
    free(h);
    return pack_dev(m, d, oc, K, 0, 0, "v.patch_embd.weight");
}

/* ---------------------------------------------------------------------------- */

static int64_t cfg_u(const lb2_model *m, const char *k, int64_t def) {
    char b[128];
    snprintf(b, sizeof b, "%s.%s", KP, k);
    return gguf_u(&m->g, b, def);
}

static double cfg_f(const lb2_model *m, const char *k, double def) {
    char b[128];
    snprintf(b, sizeof b, "%s.%s", KP, k);
    return gguf_f(&m->g, b, def);
}

static const gguf_kv *cfg_kv(const lb2_model *m, const char *k) {
    char b[128];
    snprintf(b, sizeof b, "%s.%s", KP, k);
    return gguf_find_kv(&m->g, b);
}

static int pad32(int n) { return (n + 31) / 32 * 32; }

/* t = 1, 1 + dt, ... while t >= -dt / 2, every value a bf16 as torch steps it */
static int flow_times(int steps, float *t_out, float *dt_out) {
    const float dt = bfr((float)(-1.0 / (double)steps));
    float t = 1.0f;
    int n = 0;
    while (t >= -dt / 2 && n < MAX_STEPS) {
        t_out[n++] = t;
        t = bfr(t + dt);
    }
    *dt_out = dt;
    return n;
}

static void load_config(lb2_model *m) {
    const gguf_file *gm = &m->gm;
    m->vit_h = (int)gguf_u(gm, "clip.vision.embedding_length", 1024);
    m->vit_layers = (int)gguf_u(gm, "clip.vision.block_count", 24);
    m->vit_heads = (int)gguf_u(gm, "clip.vision.attention.head_count", 16);
    m->vit_inter = (int)gguf_u(gm, "clip.vision.feed_forward_length", 4096);
    m->patch = (int)gguf_u(gm, "clip.vision.patch_size", 16);
    m->merge = (int)gguf_u(gm, "clip.vision.spatial_merge_size", 2);
    m->temporal = 2;
    m->vit_eps = (float)gguf_f(gm, "clip.vision.attention.layer_norm_epsilon", 1e-6);
    m->vit_theta = 10000.f;
    m->patch_flat = 3 * m->temporal * m->patch * m->patch;
    m->merged = m->vit_h * m->merge * m->merge;
    m->ds_idx[0] = 5;
    m->ds_idx[1] = 11;
    m->ds_idx[2] = 17;
    {
        const gguf_kv *ds = gguf_find_kv(gm, "clip.vision.is_deepstack_layers");
        if (ds && ds->arr && (int)ds->arr_n == m->vit_layers) {
            const uint8_t *f = ds->arr;
            int n = 0;
            for (int i = 0; i < m->vit_layers && n < 3; ++i)
                if (f[i])
                    m->ds_idx[n++] = i;
        }
    }
    m->lm_h = (int)cfg_u(m, "vlm.hidden", 2560);
    m->lm_layers = (int)cfg_u(m, "vlm.n_layers", 36);
    m->n_q = (int)cfg_u(m, "vlm.n_q_heads", 32);
    m->n_kv = (int)cfg_u(m, "vlm.n_kv_heads", 8);
    m->hd = (int)cfg_u(m, "vlm.head_dim", 128);
    m->lm_inter = (int)cfg_u(m, "vlm.intermediate", 9728);
    m->image_token = (int)cfg_u(m, "vlm.image_token_id", 151655);
    m->vs_token = (int)cfg_u(m, "vlm.vision_start_token_id", 151652);
    m->ve_token = (int)cfg_u(m, "vlm.vision_end_token_id", 151653);
    m->eos_token = 151645;
    m->pad_token = 151643;
    m->rms_eps = (float)cfg_f(m, "vlm.rms_norm_eps", 1e-6);
    m->rope_base = (float)cfg_f(m, "vlm.rope_theta", 5e6);
    m->sections[0] = 24;
    m->sections[1] = 20;
    m->sections[2] = 20;
    {
        float sec[3];
        if (!kv_floats(cfg_kv(m, "vlm.mrope_sections"), sec, 3)) {
            m->sections[0] = (int)sec[0];
            m->sections[1] = (int)sec[1];
            m->sections[2] = (int)sec[2];
        }
    }
    m->eh = (int)cfg_u(m, "expert.hidden", 768);
    m->ex_layers = (int)cfg_u(m, "expert.n_layers", 36);
    m->ex_q = (int)cfg_u(m, "expert.n_q_heads", 32);
    m->ex_kv = (int)cfg_u(m, "expert.n_kv_heads", 8);
    m->ex_hd = (int)cfg_u(m, "expert.head_dim", 128);
    m->ex_eps = (float)cfg_f(m, "expert.rms_norm_eps", 1e-6);
    m->n_exp = (int)cfg_u(m, "expert.moe_experts", 32);
    m->top_k = (int)cfg_u(m, "expert.moe_top_k", 4);
    m->moe_i = (int)cfg_u(m, "expert.moe_intermediate", 512);
    m->sh_i = (int)cfg_u(m, "expert.moe_shared_intermediate", 704);
    m->route_scale = (float)cfg_f(m, "expert.routed_scaling_factor", 1.0);
    m->ah = (int)cfg_u(m, "action.chunk", 50);
    m->ad = (int)cfg_u(m, "action.max_dim", 55);
    m->max_state = (int)cfg_u(m, "action.max_state_dim", 55);
    m->steps = (int)cfg_u(m, "action.num_steps", 10);
    m->nq_tok = 2 * (int)cfg_u(m, "action.num_query_tokens", 8);
    m->side = (int)cfg_u(m, "action.image_side", 256);
    m->adp = pad32(m->ad > m->max_state ? m->ad : m->max_state);
    m->rows = 1 + m->ah;
    {
        float js[3];
        if (kv_floats(cfg_kv(m, "action.joint_slots"), js, 3)) {
            fprintf(stderr, "vla-hip(lingbot_vla_v2): action.joint_slots missing\n");
            exit(2);
        }
        m->slot_arm = 0;
        m->slot_eff = (int)js[0] + (int)js[1];
    }
    {
        const gguf_kv *a = cfg_kv(m, "norm.state.arm.q01"), *e = cfg_kv(m, "norm.state.effector.q01");
        m->n_arm = a ? (int)a->arr_n : 0;
        m->n_eff = e ? (int)e->arr_n : 0;
        m->n_raw = m->n_arm + m->n_eff;
        if (m->n_arm < 1 || m->n_eff < 1 || m->n_arm % m->n_eff || m->n_raw > 64 ||
            kv_floats(cfg_kv(m, "norm.state.arm.q01"), m->st_q01, m->n_arm) ||
            kv_floats(cfg_kv(m, "norm.state.arm.q99"), m->st_q99, m->n_arm) ||
            kv_floats(cfg_kv(m, "norm.state.effector.q01"), m->st_q01 + m->n_arm, m->n_eff) ||
            kv_floats(cfg_kv(m, "norm.state.effector.q99"), m->st_q99 + m->n_arm, m->n_eff) ||
            kv_floats(cfg_kv(m, "norm.action.arm.q01"), m->ac_q01, m->n_arm) ||
            kv_floats(cfg_kv(m, "norm.action.arm.q99"), m->ac_q99, m->n_arm) ||
            kv_floats(cfg_kv(m, "norm.action.effector.q01"), m->ac_q01 + m->n_arm, m->n_eff) ||
            kv_floats(cfg_kv(m, "norm.action.effector.q99"), m->ac_q99 + m->n_arm, m->n_eff)) {
            fprintf(stderr, "vla-hip(lingbot_vla_v2): norm statistics missing\n");
            exit(2);
        }
    }
    const int nt = flow_times(m->steps, m->tsteps, &m->dt);
    if (nt != m->steps) {
        fprintf(stderr, "vla-hip(lingbot_vla_v2): %d steps give %d bf16 flow times\n", m->steps, nt);
        exit(2);
    }
    m->vit_hd = m->vit_h / m->vit_heads;
    m->grid = m->side / m->patch;
    m->n_patch = m->grid * m->grid;
    m->ntok = m->n_patch / (m->merge * m->merge);
    m->max_seq = 512;
    const char *q8 = getenv("VLA_HIP_EXPERT_I8");
    m->expert_i8 = q8 && *q8 && *q8 != '0';
    const char *vf = getenv("VLA_HIP_VIT_FLASH");
    m->vit_flash = vf && *vf && *vf != '0';
    if (m->vit_hd * m->vit_heads != m->vit_h || m->grid * m->patch != m->side ||
        m->grid % m->merge || m->ex_layers != m->lm_layers || m->ex_hd != m->hd ||
        m->ex_kv != m->n_kv ||
        m->n_exp > 64 || m->top_k > 8 || m->adp > 64 || m->slot_eff + m->n_eff > m->ad ||
        m->n_arm > m->slot_eff || m->ah + 1 > 64 || m->eh % 128 ||
        m->hd / 2 != m->sections[0] + m->sections[1] + m->sections[2]) {
        fprintf(stderr, "vla-hip(lingbot_vla_v2): unsupported geometry (LM %d x %d, expert %d x %d)\n",
                m->lm_layers, m->lm_h, m->ex_layers, m->eh);
        exit(2);
    }
}

static void load_vision(lb2_model *m) {
    char a[160];
    const gguf_file *g = &m->gm;
    const int H = m->vit_h, P = m->n_patch;
    m->patch_w = load_patch(m);
    m->patch_b = up_f32(g, "v.patch_embd.bias", H);
    m->vit = calloc((size_t)m->vit_layers, sizeof(vit_layer));
    for (int i = 0; i < m->vit_layers; ++i) {
        vit_layer *L = &m->vit[i];
        snprintf(a, sizeof a, "v.blk.%d.attn_qkv.weight", i);
        L->wqkv = up_packed1(m, g, a, H, 0, 0);
        snprintf(a, sizeof a, "v.blk.%d.attn_qkv.bias", i);
        L->bqkv = up_f32(g, a, 3 * H);
        snprintf(a, sizeof a, "v.blk.%d.attn_out.weight", i);
        L->wo = up_packed1(m, g, a, H, 0, 0);
        snprintf(a, sizeof a, "v.blk.%d.attn_out.bias", i);
        L->bo = up_f32(g, a, H);
        snprintf(a, sizeof a, "v.blk.%d.ffn_up.weight", i);
        L->wfc1 = up_packed1(m, g, a, H, 0, 0);
        snprintf(a, sizeof a, "v.blk.%d.ffn_up.bias", i);
        L->bfc1 = up_f32(g, a, m->vit_inter);
        snprintf(a, sizeof a, "v.blk.%d.ffn_down.weight", i);
        L->wfc2 = up_packed1(m, g, a, m->vit_inter, 0, 0);
        snprintf(a, sizeof a, "v.blk.%d.ffn_down.bias", i);
        L->bfc2 = up_f32(g, a, H);
        snprintf(a, sizeof a, "v.blk.%d.ln1.weight", i);
        L->ln1w = up_f32(g, a, H);
        snprintf(a, sizeof a, "v.blk.%d.ln1.bias", i);
        L->ln1b = up_f32(g, a, H);
        snprintf(a, sizeof a, "v.blk.%d.ln2.weight", i);
        L->ln2w = up_f32(g, a, H);
        snprintf(a, sizeof a, "v.blk.%d.ln2.bias", i);
        L->ln2b = up_f32(g, a, H);
    }
    for (int j = 0; j < 3; ++j) {
        merger *M = &m->mg[j];
        snprintf(a, sizeof a, "v.deepstack.%d.norm.weight", m->ds_idx[j]);
        M->nw = up_f32(g, a, m->merged);
        snprintf(a, sizeof a, "v.deepstack.%d.norm.bias", m->ds_idx[j]);
        M->nb = up_f32(g, a, m->merged);
        snprintf(a, sizeof a, "v.deepstack.%d.fc1.weight", m->ds_idx[j]);
        M->w1 = up_packed1(m, g, a, m->merged, 0, 1);
        snprintf(a, sizeof a, "v.deepstack.%d.fc1.bias", m->ds_idx[j]);
        M->b1 = up_f32(g, a, m->merged);
        snprintf(a, sizeof a, "v.deepstack.%d.fc2.weight", m->ds_idx[j]);
        M->w2 = up_packed1(m, g, a, m->merged, 0, 1);
        snprintf(a, sizeof a, "v.deepstack.%d.fc2.bias", m->ds_idx[j]);
        M->b2 = up_f32(g, a, m->lm_h);
    }
    {
        merger *M = &m->mg[3];
        M->nw = up_f32(g, "v.post_ln.weight", H);
        M->nb = up_f32(g, "v.post_ln.bias", H);
        M->w1 = up_packed1(m, g, "mm.0.weight", m->merged, 0, 1);
        M->b1 = up_f32(g, "mm.0.bias", m->merged);
        M->w2 = up_packed1(m, g, "mm.2.weight", m->merged, 0, 1);
        M->b2 = up_f32(g, "mm.2.bias", m->lm_h);
    }

    m->row = malloc((size_t)P * sizeof(int));
    m->col = malloc((size_t)P * sizeof(int));
    merge_block_coords(m->grid, m->grid, m->merge, m->row, m->col);
    const int hd = m->vit_hd, V = m->max_views;
    float *cs = malloc((size_t)V * P * hd * 4), *sn = malloc((size_t)V * P * hd * 4);
    vit_rope_tables(m->row, m->col, P, hd, (double)m->vit_theta, cs, sn);
    const gguf_tensor *pe = need_g(g, "v.position_embd.weight");
    m->num_pos = (int)pe->ne[1];
    float *table = host_f32(g, "v.position_embd.weight", (int64_t)m->num_pos * H);
    float *pos = malloc((size_t)V * P * H * 4);
    const int num_side = (int)lround(sqrt((double)m->num_pos));
    if (pe->ne[0] != H || num_side * num_side != m->num_pos) {
        fprintf(stderr, "vla-hip(lingbot_vla_v2): position table is not [%d, %d]\n", H,
                num_side * num_side);
        exit(2);
    }
    interp_pos_embed(table, num_side, H, m->row, m->col, P, m->grid, m->grid, pos);
    for (int v = 1; v < V; ++v) {
        memcpy(cs + (size_t)v * P * hd, cs, (size_t)P * hd * 4);
        memcpy(sn + (size_t)v * P * hd, sn, (size_t)P * hd * 4);
        memcpy(pos + (size_t)v * P * H, pos, (size_t)P * H * 4);
    }
    m->cos_rep = upload(cs, (size_t)V * P * hd * 4);
    m->sin_rep = upload(sn, (size_t)V * P * hd * 4);
    m->pos_rep = upload(pos, (size_t)V * P * H * 4);
    free(cs);
    free(sn);
    free(pos);
    free(table);
}

static void load_lm(lb2_model *m) {
    char q[160], k[160], v[160];
    const gguf_file *g = &m->g;
    const int D = m->lm_h;
    m->lm = calloc((size_t)m->lm_layers, sizeof(lm_layer));
    for (int i = 0; i < m->lm_layers; ++i) {
        lm_layer *L = &m->lm[i];
        snprintf(q, sizeof q, "vlm.blk.%d.attn_q.weight", i);
        snprintf(k, sizeof k, "vlm.blk.%d.attn_k.weight", i);
        snprintf(v, sizeof v, "vlm.blk.%d.attn_v.weight", i);
        const char *qkv[3] = { q, k, v };
        L->wqkv = up_packed(m, g, qkv, 3, D, 0, 1);
        snprintf(q, sizeof q, "vlm.blk.%d.attn_q_norm.weight", i);
        L->q_norm = up_f32(g, q, m->hd);
        snprintf(q, sizeof q, "vlm.blk.%d.attn_k_norm.weight", i);
        L->k_norm = up_f32(g, q, m->hd);
        snprintf(q, sizeof q, "vlm.blk.%d.attn_norm.weight", i);
        L->attn_norm = up_f32(g, q, D);
        if (i == m->lm_layers - 1)
            continue; /* only its K / V are read */
        snprintf(q, sizeof q, "vlm.blk.%d.attn_o.weight", i);
        L->wo = up_packed1(m, g, q, (int64_t)m->n_q * m->hd, 0, 1);
        snprintf(q, sizeof q, "vlm.blk.%d.ffn_gate.weight", i);
        snprintf(k, sizeof k, "vlm.blk.%d.ffn_up.weight", i);
        const char *gu[2] = { q, k };
        L->wgu = up_packed(m, g, gu, 2, D, 0, 1);
        snprintf(q, sizeof q, "vlm.blk.%d.ffn_down.weight", i);
        L->wdown = up_packed1(m, g, q, m->lm_inter, 0, 1);
        snprintf(q, sizeof q, "vlm.blk.%d.ffn_norm.weight", i);
        L->ffn_norm = up_f32(g, q, D);
    }
    const gguf_tensor *te = need_g(g, "vlm.embed.weight");
    if (te->type != GGUF_T_BF16 || te->ne[0] != D) {
        fprintf(stderr, "vla-hip(lingbot_vla_v2): vlm.embed.weight must be bf16 [hidden, vocab]\n");
        exit(2);
    }
    m->vocab = (int)te->ne[1];
    m->tok_emb = te->data;
}

/*
 * The 16 query rows: current = current_shared(cat(mean(depth), mean(current_video)))
 * and future = future_shared(cat(mean(future_depth), mean(future_video))), each
 * mean over consecutive groups of rows / 8 table rows. bf16 at every step, as torch.
 */
static void load_queries(lb2_model *m) {
    const int D = m->lm_h, nt = m->nq_tok / 2;
    const int rows = (int)cfg_u(m, "query.rows", 256), grp = rows / nt;
    const char *tabs[2][2] = { { "query.depth", "query.current_video" },
                               { "query.future_depth", "query.future_video" } };
    const char *proj[2] = { "query.current_shared", "query.future_shared" };
    char a[160];
    m->h_query = calloc((size_t)m->nq_tok * D, 4);
    float *cat = malloc((size_t)nt * 2 * D * 4);
    if (!m->h_query || !cat || rows % nt)
        exit(2);
    for (int s = 0; s < 2; ++s) {
        for (int h = 0; h < 2; ++h) {
            float *tab = host_f32(&m->g, tabs[s][h], (int64_t)rows * D);
            for (int t = 0; t < nt; ++t)
                for (int c = 0; c < D; ++c) {
                    float acc = 0.f;
                    for (int r = 0; r < grp; ++r)
                        acc += tab[(size_t)(t * grp + r) * D + c];
                    cat[(size_t)t * 2 * D + h * D + c] = bfr(acc / (float)grp);
                }
            free(tab);
        }
        snprintf(a, sizeof a, "%s.weight", proj[s]);
        float *w = host_f32(&m->g, a, (int64_t)D * 2 * D);
        snprintf(a, sizeof a, "%s.bias", proj[s]);
        float *b = host_f32(&m->g, a, D);
        for (int t = 0; t < nt; ++t)
            for (int o = 0; o < D; ++o) {
                const float *wr = w + (size_t)o * 2 * D, *x = cat + (size_t)t * 2 * D;
                float acc = 0.f;
                for (int k = 0; k < 2 * D; ++k)
                    acc += bfr(wr[k]) * x[k];
                m->h_query[(size_t)(s * nt + t) * D + o] = bfr(acc + b[o]);
            }
        free(w);
        free(b);
    }
    free(cat);
}

/* create_sinusoidal_pos_embedding(t, dim, 4e-3, 4.0): [sin | cos], f32 then bf16 */
static void time_embedding(const lb2_model *m, float t, float *out) {
    const int half = m->eh / 2;
    /* the GGUF holds f32 periods; torch divides the Python doubles they came from */
    char b[32];
    snprintf(b, sizeof b, "%.7g", cfg_f(m, "action.time_min_period", 4e-3));
    const double mind = atof(b);
    snprintf(b, sizeof b, "%.7g", cfg_f(m, "action.time_max_period", 4.0));
    const double maxd = atof(b);
    const float minp = (float)mind, ratio = (float)(maxd / mind);
    for (int i = 0; i < half; ++i) {
        const float frac = (float)((double)i / (double)(half - 1));
        const float period = minp * powf(ratio, frac);
        const float sc = 1.0f / period * 2.0f * (float)M_PI;
        const float arg = sc * t;
        out[i] = bfr(sinf(arg));
        out[half + i] = bfr(cosf(arg));
    }
}

/* y[o] = sum_k bf16(W[o][k]) * x[k] + b[o] over rows o of a [n_out][ldw] weight at column c0 */
static void host_matvec(const float *W, int ldw, int c0, const float *b, const float *x, int n_in,
                        int n_out, float *y) {
    for (int o = 0; o < n_out; ++o) {
        const float *wr = W + (size_t)o * ldw + c0;
        float acc = 0.f;
        for (int k = 0; k < n_in; ++k)
            acc += bfr(wr[k]) * x[k];
        y[o] = acc + (b ? b[o] : 0.f);
    }
}

static void load_expert(lb2_model *m) {
    char a[160], b[160], c[160];
    const gguf_file *g = &m->g;
    const int Dh = m->eh, nl = m->ex_layers, i8 = m->expert_i8, S = m->steps;
    const int qf = m->ex_q * m->ex_hd, kvw = m->ex_kv * m->ex_hd, E = m->n_exp, I = m->moe_i;
    float *temb = malloc((size_t)S * Dh * 4);
    float *h_mod = malloc((size_t)S * nl * 4 * Dh * 4);
    float *y = malloc((size_t)Dh * 4);
    if (!temb || !h_mod || !y)
        exit(2);
    for (int s = 0; s < S; ++s)
        time_embedding(m, m->tsteps[s], temb + (size_t)s * Dh);
    m->d_zero = dmalloc((size_t)(Dh > m->adp ? Dh : m->adp) * 4);
    m->ex = calloc((size_t)nl, sizeof(ex_layer));
    const char *norms[2] = { "attn_norm", "ffn_norm" };
    for (int i = 0; i < nl; ++i) {
        ex_layer *L = &m->ex[i];
        snprintf(a, sizeof a, "expert.blk.%d.attn_q.weight", i);
        snprintf(b, sizeof b, "expert.blk.%d.attn_k.weight", i);
        snprintf(c, sizeof c, "expert.blk.%d.attn_v.weight", i);
        const char *qkv[3] = { a, b, c };
        L->wqkv = up_packed(m, g, qkv, 3, Dh, i8, 1);
        {
            float *hb = malloc((size_t)(qf + 2 * kvw) * 4);
            const char *bn[3] = { "attn_q", "attn_k", "attn_v" };
            const int nb[3] = { qf, kvw, kvw };
            int off = 0;
            for (int j = 0; j < 3; ++j) {
                snprintf(a, sizeof a, "expert.blk.%d.%s.bias", i, bn[j]);
                float *t = host_f32(g, a, nb[j]);
                memcpy(hb + off, t, (size_t)nb[j] * 4);
                off += nb[j];
                free(t);
            }
            L->bqkv = upload(hb, (size_t)off * 4);
            free(hb);
        }
        snprintf(a, sizeof a, "expert.blk.%d.attn_o.weight", i);
        L->wo = up_packed1(m, g, a, qf, i8, 1);
        snprintf(a, sizeof a, "expert.blk.%d.attn_norm.weight", i);
        L->attn_norm = up_f32(g, a, Dh);
        snprintf(a, sizeof a, "expert.blk.%d.ffn_norm.weight", i);
        L->ffn_norm = up_f32(g, a, Dh);
        snprintf(a, sizeof a, "expert.blk.%d.moe_gate.weight", i);
        L->router = up_packed1(m, g, a, Dh, 0, 0);
        snprintf(a, sizeof a, "expert.blk.%d.moe_bias", i);
        L->moe_bias = up_f32(g, a, E);
        snprintf(a, sizeof a, "expert.blk.%d.moe_gate_proj", i);
        snprintf(b, sizeof b, "expert.blk.%d.moe_up_proj", i);
        {
            const gguf_tensor *tg = need_g(g, a), *tu = need_g(g, b);
            if (tg->ne[0] != Dh || tg->ne[1] != I || tg->ne[2] != E || tu->ne[0] != Dh ||
                tu->ne[1] != I || tu->ne[2] != E) {
                fprintf(stderr, "vla-hip(lingbot_vla_v2): %s is not [%d][%d][%d]\n", a, E, I, Dh);
                exit(2);
            }
        }
        const char *gu[2] = { a, b };
        L->wgu = up_packed(m, g, gu, 2, Dh, i8, 1);
        snprintf(a, sizeof a, "expert.blk.%d.moe_down_proj", i);
        L->wdown = up_moe_down(m, a, E, Dh, I, i8);
        snprintf(a, sizeof a, "expert.blk.%d.shared_gate.weight", i);
        snprintf(b, sizeof b, "expert.blk.%d.shared_up.weight", i);
        const char *sgu[2] = { a, b };
        L->sgu = up_packed(m, g, sgu, 2, Dh, i8, 1);
        snprintf(a, sizeof a, "expert.blk.%d.shared_down.weight", i);
        L->sdown = up_packed1(m, g, a, m->sh_i, i8, 1);

        /* adaRMS scale / shift per step: bf16(gamma(temb)) and bf16(beta(temb)) */
        for (int n = 0; n < 2; ++n)
            for (int gb = 0; gb < 2; ++gb) {
                const char *which = gb ? "beta" : "gamma";
                snprintf(a, sizeof a, "expert.blk.%d.%s.%s.weight", i, norms[n], which);
                snprintf(b, sizeof b, "expert.blk.%d.%s.%s.bias", i, norms[n], which);
                float *w = host_f32(g, a, (int64_t)Dh * Dh);
                float *bias = host_f32(g, b, Dh);
                for (int s = 0; s < S; ++s) {
                    host_matvec(w, Dh, 0, bias, temb + (size_t)s * Dh, Dh, Dh, y);
                    float *dst = h_mod + (((size_t)s * nl + i) * 4 + n * 2 + gb) * Dh;
                    for (int o = 0; o < Dh; ++o)
                        dst[o] = bfr(y[o]);
                }
                free(w);
                free(bias);
            }
    }
    m->d_mod = upload(h_mod, (size_t)S * nl * 4 * Dh * 4);
    m->ex_norm = up_f32(g, "expert.norm.weight", Dh);

    const int adp = m->adp;
    m->st_proj = up_packed_cols(m, g, "action.state_proj.weight", m->max_state, 0, adp, Dh, 0, 0);
    m->st_b = up_f32(g, "action.state_proj.bias", Dh);
    m->ain = up_packed_cols(m, g, "action.action_in.weight", m->ad, 0, adp, Dh, 0, 0);
    m->ain_b = up_f32(g, "action.action_in.bias", Dh);
    m->tin = up_packed_cols(m, g, "action.time_mlp_in.weight", 2 * Dh, 0, Dh, Dh, 0, 1);
    {
        /* the time half of action_time_mlp_in plus its bias, per step */
        float *w = host_f32(g, "action.time_mlp_in.weight", (int64_t)Dh * 2 * Dh);
        float *bias = host_f32(g, "action.time_mlp_in.bias", Dh);
        float *tb = malloc((size_t)S * Dh * 4);
        for (int s = 0; s < S; ++s)
            host_matvec(w, 2 * Dh, Dh, bias, temb + (size_t)s * Dh, Dh, Dh, tb + (size_t)s * Dh);
        m->d_tb = upload(tb, (size_t)S * Dh * 4);
        free(w);
        free(bias);
        free(tb);
    }
    m->tout = up_packed1(m, g, "action.time_mlp_out.weight", Dh, 0, 1);
    m->tout_b = up_f32(g, "action.time_mlp_out.bias", Dh);
    m->aout = up_packed_cols(m, g, "action.action_out.weight", Dh, 0, Dh, adp, 0, 0);
    m->aout_b = up_f32_pad(g, "action.action_out.bias", m->ad, adp);
    free(temb);
    free(h_mod);
    free(y);
}

static void alloc_activations(lb2_model *m) {
    const int V = m->max_views, R = V * m->n_patch, H = m->vit_h, D = m->lm_h, S = m->max_seq;
    const int nimg = V * m->ntok, Dh = m->eh, Rs = m->rows, kv = m->n_kv * m->hd;
    m->d_patch = dmalloc((size_t)R * m->patch_flat * 2);
    m->d_hv = dmalloc((size_t)R * H * 4);
    m->d_vb = dmalloc((size_t)R * H * 2);
    m->d_vqkv = dmalloc((size_t)R * 3 * H * 4);
    m->d_vgelu = dmalloc((size_t)R * m->vit_inter * 2);
    for (int j = 0; j < 3; ++j) {
        m->d_stash[j] = dmalloc((size_t)R * H * 4);
        m->d_ds[j] = dmalloc((size_t)nimg * D * 4);
    }
    m->d_mx = dmalloc((size_t)R * H * 2);
    m->d_mmid = dmalloc((size_t)nimg * m->merged * 2);
    m->d_img_emb = dmalloc((size_t)nimg * D * 4);

    const int qkv_w = (m->n_q + 2 * m->n_kv) * m->hd;
    const int ex_qkv = (m->ex_q + 2 * m->ex_kv) * m->ex_hd;
    const int qkv_max = qkv_w > ex_qkv ? qkv_w : ex_qkv;
    const size_t gu_max = (size_t)S * 2 * m->lm_inter > (size_t)Rs * 2 * m->n_exp * m->moe_i
                              ? (size_t)S * 2 * m->lm_inter
                              : (size_t)Rs * 2 * m->n_exp * m->moe_i;
    const size_t act_max = (size_t)S * m->lm_inter > (size_t)Rs * m->n_exp * m->moe_i
                               ? (size_t)S * m->lm_inter
                               : (size_t)Rs * m->n_exp * m->moe_i;
    m->d_h = dmalloc((size_t)S * D * 4);
    m->d_xb = dmalloc((size_t)S * qkv_max * 2);
    m->d_qkv = dmalloc((size_t)S * qkv_max * 4);
    m->d_q = dmalloc((size_t)S * m->n_q * m->hd * 4);
    m->d_gu = dmalloc(gu_max * 4);
    m->d_act = dmalloc(act_max * 2);
    m->d_pos = dmalloc((size_t)4 * S * 4);
    m->d_img_idx = dmalloc((size_t)nimg * 4);
    m->scores_floats = (size_t)m->n_q * S * S;
    m->tmp_floats = (size_t)S * m->n_q * m->hd;
    m->d_scores = dmalloc(m->scores_floats * 4);
    m->d_tmp = dmalloc(m->tmp_floats * 4);
    m->d_ck = calloc((size_t)m->lm_layers, sizeof(float *));
    m->d_cv = calloc((size_t)m->lm_layers, sizeof(float *));
    for (int i = 0; i < m->lm_layers; ++i) {
        m->d_ck[i] = dmalloc((size_t)(S + Rs) * kv * 4);
        m->d_cv[i] = dmalloc((size_t)(S + Rs) * kv * 4);
    }
    m->d_hh = dmalloc((size_t)Rs * Dh * 4);
    m->d_st = dmalloc((size_t)Dh * 4);
    m->d_ae = dmalloc((size_t)m->ah * Dh * 4);
    m->d_mid = dmalloc((size_t)m->ah * Dh * 4);
    m->d_x = dmalloc((size_t)m->ah * m->adp * 4);
    m->d_v = dmalloc((size_t)m->ah * m->adp * 4);
    m->d_state = dmalloc((size_t)m->adp * 4);
    m->d_logit = dmalloc((size_t)Rs * m->n_exp * 4);
    m->d_w = dmalloc((size_t)Rs * m->n_exp * 4);
    m->d_bf = dmalloc((size_t)Rs * m->ex_q * m->ex_hd * 2);
    m->d_abf = dmalloc((size_t)m->ah * (Dh > m->adp ? Dh : m->adp) * 2);
    m->d_dpos = dmalloc((size_t)4 * Rs * 4);
    m->h_emb = calloc((size_t)S * D, 4);
    m->h_x = calloc((size_t)m->ah * m->adp, 4);
}

/* ---------------------------------------------------------------------------- */

static void run_merger(lb2_model *m, const merger *M, const float *x, int pre, int n, float *out) {
    if (pre)
        vk_layernorm(x, M->nw, M->nb, NULL, m->d_mx, 4 * n, m->vit_h, m->vit_eps, m->stream);
    else
        vk_layernorm(x, M->nw, M->nb, NULL, m->d_mx, n, m->merged, m->vit_eps, m->stream);
    lin_p(m, &M->w1, m->d_mx, m->merged, m->d_mmid, m->merged, m->merged, m->merged, n, M->b1, 0,
          gelu_epi(m));
    lin_p(m, &M->w2, m->d_mmid, m->merged, out, m->lm_h, m->lm_h, m->merged, n, M->b2, 0,
          VK_EPI_F32);
}

static void run_vision(lb2_model *m) {
    hipStream_t s = m->stream;
    const int V = m->n_views, P = m->n_patch, R = V * P, H = m->vit_h, hd = m->vit_hd;
    lin_v(m, &m->patch_w, m->d_patch, m->patch_flat, m->d_hv, H, H, m->patch_flat, R, NULL, 0,
          VK_EPI_F32);
    vk_bias_pos(m->d_hv, m->patch_b, m->pos_rep, R, H, s);
    for (int l = 0; l < m->vit_layers; ++l) {
        const vit_layer *L = &m->vit[l];
        vk_layernorm(m->d_hv, L->ln1w, L->ln1b, NULL, m->d_vb, R, H, m->vit_eps, s);
        if (L->wqkv.grp || hd != 64 ||
            vk_gemm_packed_wide_rope2d(L->wqkv.p, m->d_vb, H, m->d_vqkv, 3 * H, 3 * H, H, R, L->bqkv,
                                       m->cos_rep, m->sin_rep, 2 * H, s)) {
            lin_v(m, &L->wqkv, m->d_vb, H, m->d_vqkv, 3 * H, 3 * H, H, R, L->bqkv, 0, VK_EPI_F32);
            vk_rope2d_qk(m->d_vqkv, 3 * H, m->cos_rep, m->sin_rep, R, H, hd, s);
        }
        /* views are contiguous blocks of P rows; attention does not cross views */
        const float *x = m->d_vqkv;
        attn(m, x, 3 * H, x + H, 3 * H, x + 2 * H, 3 * H, m->d_vb, H, P, P, m->vit_heads,
             m->vit_heads, hd, 0, V, (int64_t)P * 3 * H, (int64_t)P * 3 * H);
        lin_v(m, &L->wo, m->d_vb, H, m->d_hv, H, H, H, R, L->bo, 1, VK_EPI_F32);
        vk_layernorm(m->d_hv, L->ln2w, L->ln2b, NULL, m->d_vb, R, H, m->vit_eps, s);
        lin_v(m, &L->wfc1, m->d_vb, H, m->d_vgelu, m->vit_inter, m->vit_inter, H, R, L->bfc1, 0,
              gelu_epi(m));
        lin_v(m, &L->wfc2, m->d_vgelu, m->vit_inter, m->d_hv, H, H, m->vit_inter, R, L->bfc2, 1,
              VK_EPI_F32);
        for (int j = 0; j < 3; ++j)
            if (l == m->ds_idx[j])
                CHECK_HIP(hipMemcpyAsync(m->d_stash[j], m->d_hv, (size_t)R * H * 4,
                                         hipMemcpyDeviceToDevice, s));
    }
    const int n = V * m->ntok;
    for (int j = 0; j < 3; ++j)
        run_merger(m, &m->mg[j], m->d_stash[j], 0, n, m->d_ds[j]);
    run_merger(m, &m->mg[3], m->d_hv, 1, n, m->d_img_emb);
}

/* The VLM over the prefix; layer l leaves its post-RoPE K and raw V in d_ck[l] / d_cv[l]. */
static void run_prefix(lb2_model *m) {
    hipStream_t s = m->stream;
    const int T = m->seq, D = m->lm_h, qf = m->n_q * m->hd, kv = m->n_kv * m->hd;
    const int qkv_w = qf + 2 * kv;
    vk_scatter_rows(m->d_img_emb, D, m->d_img_idx, m->d_h, D, m->n_img, D, 0, s);
    for (int l = 0; l < m->lm_layers; ++l) {
        const lm_layer *L = &m->lm[l];
        vk_rmsnorm(m->d_h, L->attn_norm, NULL, m->d_xb, T, D, m->rms_eps, s);
        lin_p(m, &L->wqkv, m->d_xb, D, m->d_qkv, qkv_w, qkv_w, D, T, NULL, 0, VK_EPI_F32);
        vk_qk_norm_imrope(m->d_qkv, qkv_w, T, m->n_q, m->n_kv, m->hd, L->q_norm, L->k_norm,
                          m->rms_eps, m->d_pos, m->sections, m->rope_base, m->d_q, m->d_ck[l], s);
        vk_copy2d(m->d_qkv + qf + kv, qkv_w, m->d_cv[l], kv, T, kv, s);
        if (l == m->lm_layers - 1)
            break;
        attn(m, m->d_q, qf, m->d_ck[l], kv, m->d_cv[l], kv, m->d_xb, qf, T, T, m->n_q, m->n_kv,
             m->hd, 1, 1, 0, 0);
        lin_p(m, &L->wo, m->d_xb, qf, m->d_h, D, D, qf, T, NULL, 1, VK_EPI_F32);
        vk_rmsnorm(m->d_h, L->ffn_norm, NULL, m->d_xb, T, D, m->rms_eps, s);
        lin_p(m, &L->wgu, m->d_xb, D, m->d_gu, 2 * m->lm_inter, 2 * m->lm_inter, D, T, NULL, 0,
              VK_EPI_F32);
        vk_silu_mul_bf16(m->d_gu, m->d_act, T, m->lm_inter, s);
        lin_p(m, &L->wdown, m->d_act, m->lm_inter, m->d_h, D, D, m->lm_inter, T, NULL, 1,
              VK_EPI_F32);
        if (l < 3)
            vk_scatter_rows(m->d_ds[l], D, m->d_img_idx, m->d_h, D, m->n_img, D, 1, s);
    }
}

static void run_denoise(lb2_model *m) {
    hipStream_t s = m->stream;
    const int Dh = m->eh, R = m->rows, ah = m->ah, ad = m->adp, nl = m->ex_layers, P = m->seq;
    const int qf = m->ex_q * m->ex_hd, kvw = m->ex_kv * m->ex_hd, qkv_w = qf + 2 * kvw;
    const int E = m->n_exp, EI = m->n_exp * m->moe_i, SI = m->sh_i;
    /* the state row, once */
    vk_f32_to_bf16(m->d_state, m->d_abf, ad, s);
    lin_p(m, &m->st_proj, m->d_abf, ad, m->d_st, Dh, Dh, ad, 1, m->st_b, 0, VK_EPI_F32);

    for (int st = 0; st < m->steps; ++st) {
        vk_copy2d(m->d_st, Dh, m->d_hh, Dh, 1, Dh, s);
        vk_f32_to_bf16(m->d_x, m->d_abf, (int64_t)ah * ad, s);
        lin_p(m, &m->ain, m->d_abf, ad, m->d_ae, Dh, Dh, ad, ah, m->ain_b, 0, VK_EPI_F32);
        vk_f32_to_bf16(m->d_ae, m->d_abf, (int64_t)ah * Dh, s);
        lin_p(m, &m->tin, m->d_abf, Dh, m->d_mid, Dh, Dh, Dh, ah, m->d_tb + (size_t)st * Dh, 0,
              VK_EPI_F32);
        vk_bias_silu(m->d_mid, m->d_zero, ah, Dh, Dh, s);
        vk_f32_to_bf16(m->d_mid, m->d_abf, (int64_t)ah * Dh, s);
        lin_p(m, &m->tout, m->d_abf, Dh, m->d_hh + Dh, Dh, Dh, Dh, ah, m->tout_b, 0, VK_EPI_F32);

        for (int l = 0; l < nl; ++l) {
            const ex_layer *L = &m->ex[l];
            const float *mod = m->d_mod + ((size_t)st * nl + l) * 4 * Dh;
            float *ck = m->d_ck[l], *cv = m->d_cv[l];
            vk_res_rmsnorm_mod_bf16(m->d_hh, NULL, NULL, L->attn_norm, mod, mod + Dh, m->d_bf, R,
                                    Dh, m->ex_eps, s);
            lin_p(m, &L->wqkv, m->d_bf, Dh, m->d_qkv, qkv_w, qkv_w, Dh, R, L->bqkv, 0, VK_EPI_F32);
            vk_qk_norm_imrope(m->d_qkv, qkv_w, R, m->ex_q, m->ex_kv, m->ex_hd, NULL, NULL,
                              m->ex_eps, m->d_dpos, m->sections, m->rope_base, m->d_q,
                              ck + (size_t)P * kvw, s);
            vk_copy2d(m->d_qkv + qf + kvw, qkv_w, cv + (size_t)P * kvw, kvw, R, kvw, s);
            /* the state row sees the prefix and itself; the action rows see all P + R keys */
            attn(m, m->d_q, qf, ck, kvw, cv, kvw, m->d_bf, qf, 1, P + 1, m->ex_q, m->ex_kv,
                 m->ex_hd, 0, 1, 0, 0);
            attn(m, m->d_q + qf, qf, ck, kvw, cv, kvw, m->d_bf + qf, qf, ah, P + R, m->ex_q,
                 m->ex_kv, m->ex_hd, 0, 1, 0, 0);
            lin_p(m, &L->wo, m->d_bf, qf, m->d_hh, Dh, Dh, qf, R, NULL, 1, VK_EPI_F32);
            vk_res_rmsnorm_mod_bf16(m->d_hh, NULL, NULL, L->ffn_norm, mod + 2 * Dh, mod + 3 * Dh,
                                    m->d_bf, R, Dh, m->ex_eps, s);
            lin_p(m, &L->router, m->d_bf, Dh, m->d_logit, E, E, Dh, R, NULL, 0, VK_EPI_F32);
            vk_moe_route_sigmoid(m->d_logit, L->moe_bias, m->d_w, R, E, m->top_k, m->route_scale,
                                 s);
            lin_p(m, &L->wgu, m->d_bf, Dh, m->d_gu, 2 * EI, 2 * EI, Dh, R, NULL, 0, VK_EPI_F32);
            vk_silu_mul_route_bf16(m->d_gu, m->d_w, m->d_act, R, E, m->moe_i, s);
            lin_p(m, &L->wdown, m->d_act, EI, m->d_hh, Dh, Dh, EI, R, NULL, 1, VK_EPI_F32);
            lin_p(m, &L->sgu, m->d_bf, Dh, m->d_gu, 2 * SI, 2 * SI, Dh, R, NULL, 0, VK_EPI_F32);
            vk_silu_mul_bf16(m->d_gu, m->d_act, R, SI, s);
            lin_p(m, &L->sdown, m->d_act, SI, m->d_hh, Dh, Dh, SI, R, NULL, 1, VK_EPI_F32);
        }
        vk_rmsnorm(m->d_hh + Dh, m->ex_norm, NULL, m->d_bf, ah, Dh, m->ex_eps, s);
        lin_p(m, &m->aout, m->d_bf, Dh, m->d_v, ad, ad, Dh, ah, m->aout_b, 0, VK_EPI_F32);
        vk_euler_bf16(m->d_x, m->d_v, (int64_t)ah * ad, m->dt, s);
    }
}

static void run_forward(lb2_model *m, int timing) {
    hipStream_t s = m->stream;
    if (timing)
        CHECK_HIP(hipEventRecord(m->ev[0], s));
    run_vision(m);
    if (timing)
        CHECK_HIP(hipEventRecord(m->ev[1], s));
    run_prefix(m);
    if (timing)
        CHECK_HIP(hipEventRecord(m->ev[2], s));
    run_denoise(m);
    if (timing)
        CHECK_HIP(hipEventRecord(m->ev[3], s));
}

static hipGraphExec_t capture_graph(lb2_model *m) {
    hipGraph_t g;
    hipGraphExec_t ge = NULL;
    if (hipStreamBeginCapture(m->stream, hipStreamCaptureModeThreadLocal) != hipSuccess)
        return NULL;
    run_forward(m, 0);
    if (hipStreamEndCapture(m->stream, &g) != hipSuccess)
        return NULL;
    if (hipGraphInstantiate(&ge, g, NULL, NULL, 0) != hipSuccess)
        ge = NULL;
    hipGraphDestroy(g);
    return ge;
}

/* ---------------------------------------------------------------------------- */

static void image_patches(const lb2_model *m, const uint8_t *rgb, const float *rgbf, uint16_t *out) {
    const int ps = m->patch, tps = m->temporal, pf = m->patch_flat, side = m->side;
    for (int s = 0; s < m->n_patch; ++s)
        for (int ch = 0; ch < 3; ++ch)
            for (int dy = 0; dy < ps; ++dy)
                for (int dx = 0; dx < ps; ++dx) {
                    const int r = m->row[s] * ps + dy, c = m->col[s] * ps + dx;
                    const size_t i = ((size_t)r * side + c) * 3 + ch;
                    const float px = rgbf ? rgbf[i] : (float)rgb[i] / 255.0f;
                    const uint16_t v = f32_to_bf16((px - 0.5f) / 0.5f);
                    for (int t = 0; t < tps; ++t)
                        out[(size_t)s * pf + ch * tps * ps * ps + t * ps * ps + dy * ps + dx] = v;
                }
}

/*
 * Qwen3-VL get_rope_index over the prefix ids: text advances all three streams
 * by one, an image block of grid x grid tokens takes (base, base + row, base +
 * col) and the next text starts at base + grid.
 */
static int mrope_positions(const int32_t *ids, int seq, int image_token, int grid, int32_t *pp,
                           int *max_pos) {
    const int g2 = grid * grid;
    int i = 0, counter = 0, mx = 0;
    while (i < seq) {
        if (ids[i] == image_token) {
            for (int k = 0; k < g2; ++k)
                if (i + k >= seq || ids[i + k] != image_token)
                    return -1;
            const int base = counter;
            for (int r = 0; r < grid; ++r)
                for (int c = 0; c < grid; ++c) {
                    const int t = i + r * grid + c;
                    pp[t] = base;
                    pp[seq + t] = base + r;
                    pp[2 * seq + t] = base + c;
                    mx = base + r > mx ? base + r : mx;
                    mx = base + c > mx ? base + c : mx;
                }
            counter = base + grid;
            i += g2;
        } else {
            pp[i] = pp[seq + i] = pp[2 * seq + i] = counter;
            mx = counter > mx ? counter : mx;
            ++counter;
            ++i;
        }
    }
    memcpy(pp + 3 * seq, pp, (size_t)seq * sizeof(int32_t));
    *max_pos = mx;
    return 0;
}

/* raw joint index of normalised slot j (arm or effector), per arm: joints then its gripper */
static int raw_index(const lb2_model *m, int eff, int j) {
    const int per = m->n_arm / m->n_eff;
    return eff ? j * (per + 1) + per : (j / per) * (per + 1) + j % per;
}

static int upload_inputs(lb2_model *m, const vla_inputs_host *in) {
    hipStream_t s = m->stream;
    const int V = in->n_views, D = m->lm_h, nimg = V * m->ntok;
    int nl = in->n_tokens;
    while (nl > 0 && in->tokens[nl - 1] == m->pad_token)
        --nl;
    const int seq = V * (m->ntok + 2) + nl + m->nq_tok;
    if (nl < 1 || seq > m->max_seq) {
        fprintf(stderr, "vla-hip(lingbot_vla_v2): prompt of %d tokens (prefix %d, max %d)\n", nl,
                seq, m->max_seq);
        return -1;
    }
    int32_t *ids = malloc((size_t)seq * 4), *pp = malloc((size_t)4 * seq * 4);
    int32_t *img_idx = malloc((size_t)nimg * 4);
    memset(m->h_emb, 0, (size_t)seq * D * 4);
    int p = 0, ni = 0;
    for (int v = 0; v < V; ++v) {
        ids[p++] = m->vs_token;
        for (int k = 0; k < m->ntok; ++k) {
            img_idx[ni++] = p;
            ids[p++] = m->image_token;
        }
        ids[p++] = m->ve_token;
    }
    for (int i = 0; i < nl; ++i)
        ids[p++] = in->tokens[i];
    const int q0 = p;
    for (int i = 0; i < m->nq_tok; ++i)
        ids[p++] = m->eos_token;
    for (int i = 0; i < q0; ++i) {
        const int id = ids[i];
        if (id == m->image_token)
            continue;
        if (id < 0 || id >= m->vocab) {
            fprintf(stderr, "vla-hip(lingbot_vla_v2): token %d out of range\n", id);
            free(ids);
            free(pp);
            free(img_idx);
            return -1;
        }
        const uint16_t *src = m->tok_emb + (size_t)id * D;
        float *dst = m->h_emb + (size_t)i * D;
        for (int c = 0; c < D; ++c)
            dst[c] = bf16_to_f32(src[c]);
    }
    memcpy(m->h_emb + (size_t)q0 * D, m->h_query, (size_t)m->nq_tok * D * 4);
    int mx = 0;
    if (mrope_positions(ids, seq, m->image_token, m->grid / m->merge, pp, &mx)) {
        fprintf(stderr, "vla-hip(lingbot_vla_v2): image token inside the prompt\n");
        free(ids);
        free(pp);
        free(img_idx);
        return -1;
    }
    m->n_views = V;
    m->seq = seq;
    m->n_img = ni;
    CHECK_HIP(hipMemcpyAsync(m->d_h, m->h_emb, (size_t)seq * D * 4, hipMemcpyHostToDevice, s));
    CHECK_HIP(hipMemcpyAsync(m->d_pos, pp, (size_t)4 * seq * 4, hipMemcpyHostToDevice, s));
    CHECK_HIP(hipMemcpyAsync(m->d_img_idx, img_idx, (size_t)ni * 4, hipMemcpyHostToDevice, s));

    int32_t dp[4 * 64];
    const int R = m->rows;
    for (int i = 0; i < R; ++i)
        dp[i] = dp[R + i] = dp[2 * R + i] = dp[3 * R + i] = mx + 1 + i;
    CHECK_HIP(hipMemcpyAsync(m->d_dpos, dp, (size_t)4 * R * 4, hipMemcpyHostToDevice, s));

    const size_t per = (size_t)m->n_patch * m->patch_flat;
    uint16_t *patches = malloc((size_t)V * per * 2);
    for (int v = 0; v < V; ++v)
        image_patches(m, in->images[v], in->images_f32[v], patches + (size_t)v * per);
    CHECK_HIP(hipMemcpyAsync(m->d_patch, patches, (size_t)V * per * 2, hipMemcpyHostToDevice, s));

    /* raw joints -> bounds_99_woclip in the model's slots; a max_state_dim vector passes through */
    float state[64] = { 0 };
    if (in->n_state == m->max_state) {
        for (int i = 0; i < m->max_state; ++i)
            state[i] = bfr(in->state[i]);
    } else {
        for (int j = 0; j < m->n_raw; ++j) {
            const int eff = j >= m->n_arm, k = eff ? j - m->n_arm : j;
            const float x = in->state[raw_index(m, eff, k)];
            const float lo = m->st_q01[j], hi = m->st_q99[j];
            state[(eff ? m->slot_eff : m->slot_arm) + k] = bfr((x - lo) / (hi - lo + 1e-6f) * 2.0f - 1.0f);
        }
    }
    CHECK_HIP(hipMemcpyAsync(m->d_state, state, (size_t)m->adp * 4, hipMemcpyHostToDevice, s));
    memset(m->h_x, 0, (size_t)m->ah * m->adp * 4);
    for (int r = 0; r < m->ah; ++r)
        for (int c = 0; c < m->ad; ++c)
            m->h_x[(size_t)r * m->adp + c] = bfr(in->noise[(size_t)r * m->ad + c]);
    CHECK_HIP(hipMemcpyAsync(m->d_x, m->h_x, (size_t)m->ah * m->adp * 4, hipMemcpyHostToDevice, s));
    CHECK_HIP(hipStreamSynchronize(s));
    free(ids);
    free(pp);
    free(img_idx);
    free(patches);
    return 0;
}

/* ---------------------------------------------------------------------------- */

static void sibling_mmproj(const char *ckpt, char *out, size_t n) {
    const char *e = getenv("VLA_LINGBOT_VLA2_MMPROJ");
    if (e && *e) {
        snprintf(out, n, "%s", e);
        return;
    }
    snprintf(out, n, "%s", ckpt);
    const size_t L = strlen(out);
    if (L > 5 && !strcmp(out + L - 5, ".gguf"))
        out[L - 5] = '\0';
    const size_t L2 = strlen(out);
    snprintf(out + L2, n - L2, "-mmproj.gguf");
}

lb2_model *lb2_model_load(const char *path, int max_views, const vla_hip_opts *opts) {
    lb2_model *m = calloc(1, sizeof(*m));
    if (!m)
        return NULL;
    if (opts)
        m->opts = *opts;
    m->max_views = max_views < 1 ? 1 : (max_views > VLA_MAX_VIEWS ? VLA_MAX_VIEWS : max_views);
    if (gguf_open(&m->g, path)) {
        free(m);
        return NULL;
    }
    char mp[4096];
    sibling_mmproj(path, mp, sizeof mp);
    if (gguf_open(&m->gm, mp)) {
        fprintf(stderr, "vla-hip(lingbot_vla_v2): cannot open mmproj %s (set VLA_LINGBOT_VLA2_MMPROJ)\n",
                mp);
        gguf_close(&m->g);
        free(m);
        return NULL;
    }
    CHECK_HIP(hipStreamCreateWithFlags(&m->stream, hipStreamNonBlocking));
    for (int i = 0; i < 4; ++i)
        CHECK_HIP(hipEventCreate(&m->ev[i]));
    load_config(m);
    fprintf(stderr, "vla-hip(lingbot_vla_v2): packing vision + %d LM layers + %d expert layers\n",
            m->lm_layers, m->ex_layers);
    load_vision(m);
    load_lm(m);
    load_queries(m);
    load_expert(m);
    alloc_activations(m);
    CHECK_HIP(hipDeviceSynchronize());
    return m;
}

void lb2_model_get_dims(const lb2_model *m, vla_hip_dims *d) {
    d->chunk = m->ah;
    d->max_action_dim = m->n_raw;
    d->real_action_dim = m->n_raw;
    d->max_state_dim = m->n_raw;
    d->image_side = m->side;
    d->num_steps = m->steps;
}

int lb2_model_predict(lb2_model *m, const vla_inputs_host *in, float *actions, vla_hip_stats *st) {
    const double t0 = vla_now_ms();
    if (in->n_views < 1 || in->n_views > m->max_views || in->side != m->side) {
        fprintf(stderr, "vla-hip(lingbot_vla_v2): %d views of %d px; this model takes 1..%d views of %d px\n",
                in->n_views, in->side, m->max_views, m->side);
        return -1;
    }
    if (in->n_noise != m->ah * m->ad) {
        fprintf(stderr, "vla-hip(lingbot_vla_v2): noise has %d floats, expected %d\n", in->n_noise,
                m->ah * m->ad);
        return -1;
    }
    if (in->n_state != m->n_raw && in->n_state != m->max_state) {
        fprintf(stderr, "vla-hip(lingbot_vla_v2): state has %d floats, expected %d raw joints\n",
                in->n_state, m->n_raw);
        return -1;
    }
    for (int v = 0; v < in->n_views; ++v)
        if (!in->images[v] && !in->images_f32[v]) {
            fprintf(stderr, "vla-hip(lingbot_vla_v2): view %d has no pixels\n", v);
            return -1;
        }
    if (upload_inputs(m, in))
        return -1;
    memset(st, 0, sizeof(*st));
    hipStream_t s = m->stream;
    const int key[3] = { m->n_views, m->seq, m->n_img };
    const int graph = m->opts.use_graph && !m->opts.phase_timing;
    int gi = -1;
    if (graph) {
        for (int i = 0; i < LB2_GRAPHS && gi < 0; ++i)
            if (m->graph[i] && !memcmp(key, m->gkey[i], sizeof key))
                gi = i;
        if (gi < 0) {
            gi = 0;
            for (int i = 0; i < LB2_GRAPHS; ++i)
                if (!m->graph[i] || m->gused[i] < m->gused[gi]) {
                    gi = i;
                    if (!m->graph[i])
                        break;
                }
            if (m->graph[gi])
                CHECK_HIP(hipGraphExecDestroy(m->graph[gi]));
            run_forward(m, 0);
            CHECK_HIP(hipStreamSynchronize(s));
            if (upload_inputs(m, in))
                return -1;
            m->graph[gi] = capture_graph(m);
            if (m->graph[gi])
                memcpy(m->gkey[gi], key, sizeof key);
            else {
                fprintf(stderr, "vla-hip(lingbot_vla_v2): graph capture failed; running eagerly\n");
                (void)hipGetLastError();
                m->opts.use_graph = 0;
                gi = -1;
            }
        }
    }
    if (gi >= 0) {
        m->gused[gi] = ++m->gtick;
        CHECK_HIP(hipGraphLaunch(m->graph[gi], s));
        st->used_graph = 1;
    } else {
        run_forward(m, m->opts.phase_timing);
    }
    CHECK_HIP(hipMemcpyAsync(m->h_x, m->d_x, (size_t)m->ah * m->adp * 4, hipMemcpyDeviceToHost, s));
    CHECK_HIP(hipStreamSynchronize(s));
    /* unapply bounds_99_woclip into the raw joint layout */
    for (int r = 0; r < m->ah; ++r) {
        const float *x = m->h_x + (size_t)r * m->adp;
        float *a = actions + (size_t)r * m->n_raw;
        for (int j = 0; j < m->n_raw; ++j) {
            const int eff = j >= m->n_arm, k = eff ? j - m->n_arm : j;
            const float v = x[(eff ? m->slot_eff : m->slot_arm) + k];
            const float lo = m->ac_q01[j], hi = m->ac_q99[j];
            a[raw_index(m, eff, k)] = (v + 1.0f) / 2.0f * (hi - lo + 1e-6f) + lo;
        }
    }
    if (m->opts.phase_timing && !st->used_graph) {
        float a, b, c;
        CHECK_HIP(hipEventElapsedTime(&a, m->ev[0], m->ev[1]));
        CHECK_HIP(hipEventElapsedTime(&b, m->ev[1], m->ev[2]));
        CHECK_HIP(hipEventElapsedTime(&c, m->ev[2], m->ev[3]));
        st->ms_vision = a;
        st->ms_prefix = b;
        st->ms_denoise = c;
    }
    st->ms_total = vla_now_ms() - t0;
    return 0;
}

void lb2_model_free(lb2_model *m) {
    if (!m)
        return;
    for (int i = 0; i < LB2_GRAPHS; ++i)
        if (m->graph[i])
            hipGraphExecDestroy(m->graph[i]);
    hipStreamDestroy(m->stream);
    for (int i = 0; i < 4; ++i)
        hipEventDestroy(m->ev[i]);
    gguf_close(&m->g);
    gguf_close(&m->gm);
    free(m->d_ck);
    free(m->d_cv);
    free(m->vit);
    free(m->lm);
    free(m->ex);
    free(m->row);
    free(m->col);
    free(m->h_query);
    free(m->h_emb);
    free(m->h_x);
    free(m);
}
