/*
 * Xiaomi-Robotics-0 on HIP, as Embodied.cpp runs it (models/xr0.cpp):
 * llama.cpp's Qwen3-VL vision tower (mmproj) with deepstack, 36 Qwen3-VL
 * layers with interleaved M-RoPE, then a 16-layer DiT that cross-attends the
 * K/V of LM layers 20..35. Five Euler steps from t = 0, then mean/std decode.
 *
 * Xiaomi-Robotics-1 (arch "xr1", keys "xr1.*") runs the same code: a 36-layer
 * DiT that reads the K/V of LM layers 0..35, no norm after each residual
 * (xr1.dit.post_norms 0), a 10 x 60 action chunk with a 60-wide state, and an
 * action head whose middle layer is DiT-wide. Widths that are not a multiple
 * of 32 are zero-padded in the weights and in the activations (adp, sp).
 *
 * The vision and LM math is the Qwen3-VL tower GR00T N1.7 already runs
 * (src/gr00t.c). The mmproj stores the same weights under clip names, and the
 * two temporal convs are folded into the one patch GEMM. Merger GELU is the
 * tanh approximation (clip FFN_GELU / ggml_gelu), including the final merger.
 *
 * Numeric contract matches the rest of the engine: BF16 weights, BF16
 * activations into the GEMM, f32 accumulate; norms, RoPE, softmax and the
 * residual stream stay f32. VLA_HIP_EXPERT_I8=1 quantizes the DiT GEMMs only.
 */
#include "xr0_internal.h"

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
            fprintf(stderr, "vla-hip(xr0): %s:%d %s: %s\n", __FILE__, __LINE__, #x,     \
                    hipGetErrorString(e_));                                              \
            exit(3);                                                                     \
        }                                                                                \
    } while (0)

#define DM_SLACK ((size_t)512 << 10)
#define DM_SLACK_W ((size_t)64 << 10)
#define XR0_GRAPHS 4
#define KV_F32 6
#define KV_F64 12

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
    pw wqkv, wo, wgu, wdown;
    float *ln_in, *ln_mid, *ln_post, *ln_fin, *q_norm, *k_norm, *bqkv;
} dit_layer; /* ln_mid and ln_fin are NULL without post_norms */

struct xr0_model {
    vla_hip_opts opts;
    gguf_file g, gm;
    hipStream_t stream;
    hipEvent_t ev[4];
    hipGraphExec_t graph[XR0_GRAPHS];
    int gkey[XR0_GRAPHS][4];
    unsigned gused[XR0_GRAPHS], gtick;

    int vit_h, vit_layers, vit_heads, vit_hd, vit_inter, patch, temporal, merge, side, grid;
    int n_patch, num_pos, patch_flat, merged, ntok, ds_idx[3];
    float vit_eps, vit_theta;
    int lm_h, lm_layers, n_q, n_kv, hd, lm_inter, vocab, image_token, sections[3];
    int ds_start, kv_start;
    float rms_eps, rope_base;
    int dit_h, dit_layers, dit_heads, dit_hd, dit_ff, ah, ad, max_state, steps;
    int nq_dit; /* sink + state + action rows */
    /*
     * ViT attention on fp16 WMMA (vk_flash_attn_wide, f32 softmax) instead of
     * the exact f32 kernel: XR1 by default (on its recorded RoboCasa requests it
     * moved the actions closer to the PyTorch model's), VLA_HIP_VIT_FLASH=0 / 1
     * forces it.
     */
    int vit_flash;
    int lm_flash; /* LM causal attention the same way (vk_flash_attn_causal); VLA_HIP_LM_FLASH */
    char kp[8];  /* GGUF key prefix and mmproj name: xr0 | xr1 */
    int post_norms; /* DiT norms after both residual adds (XR0) */
    int adp, sp, aout_mid, aout_midp; /* action / state / head-middle widths padded to 32 */
    int max_seq, max_views, expert_i8;
    float dt;

    pw patch_w;
    float *patch_b, *pos_rep, *cos_rep, *sin_rep;
    vit_layer *vit;
    merger mg[4];
    int *row, *col;
    lm_layer *lm;
    const uint16_t *tok_emb;
    dit_layer *dit;
    pw st0, st2, ain0, ain2, aout0, aout2;
    float *sink, *mean, *stdv, *amask, *d_mod, *d_zero;

    int n_views, seq, n_img, vlm_max_pos;

    uint16_t *d_patch, *d_vb, *d_vgelu, *d_mx, *d_mmid, *d_xb, *d_act;
    float *d_hv, *d_vqkv, *d_stash[3], *d_mf, *d_img_emb, *d_ds[3];
    float *d_h, *d_qkv, *d_q, *d_k, *d_gu, *d_tmp, *d_scores;
    int32_t *d_pos;
    size_t scores_floats, tmp_floats;
    float **d_ck, **d_cv; /* resident post-rope K and raw V, layers kv_start.. */
    float *d_hh, *d_xn, *d_mid, *d_ae, *d_st, *d_noisy, *d_a0, *d_x, *d_state;
    float *d_ws, *d_mask;
    uint16_t *d_bf, *d_abf;
    int32_t *d_img_idx, *d_dpos;
    float *h_emb;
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
        fprintf(stderr, "vla-hip(xr0): missing tensor %s\n", name);
        exit(2);
    }
    return t;
}

static float *host_f32(const gguf_file *g, const char *name, int64_t expect) {
    const gguf_tensor *t = need_g(g, name);
    if (expect && gguf_nelem(t) != expect) {
        fprintf(stderr, "vla-hip(xr0): %s has %lld elements, expected %lld\n", name,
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

static uint16_t f32_to_bf16(float f);

/* BF16 as stored, or F16/F32 widened then rounded. The mmproj is F16. */
static uint16_t *up_bf16_cat(const gguf_file *g, const char *const *names, int n, int64_t in) {
    int64_t rows = 0;
    for (int i = 0; i < n; ++i) {
        const gguf_tensor *t = need_g(g, names[i]);
        if ((t->type != GGUF_T_BF16 && t->type != GGUF_T_F16 && t->type != GGUF_T_F32) ||
            t->ne[0] != in) {
            fprintf(stderr, "vla-hip(xr0): %s: expected f16/bf16 with %lld inputs\n", names[i],
                    (long long)in);
            exit(2);
        }
        rows += t->ne[1];
    }
    uint16_t *d = dmalloc_s((size_t)(rows * in) * 2, DM_SLACK_W);
    int64_t off = 0;
    for (int i = 0; i < n; ++i) {
        const gguf_tensor *t = need_g(g, names[i]);
        const int64_t nelt = t->ne[1] * in;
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

static pw pack_dev(xr0_model *m, uint16_t *w, int64_t rows, int64_t in, int i8, int grp,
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
        fprintf(stderr, "vla-hip(xr0): cannot pack %s (%lld x %lld)\n", what, (long long)rows,
                (long long)in);
        exit(3);
    }
    CHECK_HIP(hipStreamSynchronize(m->stream));
    CHECK_HIP(hipFree(w));
    return r;
}

static pw up_packed(xr0_model *m, const gguf_file *g, const char *const *names, int n, int64_t in,
                    int i8, int grp) {
    int64_t rows = 0;
    for (int i = 0; i < n; ++i)
        rows += need_g(g, names[i])->ne[1];
    uint16_t *w = up_bf16_cat(g, names, n, in);
    return pack_dev(m, w, rows, in, i8, grp, names[0]);
}

static pw up_packed1(xr0_model *m, const gguf_file *g, const char *name, int64_t in, int i8,
                     int grp) {
    return up_packed(m, g, &name, 1, in, i8, grp);
}

/* [rows][in] weight zero-padded to [rows_p][in_p] (widths that are not a multiple of 32) */
static pw up_packed_pad(xr0_model *m, const gguf_file *g, const char *name, int64_t in,
                        int64_t in_p, int64_t rows_p, int i8, int grp) {
    const gguf_tensor *t = need_g(g, name);
    if (t->ne[0] != in || t->ne[1] > rows_p || in_p < in) {
        fprintf(stderr, "vla-hip(xr0): %s is %lld x %lld, expected up to %lld x %lld\n", name,
                (long long)t->ne[1], (long long)t->ne[0], (long long)rows_p, (long long)in);
        exit(2);
    }
    if (t->ne[1] == rows_p && in_p == in)
        return up_packed1(m, g, name, in, i8, grp);
    float *h = host_f32(g, name, t->ne[1] * in);
    uint16_t *b = calloc((size_t)(rows_p * in_p), 2);
    if (!b)
        exit(2);
    for (int64_t r = 0; r < t->ne[1]; ++r)
        for (int64_t k = 0; k < in; ++k)
            b[r * in_p + k] = f32_to_bf16(h[r * in + k]);
    free(h);
    uint16_t *d = dmalloc_s((size_t)(rows_p * in_p) * 2, DM_SLACK_W);
    CHECK_HIP(hipMemcpy(d, b, (size_t)(rows_p * in_p) * 2, hipMemcpyHostToDevice));
    free(b);
    return pack_dev(m, d, rows_p, in_p, i8, grp, name);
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

/* ---------------------------------------------------------------------------- */

static void lin_p(xr0_model *m, const pw *W, const uint16_t *X, int ldx, void *Y, int ldy, int N,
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
            fprintf(stderr, "vla-hip(xr0): packed GEMM %dx%d (T=%d) unsupported\n", N, K, t);
            exit(3);
        }
        if (!W->scale && t > 64 &&
            !vk_gemm_packed_mid(W->p, xr, ldx, yr, ldy, N, K, t, beta, bias, epi, m->stream))
            continue;
        if (vk_gemm_packed_ex(W->p, W->scale, xr, ldx, yr, ldy, N, K, t, beta, bias, epi,
                              m->stream)) {
            fprintf(stderr, "vla-hip(xr0): packed GEMM %dx%d (T=%d) unsupported\n", N, K, t);
            exit(3);
        }
    }
}

static void lin_v(xr0_model *m, const pw *W, const uint16_t *X, int ldx, void *Y, int ldy, int N,
                  int K, int T, const float *bias, int acc, int epi) {
    if (W->grp || vk_gemm_packed_wide(W->p, X, ldx, Y, ldy, N, K, T, acc ? 1.f : 0.f, bias, epi, 0,
                                      m->stream))
        lin_p(m, W, X, ldx, Y, ldy, N, K, T, bias, acc, epi);
}

static int gelu_epi(const xr0_model *m) {
    return m->opts.gelu_fp16_lut ? VK_EPI_GELU_BF16_LUT : VK_EPI_GELU_BF16;
}

/* batch > 1: copies at q + b * zq, k / v + b * zk, out + b * T * Hq * hd (fast path only) */
static void attn(xr0_model *m, const float *q, int q_ld, const float *k, int k_ld, const float *v,
                 int v_ld, uint16_t *out, int T, int S, int Hq, int Hkv, int hd, int causal,
                 int batch, int64_t zq, int64_t zk) {
    const int ow = Hq * hd;
    const float scale = 1.0f / sqrtf((float)hd);
    if (m->vit_flash && !causal && hd == 64 && T >= 128 &&
        !vk_flash_attn_wide(q, q_ld, k, k_ld, v, v_ld, out, ow, T, S, Hq, Hkv, hd, scale, batch, zq,
                            zk, (int64_t)T * ow, 1, NULL, 0, m->stream))
        return;
    if (m->lm_flash && causal && hd == 128 && batch == 1 && T == S &&
        !vk_flash_attn_causal(q, q_ld, k, k_ld, v, v_ld, out, ow, T, Hq, Hkv, hd, scale, m->stream))
        return;
    if (!vk_attn_f32(q, q_ld, k, k_ld, v, v_ld, out, ow, T, S, Hq, Hkv, hd, scale, causal, batch,
                     zq, zk, (int64_t)T * ow, m->stream))
        return;
    if (batch > 1) {
        for (int b = 0; b < batch; ++b)
            attn(m, q + b * zq, q_ld, k + b * zk, k_ld, v + b * zk, v_ld, out + (size_t)b * T * ow,
                 T, S, Hq, Hkv, hd, causal, 1, 0, 0);
        return;
    }
    if ((size_t)Hq * T * S > m->scores_floats || (size_t)T * ow > m->tmp_floats) {
        fprintf(stderr, "vla-hip(xr0): attention scratch too small (%d x %d x %d)\n", Hq, T, S);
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

/* HF TimestepEmbedder: [cos(w t), sin(w t)], t already scaled by 1000. */
static void timestep_freq(double t, int dim, double max_period, float *out) {
    const int half = dim / 2;
    for (int i = 0; i < half; ++i) {
        const double freq = exp(-log(max_period) * (double)i / (double)half);
        const double arg = t * freq;
        out[i] = (float)cos(arg);
        out[half + i] = (float)sin(arg);
    }
}

/*
 * Conv3d [hidden, 3, temporal, patch, patch] stored as two ggml conv2d kernels
 * [KW, KH, IC, OC], folded into the GEMM weight [hidden][3 * temporal * patch^2]
 * in the order image_patches writes (channel, temporal, row, col).
 */
static pw load_patch(xr0_model *m) {
    const int ps = m->patch, oc = m->vit_h, ic = 3, tps = m->temporal;
    const int K = ic * tps * ps * ps;
    const gguf_tensor *a = need_g(&m->gm, "v.patch_embd.weight");
    const gguf_tensor *b = need_g(&m->gm, "v.patch_embd.weight.1");
    if (a->ne[0] != ps || a->ne[1] != ps || a->ne[2] != ic || a->ne[3] != oc || b->ne[0] != ps ||
        b->ne[3] != oc || K != m->patch_flat) {
        fprintf(stderr, "vla-hip(xr0): v.patch_embd.weight is not two [%d,%d,3,%d] convs\n", ps, ps,
                oc);
        exit(2);
    }
    /* f16 in the mmproj; host_f32 widens it, then the GEMM weight is bf16 */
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

static int64_t cfg_u(const xr0_model *m, const char *k, int64_t def) {
    char b[128];
    snprintf(b, sizeof b, "%s.%s", m->kp, k);
    return gguf_u(&m->g, b, def);
}

static double cfg_f(const xr0_model *m, const char *k, double def) {
    char b[128];
    snprintf(b, sizeof b, "%s.%s", m->kp, k);
    return gguf_f(&m->g, b, def);
}

static const gguf_kv *cfg_kv(const xr0_model *m, const char *k) {
    char b[128];
    snprintf(b, sizeof b, "%s.%s", m->kp, k);
    return gguf_find_kv(&m->g, b);
}

static int pad32(int n) { return (n + 31) / 32 * 32; }

static void load_config(xr0_model *m) {
    m->vit_h = 1024;
    m->vit_layers = 24;
    m->vit_heads = 16;
    m->vit_inter = 4096;
    m->patch = 16;
    m->temporal = 2;
    m->merge = 2;
    m->vit_eps = 1e-6f;
    m->vit_theta = 10000.f;
    m->patch_flat = 3 * m->temporal * m->patch * m->patch;
    m->merged = m->vit_h * m->merge * m->merge;
    m->ds_idx[0] = 5;
    m->ds_idx[1] = 11;
    m->ds_idx[2] = 17;
    m->lm_h = (int)cfg_u(m, "vlm.hidden", 2560);
    m->lm_layers = (int)cfg_u(m, "vlm.n_layers", 36);
    m->n_q = (int)cfg_u(m, "vlm.n_q_heads", 32);
    m->n_kv = (int)cfg_u(m, "vlm.n_kv_heads", 8);
    m->hd = (int)cfg_u(m, "vlm.head_dim", 128);
    m->lm_inter = (int)cfg_u(m, "vlm.intermediate", 9728);
    m->image_token = (int)cfg_u(m, "vlm.image_token_id", 151655);
    m->ds_start = (int)cfg_u(m, "vlm.deepstack_start", 0);
    m->rms_eps = (float)cfg_f(m, "vlm.rms_norm_eps", 1e-6);
    m->rope_base = (float)cfg_f(m, "vlm.rope_theta", 5e6);
    m->dit_h = (int)cfg_u(m, "dit.hidden", 1024);
    m->dit_layers = (int)cfg_u(m, "dit.n_layers", 16);
    m->dit_heads = (int)cfg_u(m, "dit.n_heads", 8);
    m->n_kv = m->n_kv;
    m->dit_hd = (int)cfg_u(m, "dit.head_dim", 128);
    m->kv_start = (int)cfg_u(m, "dit.kv_start_layer", 20);
    m->ah = (int)cfg_u(m, "action_length", 30);
    m->ad = (int)cfg_u(m, "action_dim", 32);
    m->max_state = (int)cfg_u(m, "state_dim", 32);
    m->steps = (int)cfg_u(m, "num_steps", 5);
    m->dit_ff = 4 * m->dit_h;
    m->post_norms = (int)cfg_u(m, "dit.post_norms", 1);
    m->nq_dit = m->ah + 2;
    m->adp = pad32(m->ad);
    m->sp = pad32(m->max_state);
    {
        const gguf_tensor *ao = gguf_find(&m->g, "dit.action_out.0.weight");
        m->aout_mid = ao ? (int)ao->ne[1] : m->ad;
        m->aout_midp = pad32(m->aout_mid);
    }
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
    const char *sd = getenv("VLA_XR0_SIDE");
    m->side = sd && *sd ? atoi(sd) : 256;
    m->vit_hd = m->vit_h / m->vit_heads;
    m->grid = m->side / m->patch;
    m->n_patch = m->grid * m->grid;
    m->ntok = m->n_patch / (m->merge * m->merge);
    m->max_seq = 928; /* vk_attn_small_f32 keeps 16 * (seq + queries) floats in LDS */
    const char *ms = getenv("VLA_XR0_MAX_SEQ");
    if (ms && *ms && atoi(ms) > 0 && atoi(ms) < m->max_seq)
        m->max_seq = atoi(ms);
    const char *q8 = getenv("VLA_HIP_EXPERT_I8");
    m->expert_i8 = q8 && *q8 && *q8 != '0';
    const char *vf = getenv("VLA_HIP_VIT_FLASH");
    m->vit_flash = vf && *vf ? *vf != '0' : !strcmp(m->kp, "xr1");
    const char *lf = getenv("VLA_HIP_LM_FLASH");
    m->lm_flash = lf && *lf ? *lf != '0' : !strcmp(m->kp, "xr1");
    m->dt = 1.0f / (float)m->steps;
    if (m->vit_hd * m->vit_heads != m->vit_h || m->grid * m->patch != m->side ||
        m->grid % m->merge || m->side % (m->patch * m->merge) ||
        m->dit_heads * m->dit_hd != m->dit_h || m->n_kv * m->hd != m->dit_h || m->dit_heads != 8 ||
        m->dit_layers > 64 || m->adp > 64 || m->aout_midp > m->dit_h || m->sp > m->dit_h ||
        m->kv_start < 0 || m->kv_start + m->dit_layers > m->lm_layers || m->ds_start < 0 ||
        m->ds_start + 3 > m->lm_layers || m->nq_dit > 32 ||
        m->hd / 2 != m->sections[0] + m->sections[1] + m->sections[2]) {
        fprintf(stderr, "vla-hip(xr0): unsupported geometry (side %d, LM %d x %d, DiT %d)\n",
                m->side, m->lm_layers, m->lm_h, m->dit_layers);
        exit(2);
    }
}

static void load_vision(xr0_model *m) {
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
        fprintf(stderr, "vla-hip(xr0): position table is not [%d, %d]\n", H, num_side * num_side);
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

static void load_lm(xr0_model *m) {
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
        snprintf(q, sizeof q, "vlm.blk.%d.attn_o.weight", i);
        L->wo = up_packed1(m, g, q, (int64_t)m->n_q * m->hd, 0, 1);
        snprintf(q, sizeof q, "vlm.blk.%d.ffn_gate.weight", i);
        snprintf(k, sizeof k, "vlm.blk.%d.ffn_up.weight", i);
        const char *gu[2] = { q, k };
        L->wgu = up_packed(m, g, gu, 2, D, 0, 1);
        snprintf(q, sizeof q, "vlm.blk.%d.ffn_down.weight", i);
        L->wdown = up_packed1(m, g, q, m->lm_inter, 0, 1);
        snprintf(q, sizeof q, "vlm.blk.%d.attn_norm.weight", i);
        L->attn_norm = up_f32(g, q, D);
        snprintf(q, sizeof q, "vlm.blk.%d.attn_q_norm.weight", i);
        L->q_norm = up_f32(g, q, m->hd);
        snprintf(q, sizeof q, "vlm.blk.%d.attn_k_norm.weight", i);
        L->k_norm = up_f32(g, q, m->hd);
        snprintf(q, sizeof q, "vlm.blk.%d.ffn_norm.weight", i);
        L->ffn_norm = up_f32(g, q, D);
    }
    const gguf_tensor *te = need_g(g, "token_embd.weight");
    if (te->type != GGUF_T_BF16 || te->ne[0] != D) {
        fprintf(stderr, "vla-hip(xr0): token_embd.weight must be bf16 [hidden, vocab]\n");
        exit(2);
    }
    m->vocab = (int)te->ne[1];
    m->tok_emb = te->data;
}

/* t6 = t_proj(temb2(silu(temb0(freq)))) + bias, added to every layer's table. */
static void bake_mods(xr0_model *m, float **table, pw *temb0, pw *temb2, pw *tproj, float *tproj_b) {
    hipStream_t s = m->stream;
    const int Dh = m->dit_h, nl = m->dit_layers, S = m->steps;
    float *freq = malloc(256 * 4);
    uint16_t *freqb = malloc(256 * 2);
    float *h_t6 = malloc((size_t)6 * Dh * 4);
    float *h_mod = malloc((size_t)S * nl * 6 * Dh * 4);
    uint16_t *d_fb = dmalloc(256 * 2);
    float *d_t1 = dmalloc((size_t)Dh * 4);
    uint16_t *d_t1b = dmalloc((size_t)Dh * 2);
    float *d_t2 = dmalloc((size_t)Dh * 4);
    uint16_t *d_t2b = dmalloc((size_t)Dh * 2);
    float *d_t6 = dmalloc((size_t)6 * Dh * 4);
    for (int st = 0; st < S; ++st) {
        timestep_freq((double)st * (double)m->dt * 1000.0, 256, 10000.0, freq);
        for (int i = 0; i < 256; ++i)
            freqb[i] = f32_to_bf16(freq[i]);
        CHECK_HIP(hipMemcpy(d_fb, freqb, 256 * 2, hipMemcpyHostToDevice));
        lin_p(m, temb0, d_fb, 256, d_t1, Dh, Dh, 256, 1, NULL, 0, VK_EPI_F32);
        vk_bias_silu(d_t1, m->d_zero, 1, Dh, Dh, s);
        vk_f32_to_bf16(d_t1, d_t1b, Dh, s);
        lin_p(m, temb2, d_t1b, Dh, d_t2, Dh, Dh, Dh, 1, NULL, 0, VK_EPI_F32);
        vk_f32_to_bf16(d_t2, d_t2b, Dh, s);
        lin_p(m, tproj, d_t2b, Dh, d_t6, 6 * Dh, 6 * Dh, Dh, 1, tproj_b, 0, VK_EPI_F32);
        CHECK_HIP(hipStreamSynchronize(s));
        CHECK_HIP(hipMemcpy(h_t6, d_t6, (size_t)6 * Dh * 4, hipMemcpyDeviceToHost));
        for (int j = 0; j < nl; ++j) {
            float *dst = h_mod + ((size_t)st * nl + j) * 6 * Dh;
            const float *src = table[j];
            for (int i = 0; i < 6 * Dh; ++i)
                dst[i] = src[i] + h_t6[i];
        }
    }
    m->d_mod = upload(h_mod, (size_t)S * nl * 6 * Dh * 4);
    CHECK_HIP(hipFree(d_fb));
    CHECK_HIP(hipFree(d_t1));
    CHECK_HIP(hipFree(d_t1b));
    CHECK_HIP(hipFree(d_t2));
    CHECK_HIP(hipFree(d_t2b));
    CHECK_HIP(hipFree(d_t6));
    free(freq);
    free(freqb);
    free(h_t6);
    free(h_mod);
}

static void load_dit(xr0_model *m) {
    char a[160];
    const gguf_file *g = &m->g;
    const int Dh = m->dit_h, nl = m->dit_layers, i8 = m->expert_i8;
    m->d_zero = dmalloc((size_t)Dh * 4); /* hipMalloc path already zeroes it */
    m->dit = calloc((size_t)nl, sizeof(dit_layer));
    float **table = calloc((size_t)nl, sizeof(float *));
    for (int i = 0; i < nl; ++i) {
        dit_layer *L = &m->dit[i];
        snprintf(a, sizeof a, "dit.blk.%d.attn_qkv.weight", i);
        L->wqkv = up_packed1(m, g, a, Dh, i8, 1);
        snprintf(a, sizeof a, "dit.blk.%d.attn_qkv.bias", i);
        L->bqkv = up_f32(g, a, 3 * Dh);
        snprintf(a, sizeof a, "dit.blk.%d.attn_o.weight", i);
        L->wo = up_packed1(m, g, a, Dh, i8, 1);
        snprintf(a, sizeof a, "dit.blk.%d.ffn_gate.weight", i);
        char b[160];
        snprintf(b, sizeof b, "dit.blk.%d.ffn_up.weight", i);
        const char *gu[2] = { a, b };
        L->wgu = up_packed(m, g, gu, 2, Dh, i8, 1);
        snprintf(a, sizeof a, "dit.blk.%d.ffn_down.weight", i);
        L->wdown = up_packed1(m, g, a, m->dit_ff, i8, 1);
        snprintf(a, sizeof a, "dit.blk.%d.input_layernorm.weight", i);
        L->ln_in = up_f32(g, a, Dh);
        if (m->post_norms) {
            snprintf(a, sizeof a, "dit.blk.%d.middle_layernorm.weight", i);
            L->ln_mid = up_f32(g, a, Dh);
        }
        snprintf(a, sizeof a, "dit.blk.%d.post_layernorm.weight", i);
        L->ln_post = up_f32(g, a, Dh);
        if (m->post_norms) {
            snprintf(a, sizeof a, "dit.blk.%d.final_layernorm.weight", i);
            L->ln_fin = up_f32(g, a, Dh);
        }
        snprintf(a, sizeof a, "dit.blk.%d.attn_q_norm.weight", i);
        L->q_norm = up_f32(g, a, m->dit_hd);
        snprintf(a, sizeof a, "dit.blk.%d.attn_k_norm.weight", i);
        L->k_norm = up_f32(g, a, m->dit_hd);
        snprintf(a, sizeof a, "dit.blk.%d.adaln_table", i);
        table[i] = host_f32(g, a, (int64_t)6 * Dh);
    }
    m->st0 = up_packed_pad(m, g, "dit.state_proj.0.weight", m->max_state, m->sp, Dh, i8, 0);
    m->st2 = up_packed1(m, g, "dit.state_proj.2.weight", Dh, i8, 1);
    m->ain0 = up_packed_pad(m, g, "dit.action_proj.0.weight", m->ad, m->adp, Dh, i8, 0);
    m->ain2 = up_packed1(m, g, "dit.action_proj.2.weight", Dh, i8, 1);
    m->aout0 = up_packed_pad(m, g, "dit.action_out.0.weight", Dh, Dh, m->aout_midp, i8, 0);
    m->aout2 = up_packed_pad(m, g, "dit.action_out.2.weight", m->aout_mid, m->aout_midp, m->adp,
                             i8, 0);
    m->sink = up_f32(g, "dit.sink.weight", Dh);
    pw temb0 = up_packed1(m, g, "dit.t_embedder.0.weight", 256, i8, 0);
    pw temb2 = up_packed1(m, g, "dit.t_embedder.2.weight", Dh, i8, 1);
    pw tproj = up_packed1(m, g, "dit.t_proj.weight", Dh, i8, 1);
    float *tproj_b = up_f32(g, "dit.t_proj.bias", 6 * Dh);
    bake_mods(m, table, &temb0, &temb2, &tproj, tproj_b);
    for (int i = 0; i < nl; ++i)
        free(table[i]);
    free(table);
    /* temb / t_proj are only needed to bake the modulation */
    CHECK_HIP(hipFree(temb0.p));
    CHECK_HIP(hipFree(temb2.p));
    CHECK_HIP(hipFree(tproj.p));
    if (temb0.scale)
        CHECK_HIP(hipFree(temb0.scale));
    if (temb2.scale)
        CHECK_HIP(hipFree(temb2.scale));
    if (tproj.scale)
        CHECK_HIP(hipFree(tproj.scale));
    CHECK_HIP(hipFree(tproj_b));

    float mean[64] = { 0 }, stdv[64] = { 0 }, mask[64] = { 0 };
    if (kv_floats(cfg_kv(m, "action_mean"), mean, m->ad) ||
        kv_floats(cfg_kv(m, "action_std"), stdv, m->ad)) {
        fprintf(stderr, "vla-hip(xr0): action mean/std missing\n");
        exit(2);
    }
    for (int i = 0; i < m->ad; ++i)
        mask[i] = stdv[i] > 1e-5f ? 1.f : 0.f;
    m->mean = upload(mean, (size_t)m->adp * 4);
    m->stdv = upload(stdv, (size_t)m->adp * 4);
    m->amask = upload(mask, (size_t)m->adp * 4);
}

static void alloc_activations(xr0_model *m) {
    const int V = m->max_views, R = V * m->n_patch, H = m->vit_h, D = m->lm_h, S = m->max_seq;
    const int nimg = V * m->ntok, Dh = m->dit_h, Q = m->nq_dit, kv = m->n_kv * m->hd;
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
    m->d_mf = dmalloc((size_t)nimg * m->merged * 4);
    m->d_mmid = dmalloc((size_t)nimg * m->merged * 2);
    m->d_img_emb = dmalloc((size_t)nimg * D * 4);

    const int qkv_w = (m->n_q + 2 * m->n_kv) * m->hd;
    m->d_h = dmalloc((size_t)S * D * 4);
    m->d_xb = dmalloc((size_t)S * qkv_w * 2); /* attn out is n_q * hd, which is D */
    m->d_qkv = dmalloc((size_t)S * qkv_w * 4);
    m->d_q = dmalloc((size_t)S * m->n_q * m->hd * 4);
    m->d_k = dmalloc((size_t)S * kv * 4);
    m->d_gu = dmalloc((size_t)S * 2 * m->lm_inter * 4);
    m->d_act = dmalloc((size_t)S * m->lm_inter * 2);
    m->d_pos = dmalloc((size_t)4 * S * 4);
    m->d_img_idx = dmalloc((size_t)nimg * 4);
    m->scores_floats = (size_t)m->n_q * S * S;
    m->tmp_floats = (size_t)S * m->n_q * m->hd;
    m->d_scores = dmalloc(m->scores_floats * 4);
    m->d_tmp = dmalloc(m->tmp_floats * 4);
    m->d_ck = calloc((size_t)m->dit_layers, sizeof(float *));
    m->d_cv = calloc((size_t)m->dit_layers, sizeof(float *));
    /* rows seq.. hold the DiT's own K / V of the current step */
    const int Sk = S + Q;
    for (int i = 0; i < m->dit_layers; ++i) {
        m->d_ck[i] = dmalloc((size_t)Sk * kv * 4);
        m->d_cv[i] = dmalloc((size_t)Sk * kv * 4);
    }
    m->d_hh = dmalloc((size_t)Q * Dh * 4);
    m->d_xn = dmalloc((size_t)Q * Dh * 4);
    m->d_mid = dmalloc((size_t)m->ah * Dh * 4);
    m->d_ae = dmalloc((size_t)m->ah * Dh * 4);
    m->d_st = dmalloc((size_t)Dh * 4);
    m->d_noisy = dmalloc((size_t)m->ah * m->adp * 4);
    m->d_a0 = dmalloc((size_t)m->ah * m->aout_midp * 4);
    m->d_x = dmalloc((size_t)m->ah * m->adp * 4);
    m->d_state = dmalloc((size_t)m->sp * 4);
    m->d_ws = dmalloc((size_t)m->dit_heads * Q * Sk * 4);
    m->d_mask = dmalloc((size_t)Q * Sk * 4);
    m->d_bf = dmalloc((size_t)Q * 2 * m->dit_ff * 2);
    m->d_abf = dmalloc((size_t)m->ah * Dh * 2);
    m->d_dpos = dmalloc((size_t)4 * Q * 4);
    m->h_emb = calloc((size_t)S * D, 4);
}

/* ---------------------------------------------------------------------------- */

static void run_merger(xr0_model *m, const merger *M, const float *x, int pre, int n, float *out) {
    if (pre)
        vk_layernorm(x, M->nw, M->nb, NULL, m->d_mx, 4 * n, m->vit_h, m->vit_eps, m->stream);
    else
        vk_layernorm(x, M->nw, M->nb, NULL, m->d_mx, n, m->merged, m->vit_eps, m->stream);
    lin_p(m, &M->w1, m->d_mx, m->merged, m->d_mmid, m->merged, m->merged, m->merged, n, M->b1, 0,
          gelu_epi(m));
    lin_p(m, &M->w2, m->d_mmid, m->merged, out, m->lm_h, m->lm_h, m->merged, n, M->b2, 0,
          VK_EPI_F32);
}

static void run_vision(xr0_model *m) {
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
        attn(m, x, 3 * H, x + H, 3 * H, x + 2 * H, 3 * H, m->d_vb, P, P, m->vit_heads,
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
        run_merger(m, &m->mg[j], m->ds_idx[j] < m->vit_layers ? m->d_stash[j] : m->d_hv, 0, n,
                   m->d_ds[j]);
    run_merger(m, &m->mg[3], m->d_hv, 1, n, m->d_img_emb);
}

static void run_lm(xr0_model *m) {
    hipStream_t s = m->stream;
    const int T = m->seq, D = m->lm_h, qf = m->n_q * m->hd, kv = m->n_kv * m->hd;
    const int qkv_w = qf + 2 * kv;
    vk_scatter_rows(m->d_img_emb, D, m->d_img_idx, m->d_h, D, m->n_img, D, 0, s);
    for (int l = 0; l < m->lm_layers; ++l) {
        const lm_layer *L = &m->lm[l];
        float *kdst = l >= m->kv_start ? m->d_ck[l - m->kv_start] : m->d_k;
        /* unsaved V lives in d_gu until this layer's FFN reuses it */
        float *vuse = l >= m->kv_start ? m->d_cv[l - m->kv_start] : m->d_gu;
        vk_rmsnorm(m->d_h, L->attn_norm, NULL, m->d_xb, T, D, m->rms_eps, s);
        lin_p(m, &L->wqkv, m->d_xb, D, m->d_qkv, qkv_w, qkv_w, D, T, NULL, 0, VK_EPI_F32);
        vk_qk_norm_imrope(m->d_qkv, qkv_w, T, m->n_q, m->n_kv, m->hd, L->q_norm, L->k_norm,
                          m->rms_eps, m->d_pos, m->sections, m->rope_base, m->d_q, kdst, s);
        /* raw V, packed out of the [q | k | v] row */
        vk_copy2d(m->d_qkv + qf + kv, qkv_w, vuse, kv, T, kv, s);
        attn(m, m->d_q, qf, kdst, kv, vuse, kv, m->d_xb, T, T, m->n_q, m->n_kv, m->hd, 1, 1, 0, 0);
        lin_p(m, &L->wo, m->d_xb, qf, m->d_h, D, D, qf, T, NULL, 1, VK_EPI_F32);
        vk_rmsnorm(m->d_h, L->ffn_norm, NULL, m->d_xb, T, D, m->rms_eps, s);
        lin_p(m, &L->wgu, m->d_xb, D, m->d_gu, 2 * m->lm_inter, 2 * m->lm_inter, D, T, NULL, 0,
              VK_EPI_F32);
        vk_silu_mul_bf16(m->d_gu, m->d_act, T, m->lm_inter, s);
        lin_p(m, &L->wdown, m->d_act, m->lm_inter, m->d_h, D, D, m->lm_inter, T, NULL, 1,
              VK_EPI_F32);
        if (l >= m->ds_start && l < m->ds_start + 3)
            vk_scatter_rows(m->d_ds[l - m->ds_start], D, m->d_img_idx, m->d_h, D, m->n_img, D, 1,
                            s);
    }
}

static void dit_attn(xr0_model *m, const float *q, const float *k, const float *v) {
    const int Q = m->nq_dit, H = m->dit_heads, hd = m->dit_hd, S = m->seq + Q;
    const float scale = 1.0f / sqrtf((float)hd);
    if (vk_attn_small_f32_bf16out(q, H * hd, k, H * hd, v, H * hd, m->d_mask, S, m->d_bf, H * hd,
                                  Q, S, H, hd, scale, m->d_ws, (size_t)H * Q * S, m->stream)) {
        fprintf(stderr, "vla-hip(xr0): DiT attention %d x %d (hd %d) unsupported\n", Q, S, hd);
        exit(3);
    }
}

static void run_dit(xr0_model *m) {
    hipStream_t s = m->stream;
    const int Dh = m->dit_h, Q = m->nq_dit, ah = m->ah, ad = m->adp, nl = m->dit_layers;
    const int qkv_w = 3 * Dh, ff = m->dit_ff, mid = m->aout_midp;
    /* state token, once */
    vk_f32_to_bf16(m->d_state, m->d_abf, m->sp, s);
    lin_p(m, &m->st0, m->d_abf, m->sp, m->d_st, Dh, Dh, m->sp, 1, NULL, 0, VK_EPI_F32);
    vk_gelu_tanh_f32(m->d_st, 1, Dh, Dh, s);
    vk_f32_to_bf16(m->d_st, m->d_abf, Dh, s);
    lin_p(m, &m->st2, m->d_abf, Dh, m->d_xn, Dh, Dh, Dh, 1, NULL, 0, VK_EPI_F32);
    vk_copy2d(m->d_xn, Dh, m->d_st, Dh, 1, Dh, s);

    for (int st = 0; st < m->steps; ++st) {
        vk_copy2d(m->d_x, ad, m->d_noisy, ad, ah, ad, s);
        vk_mul_cols(m->d_noisy, m->amask, ah, ad, s);
        vk_f32_to_bf16(m->d_noisy, m->d_abf, (int64_t)ah * ad, s);
        lin_p(m, &m->ain0, m->d_abf, ad, m->d_mid, Dh, Dh, ad, ah, NULL, 0, VK_EPI_F32);
        vk_gelu_tanh_f32(m->d_mid, ah, Dh, Dh, s);
        vk_f32_to_bf16(m->d_mid, m->d_abf, (int64_t)ah * Dh, s);
        lin_p(m, &m->ain2, m->d_abf, Dh, m->d_ae, Dh, Dh, Dh, ah, NULL, 0, VK_EPI_F32);

        vk_copy2d(m->sink, Dh, m->d_hh, Dh, 1, Dh, s);
        vk_copy2d(m->d_st, Dh, m->d_hh + Dh, Dh, 1, Dh, s);
        vk_copy2d(m->d_ae, Dh, m->d_hh + 2 * Dh, Dh, ah, Dh, s);

        /* the residual of the previous layer's FFN, folded into the next norm */
        const float *pend = NULL;
        for (int j = 0; j < nl; ++j) {
            const dit_layer *L = &m->dit[j];
            const float *mod = m->d_mod + ((size_t)st * nl + j) * 6 * Dh;
            const float *sh = mod, *sc = mod + Dh, *ga = mod + 2 * Dh;
            const float *sh2 = mod + 3 * Dh, *sc2 = mod + 4 * Dh, *ga2 = mod + 5 * Dh;
            float *ck = m->d_ck[j], *cv = m->d_cv[j];
            vk_res_rmsnorm_mod_bf16(m->d_hh, pend ? m->d_xn : NULL, pend, L->ln_in, sc, sh, m->d_bf,
                                    Q, Dh, m->rms_eps, s);
            lin_p(m, &L->wqkv, m->d_bf, Dh, m->d_qkv, qkv_w, qkv_w, Dh, Q, L->bqkv, 0, VK_EPI_F32);
            vk_qk_norm_imrope(m->d_qkv, qkv_w, Q, m->dit_heads, m->dit_heads, m->dit_hd, L->q_norm,
                              L->k_norm, m->rms_eps, m->d_dpos, m->sections, m->rope_base, m->d_q,
                              ck + (size_t)m->seq * Dh, s);
            vk_copy2d(m->d_qkv + 2 * Dh, qkv_w, cv + (size_t)m->seq * Dh, Dh, Q, Dh, s);
            dit_attn(m, m->d_q, ck, cv);
            lin_p(m, &L->wo, m->d_bf, Dh, m->d_xn, Dh, Dh, Dh, Q, NULL, 0, VK_EPI_F32);
            if (L->ln_mid) {
                vk_res_gate(m->d_hh, m->d_xn, ga, Q, Dh, s);
                vk_rmsnorm(m->d_hh, L->ln_mid, m->d_hh, NULL, Q, Dh, m->rms_eps, s);
                vk_res_rmsnorm_mod_bf16(m->d_hh, NULL, NULL, L->ln_post, sc2, sh2, m->d_bf, Q, Dh,
                                        m->rms_eps, s);
            } else {
                vk_res_rmsnorm_mod_bf16(m->d_hh, m->d_xn, ga, L->ln_post, sc2, sh2, m->d_bf, Q, Dh,
                                        m->rms_eps, s);
            }
            lin_p(m, &L->wgu, m->d_bf, Dh, m->d_gu, 2 * ff, 2 * ff, Dh, Q, NULL, 0, VK_EPI_F32);
            vk_silu_mul_bf16(m->d_gu, m->d_bf, Q, ff, s);
            lin_p(m, &L->wdown, m->d_bf, ff, m->d_xn, Dh, Dh, ff, Q, NULL, 0, VK_EPI_F32);
            pend = ga2;
            if (L->ln_fin) {
                vk_res_gate(m->d_hh, m->d_xn, ga2, Q, Dh, s);
                vk_rmsnorm(m->d_hh, L->ln_fin, m->d_hh, NULL, Q, Dh, m->rms_eps, s);
                pend = NULL;
            }
        }
        if (pend)
            vk_res_gate(m->d_hh, m->d_xn, pend, Q, Dh, s);
        vk_f32_to_bf16(m->d_hh + 2 * Dh, m->d_abf, (int64_t)ah * Dh, s);
        lin_p(m, &m->aout0, m->d_abf, Dh, m->d_a0, mid, mid, Dh, ah, NULL, 0, VK_EPI_F32);
        vk_gelu_tanh_f32(m->d_a0, ah, mid, mid, s);
        vk_f32_to_bf16(m->d_a0, m->d_abf, (int64_t)ah * mid, s);
        lin_p(m, &m->aout2, m->d_abf, mid, m->d_noisy, ad, ad, mid, ah, NULL, 0, VK_EPI_F32);
        vk_euler(m->d_x, m->d_noisy, m->d_zero, ah, ad, m->dt, s);
    }
    vk_affine_cols(m->d_x, m->stdv, m->mean, ah, ad, s);
}

static void run_forward(xr0_model *m, int timing) {
    hipStream_t s = m->stream;
    if (timing)
        CHECK_HIP(hipEventRecord(m->ev[0], s));
    run_vision(m);
    if (timing)
        CHECK_HIP(hipEventRecord(m->ev[1], s));
    run_lm(m);
    if (timing)
        CHECK_HIP(hipEventRecord(m->ev[2], s));
    run_dit(m);
    if (timing)
        CHECK_HIP(hipEventRecord(m->ev[3], s));
}

static hipGraphExec_t capture_graph(xr0_model *m) {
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

static void image_patches(const xr0_model *m, const uint8_t *rgb, const float *rgbf, uint16_t *out) {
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

/* M-RoPE positions as models/xr0.cpp writes them. One image block is grid^2 tokens. */
static int mrope_xr0(const int32_t *ids, int seq, int image_token, int grid, int32_t *pp,
                     int *max_pos) {
    const int g2 = grid * grid;
    int i = 0, counter = 0, mx = 0;
    while (i < seq) {
        if (ids[i] == image_token) {
            if (i + g2 > seq) {
                fprintf(stderr, "vla-hip(xr0): image block runs past the prompt\n");
                return -1;
            }
            for (int k = 0; k < g2; ++k)
                if (ids[i + k] != image_token) {
                    fprintf(stderr, "vla-hip(xr0): image block is not %d contiguous pads\n", g2);
                    return -1;
                }
            const int base = counter;
            for (int r = 0; r < grid; ++r)
                for (int c = 0; c < grid; ++c) {
                    const int t = i + r * grid + c;
                    pp[t] = base;
                    pp[seq + t] = base + r;
                    pp[2 * seq + t] = base + c;
                    if (base + r > mx)
                        mx = base + r;
                    if (base + c > mx)
                        mx = base + c;
                }
            counter = base + grid;
            i += g2;
        } else {
            int j = i;
            while (j < seq && ids[j] != image_token)
                ++j;
            const int base = counter;
            for (int p = 0; p < j - i; ++p) {
                pp[i + p] = pp[seq + i + p] = pp[2 * seq + i + p] = base + p;
                if (base + p > mx)
                    mx = base + p;
            }
            counter = base + (j - i);
            i = j;
        }
    }
    memcpy(pp + 3 * seq, pp, (size_t)seq * sizeof(int32_t));
    *max_pos = mx;
    return 0;
}

static int upload_inputs(xr0_model *m, const vla_inputs_host *in) {
    hipStream_t s = m->stream;
    const int V = in->n_views, D = m->lm_h, nimg = V * m->ntok, seq = in->n_tokens;
    if (seq < 1 || seq > m->max_seq) {
        fprintf(stderr, "vla-hip(xr0): prompt of %d tokens (max %d)\n", seq, m->max_seq);
        return -1;
    }
    int slots = 0;
    for (int i = 0; i < seq; ++i)
        slots += in->tokens[i] == m->image_token;
    if (slots != nimg) {
        fprintf(stderr, "vla-hip(xr0): %d image-pad tokens for %d views; expected %d\n", slots, V,
                nimg);
        return -1;
    }
    int32_t *pp = malloc((size_t)4 * seq * 4);
    int32_t *img_idx = malloc((size_t)nimg * 4);
    int ni = 0, mx = 0;
    for (int p = 0; p < seq; ++p)
        if (in->tokens[p] == m->image_token)
            img_idx[ni++] = p;
    if (mrope_xr0(in->tokens, seq, m->image_token, m->grid / m->merge, pp, &mx)) {
        free(pp);
        free(img_idx);
        return -1;
    }
    memset(m->h_emb, 0, (size_t)seq * D * 4);
    for (int i = 0; i < seq; ++i) {
        if (in->tokens[i] == m->image_token)
            continue;
        const int id = in->tokens[i];
        if (id < 0 || id >= m->vocab) {
            fprintf(stderr, "vla-hip(xr0): token %d out of range\n", id);
            free(pp);
            free(img_idx);
            return -1;
        }
        const uint16_t *src = m->tok_emb + (size_t)id * D;
        float *dst = m->h_emb + (size_t)i * D;
        for (int c = 0; c < D; ++c)
            dst[c] = bf16_to_f32(src[c]);
    }
    m->n_views = V;
    m->seq = seq;
    m->n_img = ni;
    m->vlm_max_pos = mx;
    CHECK_HIP(hipMemcpyAsync(m->d_h, m->h_emb, (size_t)seq * D * 4, hipMemcpyHostToDevice, s));
    CHECK_HIP(hipMemcpyAsync(m->d_pos, pp, (size_t)4 * seq * 4, hipMemcpyHostToDevice, s));
    CHECK_HIP(hipMemcpyAsync(m->d_img_idx, img_idx, (size_t)ni * 4, hipMemcpyHostToDevice, s));

    const int Q = m->nq_dit, S = seq + Q;
    int32_t dp[4 * 32];
    for (int i = 0; i < Q; ++i) {
        const int32_t p = mx + 1 + i;
        dp[i] = dp[Q + i] = dp[2 * Q + i] = dp[3 * Q + i] = p;
    }
    CHECK_HIP(hipMemcpyAsync(m->d_dpos, dp, (size_t)4 * Q * 4, hipMemcpyHostToDevice, s));
    float *mask = malloc((size_t)Q * S * 4);
    for (int q = 0; q < Q; ++q)
        for (int k = 0; k < S; ++k)
            mask[(size_t)q * S + k] = (k >= seq && k - seq > q) ? -INFINITY : 0.f;
    CHECK_HIP(hipMemcpyAsync(m->d_mask, mask, (size_t)Q * S * 4, hipMemcpyHostToDevice, s));

    const size_t per = (size_t)m->n_patch * m->patch_flat;
    uint16_t *patches = malloc((size_t)V * per * 2);
    for (int v = 0; v < V; ++v)
        image_patches(m, in->images[v], in->images_f32[v], patches + (size_t)v * per);
    CHECK_HIP(hipMemcpyAsync(m->d_patch, patches, (size_t)V * per * 2, hipMemcpyHostToDevice, s));
    float *state = calloc((size_t)m->sp, sizeof(float));
    for (int i = 0; i < in->n_state && i < m->max_state; ++i)
        state[i] = in->state[i];
    CHECK_HIP(hipMemcpyAsync(m->d_state, state, (size_t)m->sp * 4, hipMemcpyHostToDevice, s));
    float *noise = calloc((size_t)m->ah * m->adp, sizeof(float));
    for (int r = 0; r < m->ah; ++r)
        memcpy(noise + (size_t)r * m->adp, in->noise + (size_t)r * m->ad, (size_t)m->ad * 4);
    CHECK_HIP(hipMemcpyAsync(m->d_x, noise, (size_t)m->ah * m->adp * 4, hipMemcpyHostToDevice, s));
    CHECK_HIP(hipStreamSynchronize(s));
    free(noise);
    free(pp);
    free(img_idx);
    free(mask);
    free(patches);
    free(state);
    return 0;
}

/* ---------------------------------------------------------------------------- */

static void sibling_mmproj(const char *ckpt, const char *kp, char *out, size_t n) {
    const char *e = getenv("VLA_XR0_MMPROJ");
    if (e && *e) {
        snprintf(out, n, "%s", e);
        return;
    }
    snprintf(out, n, "%s", ckpt);
    char *sl = strrchr(out, '/');
    if (sl)
        sl[1] = '\0';
    else
        out[0] = '\0';
    const size_t L = strlen(out);
    snprintf(out + L, n - L, "%s-mmproj.gguf", kp);
}

xr0_model *xr0_model_load(const char *path, int max_views, const vla_hip_opts *opts) {
    xr0_model *m = calloc(1, sizeof(*m));
    if (!m)
        return NULL;
    if (opts)
        m->opts = *opts;
    m->max_views = max_views < 1 ? 1 : (max_views > VLA_MAX_VIEWS ? VLA_MAX_VIEWS : max_views);
    if (gguf_open(&m->g, path)) {
        free(m);
        return NULL;
    }
    {
        const gguf_kv *ak = gguf_find_kv(&m->g, "general.architecture");
        snprintf(m->kp, sizeof m->kp, "%s", ak && ak->s && !strcmp(ak->s, "xr1") ? "xr1" : "xr0");
    }
    char mp[4096];
    sibling_mmproj(path, m->kp, mp, sizeof mp);
    if (gguf_open(&m->gm, mp)) {
        fprintf(stderr, "vla-hip(xr0): cannot open mmproj %s (set VLA_XR0_MMPROJ)\n", mp);
        gguf_close(&m->g);
        free(m);
        return NULL;
    }
    CHECK_HIP(hipStreamCreateWithFlags(&m->stream, hipStreamNonBlocking));
    for (int i = 0; i < 4; ++i)
        CHECK_HIP(hipEventCreate(&m->ev[i]));
    load_config(m);
    fprintf(stderr, "vla-hip(xr0): packing vision + %d LM layers + %d DiT layers\n", m->lm_layers,
            m->dit_layers);
    load_vision(m);
    load_lm(m);
    load_dit(m);
    alloc_activations(m);
    CHECK_HIP(hipDeviceSynchronize());
    return m;
}

void xr0_model_get_dims(const xr0_model *m, vla_hip_dims *d) {
    d->chunk = m->ah;
    d->max_action_dim = m->ad;
    d->real_action_dim = m->ad;
    d->max_state_dim = m->max_state;
    d->image_side = m->side;
    d->num_steps = m->steps;
}

int xr0_model_predict(xr0_model *m, const vla_inputs_host *in, float *actions, vla_hip_stats *st) {
    const double t0 = vla_now_ms();
    if (in->n_views < 1 || in->n_views > m->max_views || in->side != m->side) {
        fprintf(stderr, "vla-hip(xr0): %d views of %d px; this model takes 1..%d views of %d px\n",
                in->n_views, in->side, m->max_views, m->side);
        return -1;
    }
    if (in->n_noise != m->ah * m->ad) {
        fprintf(stderr, "vla-hip(xr0): noise has %d floats, expected %d\n", in->n_noise,
                m->ah * m->ad);
        return -1;
    }
    for (int v = 0; v < in->n_views; ++v)
        if (!in->images[v] && !in->images_f32[v]) {
            fprintf(stderr, "vla-hip(xr0): view %d has no pixels\n", v);
            return -1;
        }
    if (upload_inputs(m, in))
        return -1;
    memset(st, 0, sizeof(*st));
    hipStream_t s = m->stream;
    const int key[4] = { m->n_views, m->seq, m->n_img, m->vlm_max_pos };
    const int graph = m->opts.use_graph && !m->opts.phase_timing;
    int gi = -1;
    if (graph) {
        for (int i = 0; i < XR0_GRAPHS && gi < 0; ++i)
            if (m->graph[i] && !memcmp(key, m->gkey[i], sizeof key))
                gi = i;
        if (gi < 0) {
            gi = 0;
            for (int i = 0; i < XR0_GRAPHS; ++i)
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
                fprintf(stderr, "vla-hip(xr0): graph capture failed; running eagerly\n");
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
    CHECK_HIP(hipMemcpy2DAsync(actions, (size_t)m->ad * 4, m->d_x, (size_t)m->adp * 4,
                               (size_t)m->ad * 4, (size_t)m->ah, hipMemcpyDeviceToHost, s));
    CHECK_HIP(hipStreamSynchronize(s));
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

void xr0_model_free(xr0_model *m) {
    if (!m)
        return;
    for (int i = 0; i < XR0_GRAPHS; ++i)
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
    free(m->dit);
    free(m->row);
    free(m->col);
    free(m->h_emb);
    free(m);
}
