/*
 * GR00T N1.7 on HIP, as vla.cpp runs it (src/models/gr00tn1d7.cpp): a Qwen3-VL
 * vision tower with deepstack mergers -> 16 Qwen3-VL LM layers -> VL layer
 * norm and 4 VL self-attention layers -> an AlternateVLDiT flow-matching head
 * (Euler steps over one state token and the action horizon).
 *
 * VLA-JEPA (src/models/vla_jepa.cpp) is the same tower and LM, all 28 layers,
 * without the VL layers: the last hidden states at the 32 <|embodied_action|>
 * tokens are what a DiT-B cross-attends to, over the state token, 32 learned
 * future tokens and the action horizon.
 *
 * Numeric contract follows vla.cpp's CPU path: BF16 weights multiply BF16
 * activations (rounded to nearest even) with f32 accumulation; norms, RoPE,
 * softmax, attention and the residual streams stay f32; the embodiment state
 * and action MLPs run in f32 (vla.cpp widens their weights at load).
 */
#include "gr00t_internal.h"

#include "gguf.h"
#include "vla_kernels.h"

#include <hip/hip_runtime_api.h>
#include <math.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#define CHECK_HIP(x)                                                                   \
    do {                                                                               \
        hipError_t e_ = (x);                                                           \
        if (e_ != hipSuccess) {                                                        \
            fprintf(stderr, "vla-hip(gr00t): %s:%d %s: %s\n", __FILE__, __LINE__, #x, \
                    hipGetErrorString(e_));                                            \
            exit(3);                                                                   \
        }                                                                              \
    } while (0)

/* Tail slack covers the WMMA GEMMs reading a partial last row tile of X. */
#define DM_SLACK ((size_t)512 << 10)
#define DM_SLACK_W ((size_t)64 << 10)
#define GR00T_GRAPHS 8

/*
 * Weights for the packed GEMM: vk_pack_bf16, vk_pack_bf16_grp when grp is
 * set, or vk_quant_pack_i8 when scale is set.
 */
typedef struct {
    void *p;
    float *scale;
    int grp;
} pw;

typedef struct {
    pw wqkv, wo, wfc1, wfc2;
    float *bqkv, *bo, *bfc1, *bfc2, *ln1w, *ln1b, *ln2w, *ln2b;
} vit_layer;

/* Patch merger: layer norm, fc1 (merged -> merged), GELU-erf, fc2 (merged -> lm_h). */
typedef struct {
    float *nw, *nb, *b1, *b2;
    pw w1, w2;
} merger;

typedef struct {
    pw wqkv, wo, wgu, wdown; /* wqkv = [q|k|v] rows, wgu = [gate|up] rows */
    float *attn_norm, *q_norm, *k_norm, *ffn_norm;
} lm_layer;

typedef struct {
    pw wqkv, wo, wff0, wff2;
    float *bqkv, *bo, *bff0, *bff2, *ln1w, *ln1b, *ln2w, *ln2b;
} vlsa_layer;

typedef struct {
    int self;    /* self-attention on [q|k|v] rows; else cross-attention on precomputed K/V */
    int enc_txt; /* cross: keys are the text rows of the VL embeddings, else the image rows
                    (VLA-JEPA: the conditioning rows) */
    pw wq;       /* self: [q|k|v] rows, cross: q rows */
    pw wkv;      /* cross: [k|v] rows over the VL embedding width */
    pw wo, wff0, wff2;
    float *bq, *bkv, *bo, *bff0, *bff2;
    float *kv;   /* cross: f32 [rows][2 * dit_h] for the current inputs */
} dit_layer;

/* f32 linear [out][in] (an embodiment slice of vla.cpp's stacked MLPs). */
typedef struct {
    float *w, *b;
    float *wq; /* w in lane-quad order (vk_f32_pack_quad) when in > 256, else NULL */
    int in, out;
} f32_lin;

struct gr00t_model {
    vla_hip_opts opts;
    gguf_file g;
    hipStream_t stream;
    hipEvent_t ev[4];
    /* forward graphs for the last few geometries (views, sequence, image and text tokens) */
    hipGraphExec_t graph[GR00T_GRAPHS];
    int gkey[GR00T_GRAPHS][4];
    unsigned gused[GR00T_GRAPHS], gtick;

    /* config */
    int vit_h, vit_layers, vit_heads, vit_hd, vit_inter, patch, temporal, merge, side, grid;
    int n_patch, num_pos, patch_flat, merged, ntok, ds_idx[3];
    float vit_eps, conn_eps, vit_theta;
    int lm_h, lm_layers, n_q, n_kv, hd, lm_inter, vocab, image_token, sections[3];
    float rms_eps, rope_base;
    int vlsa_layers, vlsa_heads, vlsa_hd, vlsa_ff;
    float vlln_eps, vlsa_eps;
    int dit_h, dit_layers, dit_heads, dit_hd, dit_ff, interleave, every2, ah, ad, max_state;
    int steps, buckets, emb_dim, emb_id, max_seq, max_views;
    int expert_i8; /* VLA_HIP_EXPERT_I8=1: DiT GEMM weights in int8 (W8A16) */
    int i8_ffn;    /* VLA_HIP_GR00T_I8_FFN=1 with it: the FFN weights only */
    float ln_eps, out_eps;
    int jepa;            /* vla_jepa GGUF */
    /*
     * ViT attention on fp16 WMMA (vk_flash_attn_wide, f32 softmax) instead of
     * the exact f32 kernel: VLA-JEPA by default, VLA_HIP_VIT_FLASH=0 / 1 forces
     * it. On GR00T N1.7's recorded LIBERO requests it moved the actions further
     * from vla.cpp's (1 - cos 8.0e-5 -> 1.3e-4 on libero_spatial), so it is off there.
     */
    int vit_flash;
    int nf, emb_token;   /* VLA-JEPA: future tokens, <|embodied_action|> id */
    const char *dit_blk; /* tensor prefix of the DiT blocks */
    const char *dit_out; /* of time_emb and proj_out */

    /* vision weights and per-view tables tiled max_views times */
    pw patch_w;
    float *patch_b, *pos_rep, *cos_rep, *sin_rep;
    vit_layer *vit;
    merger mg[4]; /* deepstack 0..2, then the final merger */
    int *row, *col; /* patch grid coordinates in merge-block order */

    lm_layer *lm;
    const uint16_t *tok_emb; /* host mmap, [vocab][lm_h] bf16 */
    float *vlln_w, *vlln_b;
    vlsa_layer *vlsa;

    dit_layer *dit;
    pw po2w;
    float *po2b;
    float *d_mods;   /* [steps][dit_layers + 1][2 * dit_h] adaLN scale|shift (proj_out: shift|scale) */
    float *d_cat;    /* [steps][ah][2 * emb_dim]: action embedding (per step) | tau (set at load) */
    float *pos_embd; /* [rows][emb_dim], rows 0..ah-1 used */
    float *d_fut;    /* VLA-JEPA future tokens [nf][dit_h] */
    f32_lin se1, se2, ae1, ae2, ae3, ad1, ad2;

    /* per-predict geometry */
    int n_views, seq, n_img, n_txt;

    /* activations */
    uint16_t *d_patch, *d_vb, *d_vgelu, *d_mx, *d_mmid;
    float *d_hv, *d_vqkv, *d_stash[3], *d_mf, *d_img_emb, *d_ds[3];
    float *d_h, *d_qkv, *d_q, *d_k, *d_gu, *d_vl, *d_tmp, *d_scores;
    uint16_t *d_xb, *d_act, *d_vlimg, *d_vltxt;
    int32_t *d_pos, *d_img_idx, *d_txt_idx;
    size_t scores_floats, tmp_floats;
    float *d_hh, *d_dqkv, *d_xw2, *d_po, *d_dec1, *d_x, *d_state, *d_sh1, *d_sfeat;
    uint16_t *d_nb, *d_dattb, *d_dffb;
    uint16_t *d_cond;               /* VLA-JEPA conditioning [nf][lm_h] */
    int32_t *d_emb_idx, *h_emb_idx; /* its prompt positions */
    float *h_emb; /* host [max_seq][lm_h] prompt embeddings */
};

/* ---------------------------------------------------------------------------- */

static void *dmalloc_s(size_t n, size_t slack) {
    void *p = NULL;
    CHECK_HIP(hipMalloc(&p, n + slack));
    /* hipMemset is async on the null stream, which our non-blocking stream does not wait on */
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

static const gguf_tensor *need_t(gr00t_model *m, const char *name) {
    const gguf_tensor *t = gguf_find(&m->g, name);
    if (!t) {
        fprintf(stderr, "vla-hip(gr00t): missing tensor %s\n", name);
        exit(2);
    }
    return t;
}

static float *host_f32(gr00t_model *m, const char *name, int64_t expect) {
    const gguf_tensor *t = need_t(m, name);
    if (expect && gguf_nelem(t) != expect) {
        fprintf(stderr, "vla-hip(gr00t): %s has %lld elements, expected %lld\n", name,
                (long long)gguf_nelem(t), (long long)expect);
        exit(2);
    }
    float *h = malloc((size_t)gguf_nelem(t) * 4);
    if (gguf_read_f32(t, h))
        exit(2);
    return h;
}

static float *up_f32(gr00t_model *m, const char *name, int64_t expect) {
    float *h = host_f32(m, name, expect);
    float *d = upload(h, (size_t)gguf_nelem(need_t(m, name)) * 4);
    free(h);
    return d;
}

/* bf16 [out_i][in] matrices stacked along out into one device matrix. */
static uint16_t *up_bf16_cat(gr00t_model *m, const char *const *names, int n, int64_t in) {
    int64_t rows = 0;
    for (int i = 0; i < n; ++i) {
        const gguf_tensor *t = need_t(m, names[i]);
        if (t->type != GGUF_T_BF16 || t->ne[0] != in) {
            fprintf(stderr, "vla-hip(gr00t): %s: expected bf16 with %lld inputs\n", names[i],
                    (long long)in);
            exit(2);
        }
        rows += t->ne[1];
    }
    uint16_t *d = dmalloc_s((size_t)(rows * in) * 2, DM_SLACK_W);
    int64_t off = 0;
    for (int i = 0; i < n; ++i) {
        const gguf_tensor *t = need_t(m, names[i]);
        CHECK_HIP(hipMemcpy(d + off, t->data, t->nbytes, hipMemcpyHostToDevice));
        off += t->ne[1] * in;
    }
    return d;
}

static uint16_t *up_bf16(gr00t_model *m, const char *name, int64_t in) {
    return up_bf16_cat(m, &name, 1, in);
}

/*
 * up_bf16_cat repacked for the packed GEMM, in int8 when i8. grp: for weights
 * the mid-T GEMM reads (prefix rows), in vk_pack_bf16_grp's column groups
 * when bf16 and the rows allow it.
 */
static pw up_packed(gr00t_model *m, const char *const *names, int n, int64_t in, int i8,
                    int grp) {
    int64_t rows = 0;
    for (int i = 0; i < n; ++i)
        rows += need_t(m, names[i])->ne[1];
    uint16_t *w = up_bf16_cat(m, names, n, in);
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
        fprintf(stderr, "vla-hip(gr00t): cannot pack %s (%lld x %lld)\n", names[0],
                (long long)rows, (long long)in);
        exit(3);
    }
    CHECK_HIP(hipStreamSynchronize(m->stream));
    CHECK_HIP(hipFree(w));
    return r;
}

static pw up_packed1(gr00t_model *m, const char *name, int64_t in, int i8, int grp) {
    return up_packed(m, &name, 1, in, i8, grp);
}

/* f32 biases concatenated into one device vector. */
static float *up_f32_cat(gr00t_model *m, const char *const *names, int n) {
    int64_t total = 0;
    for (int i = 0; i < n; ++i)
        total += gguf_nelem(need_t(m, names[i]));
    float *h = malloc((size_t)total * 4);
    int64_t off = 0;
    for (int i = 0; i < n; ++i) {
        const gguf_tensor *t = need_t(m, names[i]);
        if (gguf_read_f32(t, h + off))
            exit(2);
        off += gguf_nelem(t);
    }
    float *d = upload(h, (size_t)total * 4);
    free(h);
    return d;
}

static float bf16_to_f32(uint16_t b) {
    const uint32_t u = (uint32_t)b << 16;
    float f;
    memcpy(&f, &u, 4);
    return f;
}

static uint16_t f32_to_bf16(float f) {
    uint32_t u;
    memcpy(&u, &f, 4);
    if ((u & 0x7fffffffu) > 0x7f800000u)
        return (uint16_t)((u >> 16) | 64);
    return (uint16_t)((u + (0x7fffu + ((u >> 16) & 1u))) >> 16);
}

/*
 * The lane-quad copy lin_f32 reads (vk_gemm_f32q_epi, same sums): 1.2-1.9x the
 * rows kernel from 1024 inputs up, slower at the action encoder's 132.
 */
static void pack_quad(gr00t_model *m, f32_lin *L) {
    L->wq = NULL;
    if (L->in <= 256)
        return;
    L->wq = dmalloc_s(vk_f32_quad_elems(L->out, L->in) * 4, DM_SLACK_W);
    if (vk_f32_pack_quad(L->w, L->wq, L->out, L->in, m->stream)) {
        fprintf(stderr, "vla-hip(gr00t): quad pack %dx%d failed\n", L->out, L->in);
        exit(3);
    }
}

/*
 * Embodiment slice of a stacked [out][in][n_emb] (ggml order) weight and its
 * [out][n_emb] bias, as vla.cpp's ActionExpert::declare reads it: the slab of
 * one embodiment is [in][out] (out fastest) and becomes W [out][in] in f32.
 */
static void up_emb_lin(gr00t_model *m, const char *pfx, f32_lin *L) {
    char wn[160], bn[160];
    snprintf(wn, sizeof wn, "aex.%s.W", pfx);
    snprintf(bn, sizeof bn, "aex.%s.b", pfx);
    const gguf_tensor *W = need_t(m, wn), *B = need_t(m, bn);
    const int out = (int)W->ne[0], in = (int)W->ne[1], ne = (int)W->ne[2];
    if (W->type != GGUF_T_BF16 || B->type != GGUF_T_BF16 || B->ne[0] != out || B->ne[1] != ne ||
        m->emb_id >= ne) {
        fprintf(stderr, "vla-hip(gr00t): %s: expected bf16 [%d][%d][n] with embodiment %d\n", wn,
                out, in, m->emb_id);
        exit(2);
    }
    const uint16_t *ws = (const uint16_t *)W->data + (size_t)m->emb_id * in * out;
    const uint16_t *bs = (const uint16_t *)B->data + (size_t)m->emb_id * out;
    float *w = malloc((size_t)in * out * 4), *b = malloc((size_t)out * 4);
    for (int o = 0; o < out; ++o) {
        for (int i = 0; i < in; ++i)
            w[(size_t)o * in + i] = bf16_to_f32(ws[(size_t)i * out + o]);
        b[o] = bf16_to_f32(bs[o]);
    }
    L->w = upload(w, (size_t)in * out * 4);
    L->b = upload(b, (size_t)out * 4);
    L->in = in;
    L->out = out;
    pack_quad(m, L);
    free(w);
    free(b);
}

/* A plain [out][in] linear in f32 (VLA-JEPA's encoders, which vla.cpp also widens). */
static void up_lin(gr00t_model *m, const char *pfx, f32_lin *L) {
    char wn[160], bn[160];
    snprintf(wn, sizeof wn, "%s.weight", pfx);
    snprintf(bn, sizeof bn, "%s.bias", pfx);
    const gguf_tensor *W = need_t(m, wn);
    L->in = (int)W->ne[0];
    L->out = (int)W->ne[1];
    L->w = up_f32(m, wn, (int64_t)L->in * L->out);
    L->b = up_f32(m, bn, L->out);
    pack_quad(m, L);
}

/* ---------------------------------------------------------------------------- */

/* Y[T][N] = X . W^T (+ bias); acc: Y += (X . W^T + bias), the residual add vla.cpp does. */
static void lin(gr00t_model *m, const uint16_t *W, const uint16_t *X, int ldx, float *Y, int ldy,
                int N, int K, int T, const float *bias, int acc) {
    hipStream_t s = m->stream;
    if (!vk_gemm_bf16_ex(W, X, ldx, Y, ldy, N, K, T, acc ? 1.f : 0.f, bias, VK_EPI_F32, s))
        return;
    float *dst = bias && acc ? m->d_tmp : Y;
    const int ld = bias && acc ? N : ldy;
    if ((size_t)T * N > m->tmp_floats && dst == m->d_tmp) {
        fprintf(stderr, "vla-hip(gr00t): GEMM scratch too small (%dx%d)\n", T, N);
        exit(3);
    }
    if (vk_gemm_bf16(W, X, ldx, dst, ld, N, K, T, acc && !bias ? 1.f : 0.f, s)) {
        fprintf(stderr, "vla-hip(gr00t): GEMM %dx%d (T=%d) unsupported\n", N, K, T);
        exit(3);
    }
    if (bias && acc)
        vk_residual_add(Y, ldy, m->d_tmp, N, bias, T, N, s);
    else if (bias)
        vk_bias(Y, bias, T, N, ldy, s);
}

static int gelu_epi(const gr00t_model *m) {
    return m->opts.gelu_fp16_lut ? VK_EPI_GELU_BF16_LUT : VK_EPI_GELU_BF16;
}

/*
 * lin on packed weights: Y = X . W^T + bias (acc: Y += ...), or with
 * epi = gelu_epi() Y (bf16) = gelu_tanh(...). Rows go in even blocks of at
 * most 256 where the mid-T kernel takes the shape (bf16 weights, N and K
 * multiples of 128), else 192, the packed GEMM's limit; blocks of more than 64
 * rows take the mid-T kernel.
 */
static void lin_p(gr00t_model *m, const pw *W, const uint16_t *X, int ldx, void *Y, int ldy,
                  int N, int K, int T, const float *bias, int acc, int epi) {
    const size_t es = epi == VK_EPI_F32 ? 4 : 2;
    const int cap = !W->scale && N % 128 == 0 && K % 128 == 0 ? 256 : 192;
    const int nb = (T + cap - 1) / cap, per = ((T + nb - 1) / nb + 15) / 16 * 16;
    for (int r0 = 0; r0 < T; r0 += per) {
        const int t = T - r0 < per ? T - r0 : per;
        const uint16_t *xr = X + (size_t)r0 * ldx;
        void *yr = (char *)Y + (size_t)r0 * ldy * es;
        const float beta = acc ? 1.f : 0.f;
        if (W->grp) {
            if (t > 64 && !vk_gemm_packed_mid_grp(W->p, xr, ldx, yr, ldy, N, K, t, beta, bias,
                                                  epi, nb == 1, m->stream))
                continue;
            if (!vk_gemm_packed_ex_grp(W->p, xr, ldx, yr, ldy, N, K, t, beta, bias, epi,
                                       m->stream))
                continue;
            fprintf(stderr, "vla-hip(gr00t): packed GEMM %dx%d (T=%d) unsupported\n", N, K, t);
            exit(3);
        }
        if (!W->scale && t > 64 &&
            !vk_gemm_packed_mid(W->p, xr, ldx, yr, ldy, N, K, t, beta, bias, epi, m->stream))
            continue;
        if (vk_gemm_packed_ex(W->p, W->scale, xr, ldx, yr, ldy, N, K, t, beta, bias, epi,
                              m->stream)) {
            fprintf(stderr, "vla-hip(gr00t): packed GEMM %dx%d (T=%d) unsupported\n", N, K, t);
            exit(3);
        }
    }
}

/* lin_p for the ViT's hundreds of rows: all of them in one vk_gemm_packed_wide call. */
static void lin_v(gr00t_model *m, const pw *W, const uint16_t *X, int ldx, void *Y, int ldy,
                  int N, int K, int T, const float *bias, int acc, int epi) {
    if (W->grp || vk_gemm_packed_wide(W->p, X, ldx, Y, ldy, N, K, T, acc ? 1.f : 0.f, bias, epi,
                                      0, m->stream))
        lin_p(m, W, X, ldx, Y, ldy, N, K, T, bias, acc, epi);
}

/* f32 embodiment linear with an epilogue (vk_gemm_f32_epi), falling back to the plain GEMM. */
static void lin_f32(gr00t_model *m, const f32_lin *L, const float *X, int ldx, float *Y, int ldy,
                    int T, int epi, float dt) {
    hipStream_t s = m->stream;
    if (L->wq && !vk_gemm_f32q_epi(L->wq, X, ldx, Y, ldy, L->out, L->in, T, L->b, epi, dt, s))
        return;
    if (!vk_gemm_f32_epi_wide(L->w, X, ldx, Y, ldy, L->out, L->in, T, L->b, epi, dt, s))
        return;
    if (epi == VK_F32_EULER) {
        vk_gemm_f32(L->w, X, ldx, m->d_tmp, L->out, L->out, L->in, T, 0.f, s);
        vk_euler(Y, m->d_tmp, L->b, T, L->out, dt, s);
        return;
    }
    if (epi == VK_F32_BIAS_RELU) {
        fprintf(stderr, "vla-hip(gr00t): f32 GEMM %dx%d needs the rows kernel\n", L->out, L->in);
        exit(3);
    }
    vk_gemm_f32(L->w, X, ldx, Y, ldy, L->out, L->in, T, 0.f, s);
    if (epi == VK_F32_BIAS_SILU)
        vk_bias_silu(Y, L->b, T, L->out, ldy, s);
    else if (epi == VK_F32_BIAS)
        vk_bias(Y, L->b, T, L->out, ldy, s);
}

/*
 * out (bf16 [T][Hq * hd] per batch copy) = softmax(q k^T / sqrt(hd)) v, f32
 * inside; vk_attn_f32, or the generic kernels for shapes it does not take.
 */
static void attn(gr00t_model *m, const float *q, int q_ld, const float *k, int k_ld,
                 const float *v, int v_ld, uint16_t *out, int T, int S, int Hq, int Hkv, int hd,
                 int causal, int batch, int64_t zq, int64_t zk) {
    const int ow = Hq * hd;
    const float scale = 1.0f / sqrtf((float)hd);
    if (m->vit_flash && !causal && hd == 64 && T >= 128 &&
        !vk_flash_attn_wide(q, q_ld, k, k_ld, v, v_ld, out, ow, T, S, Hq, Hkv, hd, scale, batch, zq,
                            zk, (int64_t)T * ow, 1, NULL, 0, m->stream))
        return;
    if (!vk_attn_f32(q, q_ld, k, k_ld, v, v_ld, out, ow, T, S, Hq, Hkv, hd, scale, causal, batch,
                     zq, zk, (int64_t)T * ow, m->stream))
        return;
    if ((size_t)Hq * T * S > m->scores_floats || (size_t)T * ow > m->tmp_floats) {
        fprintf(stderr, "vla-hip(gr00t): attention scratch too small (%d x %d x %d)\n", Hq, T, S);
        exit(3);
    }
    for (int b = 0; b < batch; ++b) {
        const float *qb = q + b * zq, *kb = k + b * zk, *vb = v + b * zk;
        if (causal)
            vk_gqa_attn_f32_causal(qb, q_ld, kb, k_ld, vb, v_ld, m->d_tmp, ow, m->d_scores, T, Hq,
                                   Hkv, hd, scale, m->stream);
        else
            vk_gqa_attn_f32(qb, q_ld, kb, k_ld, vb, v_ld, m->d_tmp, ow, m->d_scores, T, S, Hq, Hkv,
                            hd, scale, m->stream);
        vk_f32_to_bf16(m->d_tmp, out + (size_t)b * T * ow, (int64_t)T * ow, m->stream);
    }
}

/* ---------------------------------------------------------------------------- */

/* Patch row / col after the spatial merge (vla.cpp merge_block_coords). */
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

/* 2D RoPE tables [S][hd] (vla.cpp vit_rope_tables). */
static void vit_rope_tables(const int *row, const int *col, int S, int hd, double theta,
                            float *cs, float *sn) {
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

/* Bilinear resample of the learned position table onto the patch grid (interp_pos_embed). */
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

/* cos first, then sin (vla.cpp timesteps_proj). */
static void timesteps_proj(int64_t bucket, float *out) {
    const int half = 128;
    const float lm = logf(10000.0f), t = (float)bucket;
    for (int i = 0; i < half; ++i) {
        const float e = t * expf(-lm * (float)i / (float)(half - 1));
        out[i] = cosf(e);
        out[half + i] = sinf(e);
    }
}

/* sin first, then cos, the same for every row (vla.cpp action_sinusoid). */
static void action_sinusoid(int64_t bucket, int dim, float *row) {
    const int half = dim / 2;
    const float step = logf(10000.0f) / (float)half, t = (float)bucket;
    for (int i = 0; i < half; ++i) {
        const float e = t * expf(-(float)i * step);
        row[i] = sinf(e);
        row[half + i] = cosf(e);
    }
}

static int64_t step_bucket(const gr00t_model *m, int s) {
    return (int64_t)((double)s / (double)m->steps * (double)m->buckets);
}

/* ---------------------------------------------------------------------------- */

static int find_embodiment(const gr00t_model *m, const char *tag) {
    const gguf_kv *kv = gguf_find_kv(&m->g, "gr00t_n1_7.embodiment_id_mapping");
    if (!kv || !kv->s)
        return -1;
    char key[96];
    snprintf(key, sizeof key, "\"%s\"", tag);
    const char *p = strstr(kv->s, key);
    if (!p || !(p = strchr(p + strlen(key), ':')))
        return -1;
    return (int)strtol(p + 1, NULL, 10);
}

static int64_t cfg_u(const gr00t_model *m, const char *key, int64_t def) {
    char k[96];
    snprintf(k, sizeof k, "%s.%s", m->jepa ? "vla_jepa" : "gr00t_n1_7", key);
    return gguf_u(&m->g, k, def);
}

static double cfg_f(const gr00t_model *m, const char *key, double def) {
    char k[96];
    snprintf(k, sizeof k, "%s.%s", m->jepa ? "vla_jepa" : "gr00t_n1_7", key);
    return gguf_f(&m->g, k, def);
}

static void load_config(gr00t_model *m) {
    const gguf_kv *arch = gguf_find_kv(&m->g, "general.architecture");
    m->jepa = arch && arch->s && !strcmp(arch->s, "vla_jepa");
    const int J = m->jepa;
#define U(field, key, def) m->field = (int)cfg_u(m, key, def)
#define F(field, key, def) m->field = (float)cfg_f(m, key, def)
    U(vit_h, "vit_hidden", 1024); U(vit_layers, "vit_layers", 24); U(vit_heads, "vit_heads", 16);
    U(vit_inter, "vit_inter", 4096); U(patch, "patch_size", 16);
    U(temporal, "temporal_patch_size", 2); U(merge, "spatial_merge_size", 2);
    U(num_pos, "vit_num_position_embeddings", 2304); U(patch_flat, "vit_patch_flat", 1536);
    U(merged, "vit_merged_dim", 4096); U(side, "image_target_size", 256);
    U(ds_idx[0], "deepstack_idx_0", 5); U(ds_idx[1], "deepstack_idx_1", 11);
    U(ds_idx[2], "deepstack_idx_2", 17);
    F(vit_eps, "vit_ln_eps", 1e-6); F(conn_eps, "connector_ln_eps", 1e-6);
    F(vit_theta, "vit_rope_theta", 10000.0);
    U(lm_h, "lm_hidden", 2048); U(lm_layers, J ? "lm_layers" : "lm_layers_used", 16);
    U(n_q, "lm_q_heads", 16);
    U(n_kv, "lm_kv_heads", 8); U(hd, "lm_head_dim", 128); U(lm_inter, "lm_inter", 6144);
    U(vocab, "vocab_size", 151936); U(image_token, "image_token_index", 151655);
    F(rms_eps, "lm_rms_eps", 1e-6); F(rope_base, "lm_rope_theta", 5000000.0);
    U(vlsa_layers, "vlsa_layers", 4); U(vlsa_heads, "vlsa_heads", 32);
    U(vlsa_hd, "vlsa_head_dim", 64); U(vlsa_ff, "vlsa_ff_inner", 8192);
    F(vlln_eps, "vlln_eps", 1e-5); F(vlsa_eps, "vlsa_ln_eps", 1e-5);
    U(dit_h, "dit_hidden", 1536); U(dit_layers, "dit_layers", 32); U(dit_heads, "dit_heads", 32);
    U(dit_hd, "dit_head_dim", 48); U(emb_dim, "input_embedding_dim", J ? m->dit_h : 1536);
    U(ah, "action_horizon", 40); U(ad, "action_dim", 132);
    U(max_state, J ? "state_dim" : "max_state_dim", 132);
    U(steps, "num_inference_timesteps", 4); U(buckets, "num_timestep_buckets", 1000);
    U(max_seq, "max_seq_len", 1024);
    F(ln_eps, J ? "dit_ln_eps" : "ln_eps", 1e-5);
    F(out_eps, J ? "dit_norm_out_eps" : "norm_out_eps", 1e-6);
    m->interleave = cfg_u(m, "dit_interleave", 1) != 0;
    m->every2 = 2 * (int)cfg_u(m, "attend_text_every_n_blocks", 2);
    U(nf, "num_future_tokens", 0); U(emb_token, "embodied_action_token_id", -1);
#undef U
#undef F
    /* VLA-JEPA: no VL layers; the DiT alternates cross (even) and self (odd) layers */
    if (J)
        m->vlsa_layers = m->vlsa_heads = m->vlsa_ff = 0;
    m->dit_blk = J ? "ah.dit" : "aex.dit";
    m->dit_out = J ? "ah" : "aex.dit";
    /* Qwen3-VL text RoPE sections (t, h, w); vla.cpp sets them for this arch */
    m->sections[0] = 24;
    m->sections[1] = 20;
    m->sections[2] = 20;
    m->vit_hd = m->vit_h / m->vit_heads;
    m->grid = m->side / m->patch;
    m->n_patch = m->grid * m->grid;
    m->ntok = m->n_patch / (m->merge * m->merge);
    const char *ms = getenv("VLA_HIP_GR00T_MAX_SEQ");
    const int cap = ms && *ms ? atoi(ms) : 512;
    if (cap > 0 && cap < m->max_seq)
        m->max_seq = cap;
    const char *q8 = getenv("VLA_HIP_EXPERT_I8");
    m->expert_i8 = q8 && *q8 && *q8 != '0';
    const char *vf = getenv("VLA_HIP_VIT_FLASH");
    m->vit_flash = vf && *vf ? *vf != '0' : m->jepa;
    const char *qf = getenv("VLA_HIP_GR00T_I8_FFN");
    m->i8_ffn = m->expert_i8 && qf && *qf && *qf != '0';
    /* Bench-only override, vla.cpp's runtime.num_steps (GGUF default: 4). */
    const char *es = getenv("VLA_HIP_STEPS");
    if (es && *es) {
        const int st = atoi(es);
        if (st < 1 || st > m->steps) {
            fprintf(stderr, "vla-hip(gr00t): VLA_HIP_STEPS=%d invalid (1..%d)\n", st, m->steps);
            exit(2);
        }
        m->steps = st;
    }

    m->emb_id = find_embodiment(m, "libero_sim");
    if (m->emb_id < 0)
        m->emb_id = 2;
    const char *e = J ? NULL : getenv("VLA_GR00T_EMBODIMENT");
    if (e && *e) {
        char *end = NULL;
        const long v = strtol(e, &end, 10);
        const int t = end && *end == '\0' ? (int)v : find_embodiment(m, e);
        if (t >= 0)
            m->emb_id = t;
        else
            fprintf(stderr, "vla-hip(gr00t): embodiment '%s' not in the GGUF mapping; using %d\n",
                    e, m->emb_id);
    }
    if (m->vit_hd * m->vit_heads != m->vit_h || m->grid * m->patch != m->side ||
        m->grid % m->merge || m->patch_flat != 3 * m->temporal * m->patch * m->patch ||
        m->merged != m->vit_h * m->merge * m->merge || m->n_q * m->hd != m->lm_h ||
        m->dit_heads * m->dit_hd != m->dit_h ||
        m->hd / 2 != m->sections[0] + m->sections[1] + m->sections[2] ||
        (J && (m->nf < 1 || m->emb_token < 0))) {
        fprintf(stderr, "vla-hip(gr00t): unsupported %s geometry\n", J ? "VLA-JEPA" : "GR00T N1.7");
        exit(2);
    }
}

static void load_vision(gr00t_model *m) {
    char a[160], b[64];
    const int H = m->vit_h, P = m->n_patch;
    m->patch_w = up_packed1(m, "vit.patch_embd.weight", m->patch_flat, 0, 0);
    m->patch_b = up_f32(m, "vit.patch_embd.bias", H);
    m->vit = calloc((size_t)m->vit_layers, sizeof(vit_layer));
    for (int i = 0; i < m->vit_layers; ++i) {
        vit_layer *L = &m->vit[i];
#define WP(dst, nm, in) snprintf(a, sizeof a, "vit.blk.%d." nm, i); L->dst = up_packed1(m, a, in, 0, 0)
#define V32(dst, nm, n) snprintf(a, sizeof a, "vit.blk.%d." nm, i); L->dst = up_f32(m, a, n)
        WP(wqkv, "attn_qkv.weight", H);   V32(bqkv, "attn_qkv.bias", 3 * H);
        WP(wo, "attn_o.weight", H);       V32(bo, "attn_o.bias", H);
        WP(wfc1, "fc1.weight", H);        V32(bfc1, "fc1.bias", m->vit_inter);
        WP(wfc2, "fc2.weight", m->vit_inter); V32(bfc2, "fc2.bias", H);
        V32(ln1w, "ln1.weight", H); V32(ln1b, "ln1.bias", H);
        V32(ln2w, "ln2.weight", H); V32(ln2b, "ln2.bias", H);
#undef WP
#undef V32
    }
    for (int j = 0; j < 4; ++j) {
        merger *M = &m->mg[j];
        if (j < 3)
            snprintf(b, sizeof b, "vit.deepstack.%d", j);
        else
            snprintf(b, sizeof b, "vit.merger");
        const int nn = j < 3 ? m->merged : H; /* deepstack norms after the merge, the merger before */
        snprintf(a, sizeof a, "%s.norm.weight", b); M->nw = up_f32(m, a, nn);
        snprintf(a, sizeof a, "%s.norm.bias", b);   M->nb = up_f32(m, a, nn);
        snprintf(a, sizeof a, "%s.fc1.weight", b);  M->w1 = up_packed1(m, a, m->merged, 0, 1);
        snprintf(a, sizeof a, "%s.fc1.bias", b);    M->b1 = up_f32(m, a, m->merged);
        snprintf(a, sizeof a, "%s.fc2.weight", b);  M->w2 = up_packed1(m, a, m->merged, 0, 1);
        snprintf(a, sizeof a, "%s.fc2.bias", b);    M->b2 = up_f32(m, a, m->lm_h);
    }

    /* per-view tables, tiled max_views times so one kernel covers all views */
    m->row = malloc((size_t)P * sizeof(int));
    m->col = malloc((size_t)P * sizeof(int));
    merge_block_coords(m->grid, m->grid, m->merge, m->row, m->col);
    const int hd = m->vit_hd, V = m->max_views;
    float *cs = malloc((size_t)V * P * hd * 4), *sn = malloc((size_t)V * P * hd * 4);
    vit_rope_tables(m->row, m->col, P, hd, (double)m->vit_theta, cs, sn);
    float *table = host_f32(m, "vit.pos_embd", (int64_t)m->num_pos * H);
    float *pos = malloc((size_t)V * P * H * 4);
    const int num_side = (int)lround(sqrt((double)m->num_pos));
    /* the patch grid comes from image_target_size; vla.cpp interpolates the same table */
    if (num_side * num_side != m->num_pos) {
        fprintf(stderr, "vla-hip(gr00t): %d position embeddings are not a square\n", m->num_pos);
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

static void load_lm(gr00t_model *m) {
    char q[160], k[160], v[160];
    const int D = m->lm_h;
    m->lm = calloc((size_t)m->lm_layers, sizeof(lm_layer));
    for (int i = 0; i < m->lm_layers; ++i) {
        lm_layer *L = &m->lm[i];
        snprintf(q, sizeof q, "vlm.blk.%d.attn_q.weight", i);
        snprintf(k, sizeof k, "vlm.blk.%d.attn_k.weight", i);
        snprintf(v, sizeof v, "vlm.blk.%d.attn_v.weight", i);
        const char *qkv[3] = { q, k, v };
        L->wqkv = up_packed(m, qkv, 3, D, 0, 1);
        snprintf(q, sizeof q, "vlm.blk.%d.attn_o.weight", i);
        L->wo = up_packed1(m, q, (int64_t)m->n_q * m->hd, 0, 1);
        snprintf(q, sizeof q, "vlm.blk.%d.ffn_gate.weight", i);
        snprintf(k, sizeof k, "vlm.blk.%d.ffn_up.weight", i);
        const char *gu[2] = { q, k };
        L->wgu = up_packed(m, gu, 2, D, 0, 1);
        snprintf(q, sizeof q, "vlm.blk.%d.ffn_down.weight", i);
        L->wdown = up_packed1(m, q, m->lm_inter, 0, 1);
        snprintf(q, sizeof q, "vlm.blk.%d.attn_norm.weight", i);   L->attn_norm = up_f32(m, q, D);
        snprintf(q, sizeof q, "vlm.blk.%d.attn_q_norm.weight", i); L->q_norm = up_f32(m, q, m->hd);
        snprintf(q, sizeof q, "vlm.blk.%d.attn_k_norm.weight", i); L->k_norm = up_f32(m, q, m->hd);
        snprintf(q, sizeof q, "vlm.blk.%d.ffn_norm.weight", i);    L->ffn_norm = up_f32(m, q, D);
    }
    const gguf_tensor *te = need_t(m, "token_embd.weight");
    if (te->type != GGUF_T_BF16 || te->ne[0] != D) {
        fprintf(stderr, "vla-hip(gr00t): token_embd.weight must be bf16 [hidden, vocab]\n");
        exit(2);
    }
    m->vocab = (int)te->ne[1];
    m->tok_emb = te->data;

    if (m->jepa)
        return;
    m->vlln_w = up_f32(m, "aex.vlln.weight", D);
    m->vlln_b = up_f32(m, "aex.vlln.bias", D);
    m->vlsa = calloc((size_t)m->vlsa_layers, sizeof(vlsa_layer));
    for (int i = 0; i < m->vlsa_layers; ++i) {
        vlsa_layer *L = &m->vlsa[i];
        snprintf(q, sizeof q, "aex.vlsa.%d.attn_q.weight", i);
        snprintf(k, sizeof k, "aex.vlsa.%d.attn_k.weight", i);
        snprintf(v, sizeof v, "aex.vlsa.%d.attn_v.weight", i);
        const char *qkv[3] = { q, k, v };
        L->wqkv = up_packed(m, qkv, 3, D, 0, 1);
        snprintf(q, sizeof q, "aex.vlsa.%d.attn_q.bias", i);
        snprintf(k, sizeof k, "aex.vlsa.%d.attn_k.bias", i);
        snprintf(v, sizeof v, "aex.vlsa.%d.attn_v.bias", i);
        L->bqkv = up_f32_cat(m, qkv, 3);
        snprintf(q, sizeof q, "aex.vlsa.%d.attn_o.weight", i); L->wo = up_packed1(m, q, D, 0, 1);
        snprintf(q, sizeof q, "aex.vlsa.%d.attn_o.bias", i);   L->bo = up_f32(m, q, D);
        snprintf(q, sizeof q, "aex.vlsa.%d.ff0.weight", i);    L->wff0 = up_packed1(m, q, D, 0, 1);
        snprintf(q, sizeof q, "aex.vlsa.%d.ff0.bias", i);      L->bff0 = up_f32(m, q, m->vlsa_ff);
        snprintf(q, sizeof q, "aex.vlsa.%d.ff2.weight", i);
        L->wff2 = up_packed1(m, q, m->vlsa_ff, 0, 1);
        snprintf(q, sizeof q, "aex.vlsa.%d.ff2.bias", i);      L->bff2 = up_f32(m, q, D);
        snprintf(q, sizeof q, "aex.vlsa.%d.norm1.weight", i);  L->ln1w = up_f32(m, q, D);
        snprintf(q, sizeof q, "aex.vlsa.%d.norm1.bias", i);    L->ln1b = up_f32(m, q, D);
        snprintf(q, sizeof q, "aex.vlsa.%d.norm3.weight", i);  L->ln2w = up_f32(m, q, D);
        snprintf(q, sizeof q, "aex.vlsa.%d.norm3.bias", i);    L->ln2b = up_f32(m, q, D);
    }
}

/*
 * adaLN modulation of every (step, layer) and proj_out1's, as vla.cpp's
 * FlowTimes::build computes them once: temb = l2(silu(l1(tproj))), then
 * mod = W silu(temb) + b. All four steps go through each GEMM as rows.
 */
static void bake_mods(gr00t_model *m, uint16_t **adaln_w, float **adaln_b, uint16_t *po1w,
                      float *po1b) {
    hipStream_t s = m->stream;
    const int S = m->steps, Dh = m->dit_h, nl = m->dit_layers, mw = 2 * Dh;
    float *tp = malloc((size_t)S * 256 * 4);
    uint16_t *tpb = malloc((size_t)S * 256 * 2);
    for (int st = 0; st < S; ++st)
        timesteps_proj(step_bucket(m, st), tp + (size_t)st * 256);
    for (int i = 0; i < S * 256; ++i)
        tpb[i] = f32_to_bf16(tp[i]);
    uint16_t *d_tp = upload(tpb, (size_t)S * 256 * 2);
    char nm[4][96];
    for (int i = 0; i < 4; ++i)
        snprintf(nm[i], sizeof nm[i], "%s.time_emb.l%d.%s", m->dit_out, 1 + i / 2,
                 i % 2 ? "bias" : "weight");
    uint16_t *l1w = up_bf16(m, nm[0], 256);
    float *l1b = up_f32(m, nm[1], Dh);
    uint16_t *l2w = up_bf16(m, nm[2], Dh);
    float *l2b = up_f32(m, nm[3], Dh);
    float *d_t = dmalloc((size_t)S * Dh * 4);
    uint16_t *d_tb = dmalloc((size_t)S * Dh * 2);
    lin(m, l1w, d_tp, 256, d_t, Dh, Dh, 256, S, NULL, 0);
    vk_bias_silu(d_t, l1b, S, Dh, Dh, s);
    vk_f32_to_bf16(d_t, d_tb, (int64_t)S * Dh, s);
    lin(m, l2w, d_tb, Dh, d_t, Dh, Dh, Dh, S, NULL, 0);
    vk_bias_silu(d_t, l2b, S, Dh, Dh, s); /* silu(temb) feeds every modulation */
    vk_f32_to_bf16(d_t, d_tb, (int64_t)S * Dh, s);
    m->d_mods = dmalloc((size_t)S * (nl + 1) * mw * 4);
    const int ld = (nl + 1) * mw;
    for (int i = 0; i <= nl; ++i) {
        float *y = m->d_mods + (size_t)i * mw;
        lin(m, i < nl ? adaln_w[i] : po1w, d_tb, Dh, y, ld, mw, Dh, S, NULL, 0);
        vk_bias(y, i < nl ? adaln_b[i] : po1b, S, mw, ld, s);
    }
    CHECK_HIP(hipStreamSynchronize(s));
    CHECK_HIP(hipFree(d_tp)); CHECK_HIP(hipFree(l1w)); CHECK_HIP(hipFree(l1b));
    CHECK_HIP(hipFree(l2w)); CHECK_HIP(hipFree(l2b)); CHECK_HIP(hipFree(d_t));
    CHECK_HIP(hipFree(d_tb));
    free(tp);
    free(tpb);
}

static void load_dit(gr00t_model *m) {
    char q[160], k[160], v[160];
    const int Dh = m->dit_h, Dv = m->lm_h, nl = m->dit_layers;
    const char *bp = m->dit_blk, *op = m->dit_out;
    m->dit = calloc((size_t)nl, sizeof(dit_layer));
    uint16_t **adaln_w = calloc((size_t)nl, sizeof(uint16_t *));
    float **adaln_b = calloc((size_t)nl, sizeof(float *));
    const int i8 = m->expert_i8, i8a = i8 && !m->i8_ffn; /* i8a: attention and proj_out2 */
    for (int i = 0; i < nl; ++i) {
        dit_layer *L = &m->dit[i];
        L->self = m->interleave && i % 2 == 1;
        L->enc_txt = !m->jepa && !L->self && i % m->every2 == 0;
        snprintf(q, sizeof q, "%s.%d.attn_q.weight", bp, i);
        snprintf(k, sizeof k, "%s.%d.attn_k.weight", bp, i);
        snprintf(v, sizeof v, "%s.%d.attn_v.weight", bp, i);
        if (L->self) {
            const char *qkv[3] = { q, k, v };
            L->wq = up_packed(m, qkv, 3, Dh, i8a, 0);
        } else {
            const char *kv[2] = { k, v };
            L->wq = up_packed1(m, q, Dh, i8a, 0);
            L->wkv = up_packed(m, kv, 2, Dv, i8a, 1);
        }
        snprintf(q, sizeof q, "%s.%d.attn_q.bias", bp, i);
        snprintf(k, sizeof k, "%s.%d.attn_k.bias", bp, i);
        snprintf(v, sizeof v, "%s.%d.attn_v.bias", bp, i);
        if (L->self) {
            const char *qkv[3] = { q, k, v };
            L->bq = up_f32_cat(m, qkv, 3);
        } else {
            const char *kv[2] = { k, v };
            L->bq = up_f32(m, q, Dh);
            L->bkv = up_f32_cat(m, kv, 2);
        }
        snprintf(q, sizeof q, "%s.%d.attn_o.weight", bp, i); L->wo = up_packed1(m, q, Dh, i8a, 0);
        snprintf(q, sizeof q, "%s.%d.attn_o.bias", bp, i);   L->bo = up_f32(m, q, Dh);
        snprintf(q, sizeof q, "%s.%d.ff0.weight", bp, i);    L->wff0 = up_packed1(m, q, Dh, i8, 0);
        snprintf(q, sizeof q, "%s.%d.ff0.bias", bp, i);
        m->dit_ff = (int)need_t(m, q)->ne[0];
        L->bff0 = up_f32(m, q, m->dit_ff);
        snprintf(q, sizeof q, "%s.%d.ff2.weight", bp, i);
        L->wff2 = up_packed1(m, q, m->dit_ff, i8, 0);
        snprintf(q, sizeof q, "%s.%d.ff2.bias", bp, i);      L->bff2 = up_f32(m, q, Dh);
        snprintf(q, sizeof q, "%s.%d.adaln.weight", bp, i);  adaln_w[i] = up_bf16(m, q, Dh);
        snprintf(q, sizeof q, "%s.%d.adaln.bias", bp, i);    adaln_b[i] = up_f32(m, q, 2 * Dh);
    }
    snprintf(q, sizeof q, "%s.proj_out1.weight", op); uint16_t *po1w = up_bf16(m, q, Dh);
    snprintf(q, sizeof q, "%s.proj_out1.bias", op);   float *po1b = up_f32(m, q, 2 * Dh);
    snprintf(q, sizeof q, "%s.proj_out2.weight", op); m->po2w = up_packed1(m, q, Dh, i8a, 0);
    snprintf(q, sizeof q, "%s.proj_out2.bias", op);   m->po2b = up_f32(m, q, 0);
    bake_mods(m, adaln_w, adaln_b, po1w, po1b);
    for (int i = 0; i < nl; ++i) {
        CHECK_HIP(hipFree(adaln_w[i]));
        CHECK_HIP(hipFree(adaln_b[i]));
    }
    CHECK_HIP(hipFree(po1w));
    CHECK_HIP(hipFree(po1b));
    free(adaln_w);
    free(adaln_b);

    if (m->jepa) {
        up_lin(m, "ah.state_enc.l1", &m->se1);
        up_lin(m, "ah.state_enc.l2", &m->se2);
        up_lin(m, "ah.act_enc.l1", &m->ae1);
        up_lin(m, "ah.act_enc.l2", &m->ae2);
        up_lin(m, "ah.act_enc.l3", &m->ae3);
        up_lin(m, "ah.act_dec.l1", &m->ad1);
        up_lin(m, "ah.act_dec.l2", &m->ad2);
        const gguf_tensor *ft = need_t(m, "ah.future_tokens");
        if (ft->ne[0] != Dh || ft->ne[1] != m->nf) {
            fprintf(stderr, "vla-hip(gr00t): ah.future_tokens is not [%d][%d]\n", m->nf, Dh);
            exit(2);
        }
        m->d_fut = up_f32(m, "ah.future_tokens", (int64_t)m->nf * Dh);
    } else {
        up_emb_lin(m, "state_enc.l1", &m->se1);
        up_emb_lin(m, "state_enc.l2", &m->se2);
        up_emb_lin(m, "act_enc.W1", &m->ae1);
        up_emb_lin(m, "act_enc.W2", &m->ae2);
        up_emb_lin(m, "act_enc.W3", &m->ae3);
        up_emb_lin(m, "act_dec.l1", &m->ad1);
        up_emb_lin(m, "act_dec.l2", &m->ad2);
    }
    const char *pn = m->jepa ? "ah.pos_embd" : "aex.pos_embd";
    const gguf_tensor *pe = need_t(m, pn);
    if (pe->ne[0] != m->emb_dim || pe->ne[1] < m->ah || m->ae1.in != m->ad ||
        m->ae2.in != 2 * m->emb_dim || m->se1.in != m->max_state || m->ad2.out != m->ad) {
        fprintf(stderr, "vla-hip(gr00t): action expert shapes do not match the config\n");
        exit(2);
    }
    m->pos_embd = up_f32(m, pn, 0);

    /* tau of each step in the second half of the action encoder's input rows */
    const size_t per = (size_t)m->ah * 2 * m->emb_dim;
    float *cat = calloc(per * m->steps, sizeof(float));
    for (int st = 0; st < m->steps; ++st) {
        float *r0 = cat + (size_t)st * per + m->emb_dim;
        action_sinusoid(step_bucket(m, st), m->emb_dim, r0);
        for (int t = 1; t < m->ah; ++t)
            memcpy(r0 + (size_t)t * 2 * m->emb_dim, r0, (size_t)m->emb_dim * 4);
    }
    m->d_cat = upload(cat, per * m->steps * 4);
    free(cat);
}

static void alloc_activations(gr00t_model *m) {
    const int V = m->max_views, R = V * m->n_patch, H = m->vit_h, D = m->lm_h, S = m->max_seq;
    const int nimg = V * m->ntok, Dh = m->dit_h, T = m->ah + 1 + m->nf, ff = m->dit_ff;
    m->d_patch = dmalloc((size_t)R * m->patch_flat * 2);
    m->d_hv    = dmalloc((size_t)R * H * 4);
    m->d_vb    = dmalloc((size_t)R * H * 2);
    m->d_vqkv  = dmalloc((size_t)R * 3 * H * 4);
    m->d_vgelu = dmalloc((size_t)R * m->vit_inter * 2);
    for (int j = 0; j < 3; ++j) {
        m->d_stash[j] = dmalloc((size_t)R * H * 4);
        m->d_ds[j] = dmalloc((size_t)nimg * D * 4);
    }
    m->d_mx      = dmalloc((size_t)R * H * 2);
    m->d_mf      = dmalloc((size_t)nimg * m->merged * 4);
    m->d_mmid    = dmalloc((size_t)nimg * m->merged * 2);
    m->d_img_emb = dmalloc((size_t)nimg * D * 4);

    const int qkv_w = (m->n_q + 2 * m->n_kv) * m->hd > 3 * D ? (m->n_q + 2 * m->n_kv) * m->hd : 3 * D;
    const int wide = 2 * m->lm_inter > m->vlsa_ff ? 2 * m->lm_inter : m->vlsa_ff;
    m->d_h   = dmalloc((size_t)S * D * 4);
    m->d_xb  = dmalloc((size_t)S * D * 2);
    m->d_qkv = dmalloc((size_t)S * qkv_w * 4);
    m->d_q   = dmalloc((size_t)S * m->n_q * m->hd * 4);
    m->d_k   = dmalloc((size_t)S * m->n_kv * m->hd * 4);
    m->d_gu  = dmalloc((size_t)S * wide * 4);
    m->d_act = dmalloc((size_t)S * wide * 2);
    m->d_vl  = dmalloc((size_t)S * D * 4);
    m->d_vlimg = dmalloc((size_t)nimg * D * 2);
    m->d_vltxt = dmalloc((size_t)S * D * 2);
    m->d_pos     = dmalloc((size_t)4 * S * 4);
    m->d_img_idx = dmalloc((size_t)nimg * 4);
    m->d_txt_idx = dmalloc((size_t)S * 4);
    for (int i = 0; i < m->dit_layers; ++i)
        if (!m->dit[i].self)
            m->dit[i].kv = dmalloc((size_t)(m->jepa ? m->nf : m->dit[i].enc_txt ? S : nimg) * 2 *
                                   Dh * 4);
    if (m->jepa) {
        m->d_cond = dmalloc((size_t)m->nf * D * 2);
        m->d_emb_idx = dmalloc((size_t)m->nf * 4);
        m->h_emb_idx = malloc((size_t)m->nf * 4);
    }

    /* attention scores: vision, LM, VL self-attention and the DiT */
    size_t sc = (size_t)m->vit_heads * m->n_patch * m->n_patch;
    const size_t lm = (size_t)m->n_q * S * S, vs = (size_t)m->vlsa_heads * S * S;
    const size_t dt = (size_t)m->dit_heads * T * (S > T ? S : T);
    sc = sc > lm ? sc : lm;
    sc = sc > vs ? sc : vs;
    m->scores_floats = sc > dt ? sc : dt;
    m->d_scores = dmalloc(m->scores_floats * 4);
    /* GEMM scratch for the unfused bias / GELU paths */
    size_t tmp = (size_t)R * m->vit_inter;
    if ((size_t)S * wide > tmp)
        tmp = (size_t)S * wide;
    m->tmp_floats = tmp;
    m->d_tmp = dmalloc(tmp * 4);

    m->d_hh    = dmalloc((size_t)T * Dh * 4);
    m->d_nb    = dmalloc((size_t)T * Dh * 2);
    m->d_dqkv  = dmalloc((size_t)T * 3 * Dh * 4);
    m->d_dattb = dmalloc((size_t)T * Dh * 2);
    m->d_dffb  = dmalloc((size_t)T * ff * 2);
    m->d_xw2   = dmalloc((size_t)m->ah * m->emb_dim * 4);
    m->d_po    = dmalloc((size_t)T * m->ad1.in * 4);
    m->d_dec1  = dmalloc((size_t)T * m->ad1.out * 4);
    m->d_x     = dmalloc((size_t)m->ah * m->ad * 4);
    m->d_state = dmalloc((size_t)m->max_state * 4);
    m->d_sh1   = dmalloc((size_t)m->se1.out * 4);
    m->d_sfeat = dmalloc((size_t)m->dit_h * 4);
    m->h_emb   = malloc((size_t)S * D * 4);
}

gr00t_model *gr00t_model_load(const char *path, int max_views, const vla_hip_opts *opts) {
    gr00t_model *m = calloc(1, sizeof(*m));
    if (opts)
        m->opts = *opts;
    m->max_views = max_views < 1 ? 1 : (max_views > VLA_MAX_VIEWS ? VLA_MAX_VIEWS : max_views);
    if (gguf_open(&m->g, path)) {
        free(m);
        return NULL;
    }
    CHECK_HIP(hipStreamCreateWithFlags(&m->stream, hipStreamNonBlocking));
    for (int i = 0; i < 4; ++i)
        CHECK_HIP(hipEventCreate(&m->ev[i]));
    load_config(m);
    /* the adaLN bake runs GEMMs, which need the scratch sized before the activations exist */
    m->tmp_floats = (size_t)m->steps * 2 * m->dit_h;
    m->d_tmp = dmalloc(m->tmp_floats * 4);
    load_vision(m);
    load_lm(m);
    load_dit(m);
    CHECK_HIP(hipFree(m->d_tmp));
    alloc_activations(m);
    CHECK_HIP(hipDeviceSynchronize());
    return m;
}

void gr00t_model_get_dims(const gr00t_model *m, vla_hip_dims *d) {
    d->chunk           = m->ah;
    d->max_action_dim  = m->ad;
    d->real_action_dim = m->ad; /* raw normalized chunk, as vla.cpp returns it */
    d->max_state_dim   = m->max_state;
    d->image_side      = m->side;
    d->num_steps       = m->steps;
}

/* ---------------------------------------------------------------------------- */

/* Patch merger on rows [n][merged] (vla.cpp build_merger); pre: x [4n][vit_h] normed per patch. */
static void run_merger(gr00t_model *m, const merger *M, const float *x, int pre, int n, float *out) {
    hipStream_t s = m->stream;
    if (pre)
        vk_layernorm(x, M->nw, M->nb, NULL, m->d_mx, 4 * n, m->vit_h, m->conn_eps, s);
    else
        vk_layernorm(x, M->nw, M->nb, NULL, m->d_mx, n, m->merged, m->conn_eps, s);
    lin_p(m, &M->w1, m->d_mx, m->merged, m->d_mf, m->merged, m->merged, m->merged, n, NULL, 0,
          VK_EPI_F32);
    vk_bias_gelu_erf_bf16(m->d_mf, M->b1, m->d_mmid, n, m->merged, s);
    lin_p(m, &M->w2, m->d_mmid, m->merged, out, m->lm_h, m->lm_h, m->merged, n, M->b2, 0,
          VK_EPI_F32);
}

static void run_vision(gr00t_model *m) {
    hipStream_t s = m->stream;
    const int V = m->n_views, P = m->n_patch, R = V * P, H = m->vit_h, hd = m->vit_hd;
    lin_v(m, &m->patch_w, m->d_patch, m->patch_flat, m->d_hv, H, H, m->patch_flat, R, NULL, 0,
          VK_EPI_F32);
    vk_bias_pos(m->d_hv, m->patch_b, m->pos_rep, R, H, s);
    for (int l = 0; l < m->vit_layers; ++l) {
        const vit_layer *L = &m->vit[l];
        vk_layernorm(m->d_hv, L->ln1w, L->ln1b, NULL, m->d_vb, R, H, m->vit_eps, s);
        /* the 2D RoPE in the qkv GEMM's epilogue where its waves hold whole heads (same bits) */
        if (L->wqkv.grp || hd != 64 ||
            vk_gemm_packed_wide_rope2d(L->wqkv.p, m->d_vb, H, m->d_vqkv, 3 * H, 3 * H, H, R,
                                       L->bqkv, m->cos_rep, m->sin_rep, 2 * H, s)) {
            lin_v(m, &L->wqkv, m->d_vb, H, m->d_vqkv, 3 * H, 3 * H, H, R, L->bqkv, 0, VK_EPI_F32);
            vk_rope2d_qk(m->d_vqkv, 3 * H, m->cos_rep, m->sin_rep, R, H, hd, s);
        }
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

/* GR00T's VL layer norm and self-attention layers over the LM state, then its image / text rows. */
static void run_vl(gr00t_model *m) {
    hipStream_t s = m->stream;
    const int T = m->seq, D = m->lm_h;
    /* d_h is the pre-norm "eagle" state the action head reads */
    vk_layernorm(m->d_h, m->vlln_w, m->vlln_b, m->d_vl, NULL, T, D, m->vlln_eps, s);
    const int hv = m->vlsa_heads * m->vlsa_hd;
    for (int l = 0; l < m->vlsa_layers; ++l) {
        const vlsa_layer *L = &m->vlsa[l];
        vk_layernorm(m->d_vl, L->ln1w, L->ln1b, NULL, m->d_xb, T, D, m->vlsa_eps, s);
        lin_p(m, &L->wqkv, m->d_xb, D, m->d_qkv, 3 * hv, 3 * hv, D, T, L->bqkv, 0, VK_EPI_F32);
        attn(m, m->d_qkv, 3 * hv, m->d_qkv + hv, 3 * hv, m->d_qkv + 2 * hv, 3 * hv, m->d_xb, T,
             T, m->vlsa_heads, m->vlsa_heads, m->vlsa_hd, 0, 1, 0, 0);
        lin_p(m, &L->wo, m->d_xb, hv, m->d_vl, D, D, hv, T, L->bo, 1, VK_EPI_F32);
        vk_layernorm(m->d_vl, L->ln2w, L->ln2b, NULL, m->d_xb, T, D, m->vlsa_eps, s);
        lin_p(m, &L->wff0, m->d_xb, D, m->d_act, m->vlsa_ff, m->vlsa_ff, D, T, L->bff0, 0,
              gelu_epi(m));
        lin_p(m, &L->wff2, m->d_act, m->vlsa_ff, m->d_vl, D, D, m->vlsa_ff, T, L->bff2, 1,
              VK_EPI_F32);
    }
    vk_gather_rows_bf16(m->d_vl, D, m->d_img_idx, m->d_vlimg, D, m->n_img, D, s);
    if (m->n_txt)
        vk_gather_rows_bf16(m->d_vl, D, m->d_txt_idx, m->d_vltxt, D, m->n_txt, D, s);
}

static void run_prefix(gr00t_model *m) {
    hipStream_t s = m->stream;
    const int T = m->seq, D = m->lm_h, qf = m->n_q * m->hd, kv = m->n_kv * m->hd;
    const int qkv_w = qf + 2 * kv;
    vk_scatter_rows(m->d_img_emb, D, m->d_img_idx, m->d_h, D, m->n_img, D, 0, s);
    for (int l = 0; l < m->lm_layers; ++l) {
        const lm_layer *L = &m->lm[l];
        vk_rmsnorm(m->d_h, L->attn_norm, NULL, m->d_xb, T, D, m->rms_eps, s);
        lin_p(m, &L->wqkv, m->d_xb, D, m->d_qkv, qkv_w, qkv_w, D, T, NULL, 0, VK_EPI_F32);
        vk_qk_norm_imrope(m->d_qkv, qkv_w, T, m->n_q, m->n_kv, m->hd, L->q_norm, L->k_norm,
                          m->rms_eps, m->d_pos, m->sections, m->rope_base, m->d_q, m->d_k, s);
        attn(m, m->d_q, qf, m->d_k, kv, m->d_qkv + qf + kv, qkv_w, m->d_xb, T, T, m->n_q,
             m->n_kv, m->hd, 1, 1, 0, 0);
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
    if (m->jepa) /* the last hidden state at the embodied-action tokens, without a final norm */
        vk_gather_rows_bf16(m->d_h, D, m->d_emb_idx, m->d_cond, D, m->nf, D, s);
    else
        run_vl(m);
    /* cross-attention K / V of the DiT, once per inference */
    for (int i = 0; i < m->dit_layers; ++i) {
        const dit_layer *L = &m->dit[i];
        if (L->self)
            continue;
        const int txt = L->enc_txt && m->n_txt;
        const uint16_t *src = m->jepa ? m->d_cond : txt ? m->d_vltxt : m->d_vlimg;
        const int rows = m->jepa ? m->nf : txt ? m->n_txt : m->n_img;
        lin_p(m, &L->wkv, src, D, L->kv, 2 * m->dit_h, 2 * m->dit_h, D, rows, L->bkv, 0,
              VK_EPI_F32);
    }
}

static void run_denoise(gr00t_model *m) {
    hipStream_t s = m->stream;
    const int Dh = m->dit_h, T = m->ah + 1 + m->nf, E = m->emb_dim, mw = 2 * Dh, nl = m->dit_layers;
    const int a0 = 1 + m->nf; /* first action row, after the state and future tokens */
    const float dt = 1.0f / (float)m->steps;
    lin_f32(m, &m->se1, m->d_state, m->max_state, m->d_sh1, m->se1.out, 1, VK_F32_BIAS_RELU, 0.f);
    lin_f32(m, &m->se2, m->d_sh1, m->se1.out, m->d_sfeat, Dh, 1, VK_F32_BIAS, 0.f);
    for (int st = 0; st < m->steps; ++st) {
        float *cat = m->d_cat + (size_t)st * m->ah * 2 * E;
        lin_f32(m, &m->ae1, m->d_x, m->ad, cat, 2 * E, m->ah, VK_F32_BIAS, 0.f);
        lin_f32(m, &m->ae2, cat, 2 * E, m->d_xw2, E, m->ah, VK_F32_BIAS_SILU, 0.f);
        lin_f32(m, &m->ae3, m->d_xw2, E, m->d_hh + (size_t)a0 * Dh, Dh, m->ah, VK_F32_STORE, 0.f);
        vk_bias_pos(m->d_hh + (size_t)a0 * Dh, m->ae3.b, m->pos_embd, m->ah, Dh, s);
        vk_copy2d(m->d_sfeat, Dh, m->d_hh, Dh, 1, Dh, s);
        if (m->nf)
            vk_copy2d(m->d_fut, Dh, m->d_hh + Dh, Dh, m->nf, Dh, s);
        for (int i = 0; i < nl; ++i) {
            const dit_layer *L = &m->dit[i];
            const float *mod = m->d_mods + ((size_t)st * (nl + 1) + i) * mw;
            vk_ln_mod_bf16(m->d_hh, mod, mod + Dh, m->d_nb, T, Dh, m->ln_eps, s);
            if (L->self) {
                lin_p(m, &L->wq, m->d_nb, Dh, m->d_dqkv, 3 * Dh, 3 * Dh, Dh, T, L->bq, 0,
                      VK_EPI_F32);
                attn(m, m->d_dqkv, 3 * Dh, m->d_dqkv + Dh, 3 * Dh, m->d_dqkv + 2 * Dh, 3 * Dh,
                     m->d_dattb, T, T, m->dit_heads, m->dit_heads, m->dit_hd, 0, 1, 0, 0);
            } else {
                const int S = m->jepa ? m->nf : L->enc_txt && m->n_txt ? m->n_txt : m->n_img;
                lin_p(m, &L->wq, m->d_nb, Dh, m->d_dqkv, Dh, Dh, Dh, T, L->bq, 0, VK_EPI_F32);
                attn(m, m->d_dqkv, Dh, L->kv, mw, L->kv + Dh, mw, m->d_dattb, T, S, m->dit_heads,
                     m->dit_heads, m->dit_hd, 0, 1, 0, 0);
            }
            lin_p(m, &L->wo, m->d_dattb, Dh, m->d_hh, Dh, Dh, Dh, T, L->bo, 1, VK_EPI_F32);
            vk_ln_mod_bf16(m->d_hh, NULL, NULL, m->d_nb, T, Dh, m->ln_eps, s);
            lin_p(m, &L->wff0, m->d_nb, Dh, m->d_dffb, m->dit_ff, m->dit_ff, Dh, T, L->bff0, 0,
                  gelu_epi(m));
            lin_p(m, &L->wff2, m->d_dffb, m->dit_ff, m->d_hh, Dh, Dh, m->dit_ff, T, L->bff2, 1,
                  VK_EPI_F32);
        }
        /* proj_out's modulation is shift | scale */
        const float *mod = m->d_mods + ((size_t)st * (nl + 1) + nl) * mw;
        vk_ln_mod_bf16(m->d_hh, mod + Dh, mod, m->d_nb, T, Dh, m->out_eps, s);
        lin_p(m, &m->po2w, m->d_nb, Dh, m->d_po, m->ad1.in, m->ad1.in, Dh, T, m->po2b, 0,
              VK_EPI_F32);
        /* decode the action rows (the state and future rows' predictions are dropped) */
        lin_f32(m, &m->ad1, m->d_po + (size_t)a0 * m->ad1.in, m->ad1.in, m->d_dec1, m->ad1.out,
                m->ah, VK_F32_BIAS_RELU, 0.f);
        lin_f32(m, &m->ad2, m->d_dec1, m->ad1.out, m->d_x, m->ad, m->ah, VK_F32_EULER, dt);
    }
}

static void run_forward(gr00t_model *m, int timing) {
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

static hipGraphExec_t capture_graph(gr00t_model *m) {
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

/* M-RoPE positions [4][seq] (vla.cpp mrope_positions), grid = merged patch side. */
static int mrope_positions(const int32_t *ids, int seq, int32_t image_token, int grid,
                           int32_t *pp) {
    const int g2 = grid * grid;
    int st = 0, st_idx = 0;
    while (st < seq) {
        int img = st;
        while (img < seq && ids[img] != image_token)
            ++img;
        for (int i = st; i < img; ++i)
            pp[i] = pp[seq + i] = pp[2 * seq + i] = st_idx + i - st;
        if (img == seq)
            break;
        int end = img;
        while (end < seq && ids[end] == image_token)
            ++end;
        if ((end - img) % g2) {
            fprintf(stderr, "vla-hip(gr00t): image run of %d tokens is not a multiple of %d\n",
                    end - img, g2);
            return -1;
        }
        const int off = st_idx + img - st;
        for (int k = 0; k < end - img; ++k) {
            pp[img + k] = off + k / g2;
            pp[seq + img + k] = off + k % g2 / grid;
            pp[2 * seq + img + k] = off + k % grid;
        }
        st_idx = off + ((end - img) / g2 > grid ? (end - img) / g2 : grid);
        st = end;
    }
    memcpy(pp + 3 * seq, pp, (size_t)seq * sizeof(int32_t));
    return 0;
}

/* HWC view (u8, or float in [0, 1] when rgbf) -> bf16 patches [P][3 * temporal * patch^2]
 * in merge-block order. */
static void image_patches(const gr00t_model *m, const uint8_t *rgb, const float *rgbf,
                          uint16_t *out) {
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

static int upload_inputs(gr00t_model *m, const vla_inputs_host *in) {
    hipStream_t s = m->stream;
    const int V = in->n_views, D = m->lm_h, nimg = V * m->ntok;
    int slots = 0;
    for (int i = 0; i < in->n_tokens; ++i)
        slots += in->tokens[i] == m->image_token;
    if (slots != 0 && slots != nimg) {
        fprintf(stderr, "vla-hip(gr00t): %d image-token slots for %d views; expected 0 or %d\n",
                slots, V, nimg);
        return -1;
    }
    const int seq = in->n_tokens + (slots ? 0 : nimg);
    if (seq > m->max_seq) {
        fprintf(stderr, "vla-hip(gr00t): prompt of %d tokens exceeds %d (VLA_HIP_GR00T_MAX_SEQ)\n",
                seq, m->max_seq);
        return -1;
    }
    int32_t *ids = malloc((size_t)seq * 4), *pp = malloc((size_t)4 * seq * 4);
    int32_t *img_idx = malloc((size_t)nimg * 4), *txt_idx = malloc((size_t)seq * 4);
    int k = 0;
    if (!slots)
        for (; k < nimg; ++k)
            ids[k] = m->image_token;
    for (int i = 0; i < in->n_tokens; ++i)
        ids[k++] = in->tokens[i];
    int ni = 0, nt = 0, ne = 0;
    for (int p = 0; p < seq; ++p) {
        if (ids[p] == m->image_token)
            img_idx[ni++] = p;
        else
            txt_idx[nt++] = p;
        if (m->jepa && ids[p] == m->emb_token) {
            if (ne < m->nf)
                m->h_emb_idx[ne] = p;
            ++ne;
        }
    }
    if (m->jepa && ne != m->nf) {
        fprintf(stderr, "vla-hip(gr00t): %d <|embodied_action|> tokens in the prompt, expected %d\n",
                ne, m->nf);
        free(ids); free(pp); free(img_idx); free(txt_idx);
        return -1;
    }
    if (mrope_positions(ids, seq, m->image_token, m->grid / m->merge, pp)) {
        free(ids); free(pp); free(img_idx); free(txt_idx);
        return -1;
    }
    memset(m->h_emb, 0, (size_t)seq * D * 4);
    for (int i = 0; i < nt; ++i) {
        const int id = ids[txt_idx[i]];
        if (id < 0 || id >= m->vocab) {
            fprintf(stderr, "vla-hip(gr00t): token %d out of range\n", id);
            free(ids); free(pp); free(img_idx); free(txt_idx);
            return -1;
        }
        const uint16_t *src = m->tok_emb + (size_t)id * D;
        float *dst = m->h_emb + (size_t)txt_idx[i] * D;
        for (int c = 0; c < D; ++c)
            dst[c] = bf16_to_f32(src[c]);
    }
    m->n_views = V;
    m->seq = seq;
    m->n_img = ni;
    m->n_txt = nt;
    CHECK_HIP(hipMemcpyAsync(m->d_h, m->h_emb, (size_t)seq * D * 4, hipMemcpyHostToDevice, s));
    CHECK_HIP(hipMemcpyAsync(m->d_pos, pp, (size_t)4 * seq * 4, hipMemcpyHostToDevice, s));
    CHECK_HIP(hipMemcpyAsync(m->d_img_idx, img_idx, (size_t)ni * 4, hipMemcpyHostToDevice, s));
    CHECK_HIP(hipMemcpyAsync(m->d_txt_idx, txt_idx, (size_t)nt * 4, hipMemcpyHostToDevice, s));
    if (m->jepa)
        CHECK_HIP(hipMemcpyAsync(m->d_emb_idx, m->h_emb_idx, (size_t)m->nf * 4,
                                 hipMemcpyHostToDevice, s));

    const size_t per = (size_t)m->n_patch * m->patch_flat;
    uint16_t *patches = malloc((size_t)V * per * 2);
    for (int v = 0; v < V; ++v)
        image_patches(m, in->images[v], in->images_f32[v], patches + (size_t)v * per);
    CHECK_HIP(hipMemcpyAsync(m->d_patch, patches, (size_t)V * per * 2, hipMemcpyHostToDevice, s));
    float *state = calloc((size_t)m->max_state, sizeof(float));
    for (int i = 0; i < in->n_state && i < m->max_state; ++i)
        state[i] = in->state[i];
    CHECK_HIP(hipMemcpyAsync(m->d_state, state, (size_t)m->max_state * 4, hipMemcpyHostToDevice, s));
    CHECK_HIP(hipMemcpyAsync(m->d_x, in->noise, (size_t)m->ah * m->ad * 4, hipMemcpyHostToDevice, s));
    /* the copies read pageable host memory; finish them before freeing */
    CHECK_HIP(hipStreamSynchronize(s));
    free(ids); free(pp); free(img_idx); free(txt_idx); free(patches); free(state);
    return 0;
}

/* VLA_HIP_GR00T_DUMP=prefix: write the stage outputs vla.cpp's VLA_GR00T_N17_DUMP writes. */
static void dump_f32(const char *prefix, const char *name, const float *d, int n0, int n1) {
    char path[1024];
    snprintf(path, sizeof path, "%s_%s_%dx%d.f32", prefix, name, n0, n1);
    float *h = malloc((size_t)n0 * n1 * 4);
    CHECK_HIP(hipMemcpy(h, d, (size_t)n0 * n1 * 4, hipMemcpyDeviceToHost));
    FILE *f = fopen(path, "wb");
    if (f) {
        fwrite(h, 4, (size_t)n0 * n1, f);
        fclose(f);
    }
    free(h);
}

static void dump_stages(gr00t_model *m, const char *prefix) {
    char nm[64];
    const int D = m->lm_h, K = m->ntok;
    CHECK_HIP(hipStreamSynchronize(m->stream));
    for (int v = 0; v < m->n_views; ++v) {
        snprintf(nm, sizeof nm, "vit_view%d", v);
        dump_f32(prefix, nm, m->d_img_emb + (size_t)v * K * D, D, K);
        for (int j = 0; j < 3; ++j) {
            snprintf(nm, sizeof nm, "ds%d_view%d", j, v);
            dump_f32(prefix, nm, m->d_ds[j] + (size_t)v * K * D, D, K);
        }
    }
    dump_f32(prefix, "eagle", m->d_h, D, m->seq);
    if (!m->jepa)
        dump_f32(prefix, "vl_embs", m->d_vl, D, m->seq);
}

int gr00t_model_predict(gr00t_model *m, const vla_inputs_host *in, float *actions,
                        vla_hip_stats *st) {
    const double t0 = vla_now_ms();
    if (in->n_views < 1 || in->n_views > m->max_views || in->side != m->side) {
        fprintf(stderr, "vla-hip(gr00t): %d views of %d px; this model takes 1..%d views of %d px\n",
                in->n_views, in->side, m->max_views, m->side);
        return -1;
    }
    if (in->n_noise != m->ah * m->ad) {
        fprintf(stderr, "vla-hip(gr00t): noise has %d floats, expected %d\n", in->n_noise,
                m->ah * m->ad);
        return -1;
    }
    for (int v = 0; v < in->n_views; ++v)
        if (!in->images[v] && !in->images_f32[v]) {
            fprintf(stderr, "vla-hip(gr00t): view %d has no pixels\n", v);
            return -1;
        }
    if (upload_inputs(m, in))
        return -1;
    memset(st, 0, sizeof(*st));
    hipStream_t s = m->stream;
    const int key[4] = { m->n_views, m->seq, m->n_img, m->n_txt };
    const int graph = m->opts.use_graph && !m->opts.phase_timing;
    int gi = -1;
    if (graph) {
        for (int i = 0; i < GR00T_GRAPHS && gi < 0; ++i)
            if (m->graph[i] && !memcmp(key, m->gkey[i], sizeof key))
                gi = i;
        if (gi < 0) { /* a free slot, else the least recently used one */
            gi = 0;
            for (int i = 0; i < GR00T_GRAPHS; ++i)
                if (!m->graph[i] || m->gused[i] < m->gused[gi]) {
                    gi = i;
                    if (!m->graph[i])
                        break;
                }
            if (m->graph[gi])
                CHECK_HIP(hipGraphExecDestroy(m->graph[gi]));
            /* eager pass first so first-use setup stays out of the capture; it consumed the inputs */
            run_forward(m, 0);
            CHECK_HIP(hipStreamSynchronize(s));
            if (upload_inputs(m, in))
                return -1;
            m->graph[gi] = capture_graph(m);
            if (m->graph[gi]) {
                memcpy(m->gkey[gi], key, sizeof key);
            } else {
                fprintf(stderr, "vla-hip(gr00t): graph capture failed; running eagerly\n");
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
    CHECK_HIP(hipMemcpyAsync(actions, m->d_x, (size_t)m->ah * m->ad * 4, hipMemcpyDeviceToHost, s));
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
    const char *dump = getenv("VLA_HIP_GR00T_DUMP");
    if (dump && *dump)
        dump_stages(m, dump);
    st->ms_total = vla_now_ms() - t0;
    return 0;
}

void gr00t_model_free(gr00t_model *m) {
    if (!m)
        return;
    for (int i = 0; i < GR00T_GRAPHS; ++i)
        if (m->graph[i])
            hipGraphExecDestroy(m->graph[i]);
    hipStreamDestroy(m->stream);
    for (int i = 0; i < 4; ++i)
        hipEventDestroy(m->ev[i]);
    gguf_close(&m->g);
    /* Device memory is released with the process; the CLI loads one model. */
    free(m->vit); free(m->lm); free(m->vlsa); free(m->dit);
    free(m->row); free(m->col); free(m->h_emb); free(m->h_emb_idx);
    free(m);
}
