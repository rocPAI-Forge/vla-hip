/*
 * pi0.5 (PaliGemma SigLIP + Gemma prefix + adaRMS action expert) on HIP.
 * Numeric contract matches vla.cpp CPU: BF16 GEMMs, f32 norms / RoPE / softmax.
 */
#include "pi05_internal.h"

#include "gguf.h"
#include "vla_kernels.h"

#include <hip/hip_runtime_api.h>
#include <hipblas/hipblas.h>
#include <math.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#define CHECK_HIP(x)                                                                   \
    do {                                                                               \
        hipError_t e_ = (x);                                                           \
        if (e_ != hipSuccess) {                                                        \
            fprintf(stderr, "vla-hip(pi05): %s:%d %s: %s\n", __FILE__, __LINE__, #x, \
                    hipGetErrorString(e_));                                            \
            exit(3);                                                                   \
        }                                                                              \
    } while (0)

#define CHECK_BLAS(x)                                                                  \
    do {                                                                               \
        hipblasStatus_t e_ = (x);                                                      \
        if (e_ != HIPBLAS_STATUS_SUCCESS) {                                            \
            fprintf(stderr, "vla-hip(pi05): %s:%d %s: hipblas status %d\n", __FILE__, \
                    __LINE__, #x, (int)e_);                                            \
            exit(3);                                                                   \
        }                                                                              \
    } while (0)

#define DM_SLACK ((size_t)512 << 10)
/* prefix GEMM operands (weights and activations) get rows K + LD_PAD apart:
 * power-of-two strides alias DRAM channels and halve the tiled GEMM rate */
#define LD_PAD 64

typedef struct {
    /* bf16, converted from GGUF F32; wqkv = [q|k|v] rows, wgu = [gate|up] rows */
    uint16_t *wqkv, *wo, *wgu, *wdown;
    /* expert with VLA_HIP_EXPERT_I8: the w* buffers hold vk_quant_pack_i8 bytes */
    float *sqkv, *so, *sgu, *sdown;
    float *ln_in, *ln_post;
} gemma_layer;

typedef struct {
    uint16_t *wqkv, *wo, *wfc1, *wfc2;
    float *bqkv, *bo, *bfc1, *bfc2;
    float *ln1w, *ln1b, *ln2w, *ln2b;
} vit_layer;

struct pi05_model {
    vla_hip_opts opts;
    gguf_file g;
    hipStream_t stream;
    hipEvent_t ev[4]; /* --phase: vision / prefix / denoise boundaries */
    hipblasHandle_t blas;
    int use_blas;
    int packed;   /* expert bf16 weights are fragment-major (vk_pack_bf16) */
    int vit_packed; /* so are the ViT layers' (vk_gemm_packed_wide), fc1 with vit_n1 rows */
    int expert_i8; /* VLA_HIP_EXPERT_I8=1: expert weights int8 per-row (vk_quant_pack_i8) */
    int attn_f32; /* VLA_HIP_ATTN_F32=1: f32 SGEMM attention instead of fp16 flash */
    int kvt;      /* LM / expert attention on fp16 K and V^T copies (VLA_HIP_ATTN_KVT=0: off) */
    /*
     * Expert GEMM epilogues (packed, chunk <= 64): gate / up interleaved by 8
     * with the GeGLU in the GEMM (vk_gemm_packed_geglu), q / k rows in
     * vk_gemm_packed_rope_tab's order with RoPE and the K / V stores in it.
     */
    int ex_fused;

    int hidden, inter, n_q, n_kv, head_dim, n_layers, vocab;
    int ldh, ldi; /* padded prefix row strides for K = hidden and K = inter */
    int ldvi;     /* vision fc2 K = vit_inter zero-padded to a multiple of 64 (tiled GEMM) */
    int vit_n1;   /* vision fc1 N = vit_inter zero-padded to a multiple of 128 (wide GEMM) */
    int ex_h, ex_inter, chunk, steps, max_state, max_action, real_state, real_action;
    int n_lang;
    float norm_eps, rms_eps, rope_base;
    double min_period, max_period;
    int vit_h, vit_layers, vit_heads, vit_hd, vit_inter, side, patch, n_img_tok;
    float vit_eps;
    int grid, n_patch;
    int max_views;
    int quantile_norm;

    vit_layer *vit;
    float *patch_w, *patch_b, *pos, *post_lnw, *post_lnb;
    uint16_t *mm_proj;
    float *mm_proj_b;
    gemma_layer *pl, *ex;
    float *w_ain, *b_ain, *w_aout, *b_aout;
    float *ada_mod;    /* host [steps][nj][3*ex_h] */
    float *d_ada_mod;  /* device copy of ada_mod */
    float *action_mean, *action_std, *action_q01, *action_q99;
    float *state_q01, *state_q99; /* prompt state discretization; n_state_q = 0 when absent */
    int n_state_q;
    int prefix_views, prefix_tokens; /* shape of the prefix K/V of the last full predict */
    const float *tok_emb;

    uint8_t *d_rgb;
    float *d_rgbf;                /* views passed as float RGB */
    int *d_pxf32, h_pxf32[VLA_MAX_VIEWS]; /* per view: 1 when d_rgbf holds it */
    float *d_chw, *d_cols, *d_hv, *d_big, *d_scores, *d_img_emb;
    size_t scores_floats; /* d_scores also holds split-attention partials */
    uint16_t *d_vb, *d_attn;
    uint16_t *d_vgelu; /* fc2 input [rows][ldvi], pad columns stay zero */
    float *d_hpre, *d_q, *d_norm;
    uint16_t *d_xb;  /* prefix bf16 GEMM input [np][ldh] */
    uint16_t *d_act; /* prefix GeGLU output, ffn_down input [np][ldi] */
    float **d_pk, **d_pv;
    uint16_t *d_q16, **d_k16, **d_vt16; /* fp16 q, K [S][kv], V^T [kv][vt_ld] for kvt */
    int vt_ld;
    float *d_lang;
    int32_t *d_pos_pre, *d_pos_suf;
    float *d_x, *d_h, *d_hn, *d_vt, *d_mlp; /* d_mlp: [rows][gate|up] or [rows][qkv] */
    float *d_rope_pre, *d_rope_suf;           /* [rows][head_dim/2] (cos, sin) */
    uint16_t *d_exb;
    uint16_t *d_exg; /* ex_fused: the fused GeGLU's output [chunk][ex_inter] */
};

static void *dmalloc(size_t n) {
    void *p = NULL;
    CHECK_HIP(hipMalloc(&p, n + DM_SLACK));
    CHECK_HIP(hipMemset(p, 0, n + DM_SLACK));
    CHECK_HIP(hipDeviceSynchronize());
    return p;
}

static const gguf_tensor *need_t(pi05_model *m, const char *name) {
    const gguf_tensor *t = gguf_find(&m->g, name);
    if (!t) {
        fprintf(stderr, "vla-hip(pi05): missing tensor %s\n", name);
        exit(2);
    }
    return t;
}

static float *host_f32(pi05_model *m, const char *name, int64_t expect) {
    const gguf_tensor *t = need_t(m, name);
    if (expect && gguf_nelem(t) != expect) {
        fprintf(stderr, "vla-hip(pi05): %s size mismatch\n", name);
        exit(2);
    }
    float *h = malloc((size_t)gguf_nelem(t) * 4);
    if (gguf_read_f32(t, h))
        exit(2);
    return h;
}

static float *up_f32(pi05_model *m, const char *name, int64_t expect) {
    const gguf_tensor *t = need_t(m, name);
    const int64_t n = expect ? expect : gguf_nelem(t);
    float *h = malloc((size_t)n * 4);
    if (gguf_read_f32(t, h))
        exit(2);
    float *d = dmalloc((size_t)n * 4);
    CHECK_HIP(hipMemcpy(d, h, (size_t)n * 4, hipMemcpyHostToDevice));
    free(h);
    return d;
}

static float *up_gemma_norm(pi05_model *m, const char *name, int64_t n) {
    float *h = host_f32(m, name, n);
    for (int64_t i = 0; i < n; ++i)
        h[i] += 1.0f;
    float *d = dmalloc((size_t)n * 4);
    CHECK_HIP(hipMemcpy(d, h, (size_t)n * 4, hipMemcpyHostToDevice));
    free(h);
    return d;
}

/*
 * GGUF stores Gemma GEMM weights as F32; vla.cpp converts to BF16 at load.
 * The n tensors (same input width K) are stacked as rows of one [sum N][K]
 * matrix whose rows are K + pad elements apart (pad elements are zero).
 * il > 0 (two tensors of equal rows) interleaves them in il-row groups instead:
 * il = 16 gives [a0..a15, b0..b15, a16..a31, ...] for VK_EPI_GEGLU_IL16, il = 8
 * the order of vk_gemm_packed_geglu. The first rope_rows rows (q and k heads)
 * go to vk_gemm_packed_rope_tab's order, vk_rope_rows_hd's inverse.
 */
static uint16_t *up_gemm_bf16_cat(pi05_model *m, const char *const *names, int n_t, int pad,
                                  int il, int64_t rope_rows) {
    const int64_t hd = m->head_dim, hh = hd / 2;
    const int64_t K = need_t(m, names[0])->ne[0], ld = K + pad;
    int64_t rows = 0;
    for (int i = 0; i < n_t; ++i) {
        const gguf_tensor *t = need_t(m, names[i]);
        if (t->ne[0] != K) {
            fprintf(stderr, "vla-hip(pi05): %s width mismatch\n", names[i]);
            exit(2);
        }
        rows += gguf_nelem(t) / K;
    }
    uint16_t *hb = calloc((size_t)(rows * ld), 2);
    int64_t r0 = 0;
    for (int i = 0; i < n_t; ++i) {
        const gguf_tensor *t = need_t(m, names[i]);
        const int64_t ni = gguf_nelem(t);
        float *h = malloc((size_t)ni * 4);
        if (gguf_read_f32(t, h))
            exit(2);
        for (int64_t r = 0; r < ni / K; ++r) {
            const float *src = h + r * K;
            int64_t dr = il ? (r / il) * 2 * il + i * il + r % il : r0 + r;
            if (dr < rope_rows) {
                const int64_t x = dr % hd, y = x % hh;
                dr = dr / hd * hd + y / 8 * 16 + y % 8 + (x >= hh ? 8 : 0);
            }
            uint16_t *dst = hb + dr * ld;
            for (int64_t c = 0; c < K; ++c) {
                uint32_t u;
                memcpy(&u, &src[c], 4);
                dst[c] = (uint16_t)((u + (0x7fffu + ((u >> 16) & 1u))) >> 16);
            }
        }
        free(h);
        r0 += ni / K;
    }
    uint16_t *d = dmalloc((size_t)(rows * ld) * 2);
    CHECK_HIP(hipMemcpy(d, hb, (size_t)(rows * ld) * 2, hipMemcpyHostToDevice));
    free(hb);
    return d;
}

static uint16_t *up_gemm_bf16(pi05_model *m, const char *name, int pad) {
    return up_gemm_bf16_cat(m, &name, 1, pad, 0, 0);
}

/* Replaces a device array of rows * row_bytes with a zero-padded one of to rows. */
static void *pad_rows(void *W, size_t row_bytes, int rows, int to) {
    void *P = dmalloc(row_bytes * to);
    CHECK_HIP(hipMemcpy(P, W, row_bytes * rows, hipMemcpyDeviceToDevice));
    CHECK_HIP(hipFree(W));
    return P;
}

/* Replaces a device bf16 [N][K] matrix with its fragment-major packing. */
static uint16_t *pack_bf16(pi05_model *m, uint16_t *W, int N, int K) {
    uint16_t *P = dmalloc((size_t)N * K * 2);
    if (vk_pack_bf16(W, P, N, K, m->stream)) {
        fprintf(stderr, "vla-hip(pi05): cannot pack %dx%d weight\n", N, K);
        exit(2);
    }
    CHECK_HIP(hipStreamSynchronize(m->stream));
    CHECK_HIP(hipFree(W));
    return P;
}

/* Replaces a device bf16 [N][K] matrix with packed int8 + per-row scales. */
static uint16_t *pack_i8(pi05_model *m, uint16_t *W, int N, int K, float **scale) {
    uint8_t *P = dmalloc((size_t)N * K);
    *scale = dmalloc((size_t)N * 4);
    if (vk_quant_pack_i8(W, P, *scale, N, K, m->stream)) {
        fprintf(stderr, "vla-hip(pi05): cannot quantize %dx%d weight\n", N, K);
        exit(2);
    }
    CHECK_HIP(hipStreamSynchronize(m->stream));
    CHECK_HIP(hipFree(W));
    return (uint16_t *)P;
}

static uint16_t *up_bf16(pi05_model *m, const char *name, int64_t in) {
    const gguf_tensor *t = need_t(m, name);
    if (t->type != GGUF_T_BF16 || t->ne[0] != in) {
        fprintf(stderr, "vla-hip(pi05): %s: expected bf16 in=%lld\n", name, (long long)in);
        exit(2);
    }
    uint16_t *d = dmalloc(t->nbytes);
    CHECK_HIP(hipMemcpy(d, t->data, t->nbytes, hipMemcpyHostToDevice));
    return d;
}

static void gemm_bf16(pi05_model *m, const uint16_t *W, const uint16_t *X, int ldx, float *Y,
                      int ldy, int out, int in, int T, float beta) {
    if (!m->use_blas && !vk_gemm_bf16(W, X, ldx, Y, ldy, out, in, T, beta, m->stream))
        return;
    const float alpha = 1.0f;
    CHECK_BLAS(hipblasGemmEx(m->blas, HIPBLAS_OP_T, HIPBLAS_OP_N, out, T, in, &alpha, W,
                             HIP_R_16BF, in, X, HIP_R_16BF, ldx, &beta, Y, HIP_R_32F, ldy,
                             HIPBLAS_COMPUTE_32F, HIPBLAS_GEMM_DEFAULT));
}

/* Prefix GEMM: W rows ldw apart (padded at load). */
static void gemm_pl(pi05_model *m, const uint16_t *W, int ldw, const uint16_t *X, int ldx,
                    float *Y, int ldy, int out, int in, int T, float beta) {
    if (!m->use_blas &&
        !vk_gemm_bf16_ldw(W, ldw, X, ldx, Y, ldy, out, in, T, beta, NULL, VK_EPI_F32, m->stream))
        return;
    const float alpha = 1.0f;
    CHECK_BLAS(hipblasGemmEx(m->blas, HIPBLAS_OP_T, HIPBLAS_OP_N, out, T, in, &alpha, W,
                             HIP_R_16BF, ldw, X, HIP_R_16BF, ldx, &beta, Y, HIP_R_32F, ldy,
                             HIPBLAS_COMPUTE_32F, HIPBLAS_GEMM_DEFAULT));
}

/* GEMM on an expert weight that pack_bf16 / pack_i8 (scale != NULL) may have repacked. */
static void gemm_pk(pi05_model *m, const uint16_t *W, const float *scale, const uint16_t *X,
                    int ldx, float *Y, int ldy, int out, int in, int T, float beta) {
    if (!m->packed) {
        gemm_bf16(m, W, X, ldx, Y, ldy, out, in, T, beta);
        return;
    }
    for (int r = 0; r < T; r += 128) {
        const int t = T - r < 128 ? T - r : 128;
        const uint16_t *x = X + (size_t)r * ldx;
        float *y = Y + (size_t)r * ldy;
        if (scale ? vk_gemm_i8_packed((const uint8_t *)W, scale, x, ldx, y, ldy, out, in, t, beta,
                                      m->stream)
                  : vk_gemm_bf16_packed(W, x, ldx, y, ldy, out, in, t, beta, m->stream)) {
            fprintf(stderr, "vla-hip(pi05): packed GEMM %dx%d (T=%d) unsupported\n", out, in, t);
            exit(3);
        }
    }
}

static void gemm_f32(pi05_model *m, const float *W, const float *X, int ldx, float *Y, int ldy,
                     int out, int in, int T, float beta) {
    if (!m->use_blas && !vk_gemm_f32(W, X, ldx, Y, ldy, out, in, T, beta, m->stream))
        return;
    const float alpha = 1.0f;
    CHECK_BLAS(hipblasSgemm(m->blas, HIPBLAS_OP_T, HIPBLAS_OP_N, out, T, in, &alpha, W, in, X,
                            ldx, &beta, Y, ldy));
}

static int n_prefix_max(const pi05_model *m, int n_views) {
    return n_views * m->n_img_tok + m->n_lang;
}

static int qf_dim(const pi05_model *m) {
    return m->n_q * m->head_dim;
}

static int kv_dim(const pi05_model *m) {
    return m->n_kv * m->head_dim;
}

static float silu_f(float x) {
    return x / (1.0f + expf(-x));
}

/*
 * LM / expert attention: q [T][Hq*D] f32, k / v [S][kv] f32, out [T][Hq*D] bf16
 * with rows out_ld apart. With one shared KV head the q rows are [T*Hq][D]
 * contiguous, so every head is one single-head attention over T*Hq rows.
 */
static void attn_lm(pi05_model *m, int l, const float *q, int T, const float *k, const float *v,
                    int S, uint16_t *out, int out_ld) {
    const int D = m->head_dim, Hq = m->n_q, kv = kv_dim(m), qf = qf_dim(m);
    const float scale = 1.0f / sqrtf((float)D);
    if (m->kvt && !vk_flash_attn_kvt(m->d_q16, D, m->d_k16[l], kv, m->d_vt16[l], m->vt_ld, out,
                                     out_ld, T * Hq, S, scale, Hq, m->d_scores, m->scores_floats,
                                     m->stream))
        return;
    if (m->n_kv == 1 && !m->attn_f32 &&
        !vk_flash_attn_wide(q, D, k, kv, v, kv, out, out_ld, T * Hq, S, 1, 1, D, scale, 1, 0, 0,
                            0, Hq, m->d_scores, m->scores_floats, m->stream))
        return;
    if (m->n_kv == 1) {
        const float one = 1.f, zero = 0.f;
        const int R = T * Hq;
        CHECK_BLAS(hipblasSgemm(m->blas, HIPBLAS_OP_T, HIPBLAS_OP_N, S, R, D, &one, k, kv, q, D,
                                &zero, m->d_scores, S));
        vk_softmax_rows(m->d_scores, R, S, scale, m->stream);
        CHECK_BLAS(hipblasSgemm(m->blas, HIPBLAS_OP_N, HIPBLAS_OP_N, D, R, S, &one, v, kv,
                                m->d_scores, S, &zero, m->d_cols, D));
    } else {
        vk_gqa_attn_f32(q, qf, k, kv, v, kv, m->d_cols, qf, m->d_scores, T, S, Hq, m->n_kv, D,
                        scale, m->stream);
    }
    if (out_ld == qf) {
        vk_f32_to_bf16(m->d_cols, out, (int64_t)T * qf, m->stream);
        return;
    }
    for (int t = 0; t < T; ++t) /* reference path only */
        vk_f32_to_bf16(m->d_cols + (size_t)t * qf, out + (size_t)t * out_ld, qf, m->stream);
}

/* Vision self-attention over n_views blocks of P rows of qkv [P][3H]; out [rows][H] bf16. */
static void attn_vit(pi05_model *m, float *qkv, int qkv_w, int H, int P, int heads, int hd,
                     int n_views, uint16_t *out) {
    const float scale = 1.0f / sqrtf((float)hd);
    if (!m->attn_f32 &&
        !vk_flash_attn_wide(qkv, qkv_w, qkv + H, qkv_w, qkv + 2 * H, qkv_w, out, H, P, P, heads,
                            heads, hd, scale, n_views, (int64_t)P * qkv_w, (int64_t)P * qkv_w,
                            (int64_t)P * H, 1, NULL, 0, m->stream))
        return;
    const float one = 1.f, zero = 0.f;
    for (int v = 0; v < n_views; ++v) {
        const float *x = qkv + (size_t)v * P * qkv_w;
        CHECK_BLAS(hipblasSgemmStridedBatched(m->blas, HIPBLAS_OP_T, HIPBLAS_OP_N, P, P, hd, &one,
                                              x + H, qkv_w, hd, x, qkv_w, hd, &zero, m->d_scores,
                                              P, (long long)P * P, heads));
        vk_softmax_rows(m->d_scores, heads * P, P, scale, m->stream);
        CHECK_BLAS(hipblasSgemmStridedBatched(m->blas, HIPBLAS_OP_N, HIPBLAS_OP_N, hd, P, P, &one,
                                              x + 2 * H, qkv_w, hd, m->d_scores, P,
                                              (long long)P * P, &zero,
                                              m->d_cols + (size_t)v * P * H, H, hd, heads));
    }
    vk_f32_to_bf16(m->d_cols, out, (int64_t)n_views * P * H, m->stream);
}

static void load_config(pi05_model *m) {
    gguf_file *g = &m->g;
    m->hidden      = (int)gguf_u(g, "pi05.hidden", 0);
    m->inter       = (int)gguf_u(g, "pi05.intermediate", 0);
    m->n_q         = (int)gguf_u(g, "pi05.n_q_heads", 0);
    m->n_kv        = (int)gguf_u(g, "pi05.n_kv_heads", 0);
    m->head_dim    = (int)gguf_u(g, "pi05.head_dim", 0);
    m->n_layers    = (int)gguf_u(g, "pi05.n_layers", 0);
    m->vocab       = (int)gguf_u(g, "pi05.vocab_size", 0);
    m->ex_h        = (int)gguf_u(g, "pi05.expert_h", 0);
    m->ex_inter    = (int)gguf_u(g, "pi05.expert_inter", 0);
    m->chunk       = (int)gguf_u(g, "pi05.chunk_size", 0);
    m->steps       = (int)gguf_u(g, "pi05.num_steps", 0);
    m->max_state   = (int)gguf_u(g, "pi05.max_state_dim", 0);
    m->max_action  = (int)gguf_u(g, "pi05.max_action_dim", 0);
    m->real_state  = (int)gguf_u(g, "pi05.real_state_dim", 0);
    m->real_action = (int)gguf_u(g, "pi05.real_action_dim", 0);
    m->n_lang      = (int)gguf_u(g, "pi05.tokenizer_max_length", 0);
    m->min_period  = gguf_f(g, "pi05.min_period", 4e-3);
    m->max_period  = gguf_f(g, "pi05.max_period", 4.0);
    m->norm_eps    = (float)gguf_f(g, "pi05.norm_eps", 1e-8);
    m->rms_eps     = (float)gguf_f(g, "pi05.rms_norm_eps", 1e-6);
    m->rope_base   = (float)gguf_f(g, "pi05.rope_theta", 10000.0);
    m->vit_h       = (int)gguf_u(g, "pi05.vit_hidden", 1152);
    m->vit_layers  = (int)gguf_u(g, "pi05.vit_layers", 27);
    m->vit_heads   = (int)gguf_u(g, "pi05.vit_heads", 16);
    m->side        = (int)gguf_u(g, "pi05.image_size", 224);
    m->patch       = (int)gguf_u(g, "pi05.patch_size", 14);
    m->n_img_tok   = (int)gguf_u(g, "pi05.n_img_tokens", 256);
    m->vit_eps     = (float)gguf_f(g, "pi05.vit_ln_eps", 1e-6);
    m->vit_hd      = m->vit_h / m->vit_heads;
    m->ldh         = m->hidden + LD_PAD;
    m->ldi         = m->inter + LD_PAD;
    m->grid        = m->side / m->patch;
    m->n_patch     = m->grid * m->grid;
    const gguf_kv *nm = gguf_find_kv(g, "pi05.norm_mode");
    m->quantile_norm = nm && nm->s && !strcmp(nm->s, "quantiles");
    if (!m->hidden || m->n_q * m->head_dim != m->hidden || m->grid * m->grid != m->n_img_tok) {
        fprintf(stderr, "vla-hip(pi05): bad geometry\n");
        exit(2);
    }
}

static int bake_adarms(pi05_model *m) {
    const int h = m->ex_h, nj = 2 * m->n_layers + 1, ns = m->steps, mod_w = 3 * h;
    const float dt = -1.0f / (float)ns;
    float *W_tin = host_f32(m, "time_mlp_in.weight", (int64_t)h * h);
    float *b_tin = host_f32(m, "time_mlp_in.bias", h);
    float *W_tout = host_f32(m, "time_mlp_out.weight", (int64_t)h * h);
    float *b_tout = host_f32(m, "time_mlp_out.bias", h);
    float **W = calloc((size_t)nj, sizeof(float *));
    float **B = calloc((size_t)nj, sizeof(float *));
    char name[128];
    for (int i = 0; i < m->n_layers; ++i) {
        snprintf(name, sizeof name, "aex.blk.%d.attn_norm.weight", i);
        W[2 * i] = host_f32(m, name, (int64_t)h * mod_w);
        snprintf(name, sizeof name, "aex.blk.%d.attn_norm.bias", i);
        B[2 * i] = host_f32(m, name, mod_w);
        snprintf(name, sizeof name, "aex.blk.%d.ffn_norm.weight", i);
        W[2 * i + 1] = host_f32(m, name, (int64_t)h * mod_w);
        snprintf(name, sizeof name, "aex.blk.%d.ffn_norm.bias", i);
        B[2 * i + 1] = host_f32(m, name, mod_w);
    }
    W[nj - 1] = host_f32(m, "aex.output_norm.weight", (int64_t)h * mod_w);
    B[nj - 1] = host_f32(m, "aex.output_norm.bias", mod_w);

    m->ada_mod = malloc((size_t)ns * nj * mod_w * sizeof(float));
    const int half = h / 2;
    for (int s = 0; s < ns; ++s) {
        const double time = 1.0 + (double)s * (double)dt;
        float tv[1024];
        for (int i = 0; i < half; ++i) {
            const double frac = half == 1 ? 0.0 : (double)i / (double)(half - 1);
            const double period = m->min_period * pow(m->max_period / m->min_period, frac);
            const double ang = (2.0 * M_PI / period) * time;
            tv[i] = (float)sin(ang);
            tv[half + i] = (float)cos(ang);
        }
        float c1[1024], cond[1024];
        for (int j = 0; j < h; ++j) {
            float acc = b_tin[j];
            for (int k = 0; k < h; ++k)
                acc += W_tin[(int64_t)k + (int64_t)j * h] * tv[k];
            c1[j] = silu_f(acc);
        }
        for (int j = 0; j < h; ++j) {
            float acc = b_tout[j];
            for (int k = 0; k < h; ++k)
                acc += W_tout[(int64_t)k + (int64_t)j * h] * c1[k];
            cond[j] = silu_f(acc);
        }
        for (int j = 0; j < nj; ++j) {
            float *mod = m->ada_mod + ((size_t)s * nj + j) * mod_w;
            for (int r = 0; r < mod_w; ++r) {
                float acc = B[j][r];
                for (int k = 0; k < h; ++k)
                    acc += W[j][(int64_t)k + (int64_t)r * h] * cond[k];
                mod[r] = acc;
            }
        }
    }
    for (int j = 0; j < nj; ++j)
        free(W[j]);
    free(W);
    for (int j = 0; j < nj; ++j)
        free(B[j]);
    free(B);
    free(W_tin);
    free(b_tin);
    free(W_tout);
    free(b_tout);
    return 0;
}

static void load_weights(pi05_model *m) {
    char a[160];
    const int H = m->vit_h;
    const gguf_tensor *fc1 = need_t(m, "vit.blk.0.fc1.weight");
    m->vit_inter = (int)fc1->ne[1];
    m->ldvi = (m->vit_inter + 63) / 64 * 64;
    m->vit_n1 = (m->vit_inter + 127) / 128 * 128;
    m->vit_packed = m->packed && H % 128 == 0 && m->vit_n1 <= m->ldvi;

    m->vit = calloc((size_t)m->vit_layers, sizeof(vit_layer));
    for (int i = 0; i < m->vit_layers; ++i) {
        vit_layer *L = &m->vit[i];
        char qn[160], kn[160], vn[160];
        snprintf(qn, sizeof qn, "vit.blk.%d.attn_q.weight", i);
        snprintf(kn, sizeof kn, "vit.blk.%d.attn_k.weight", i);
        snprintf(vn, sizeof vn, "vit.blk.%d.attn_v.weight", i);
        const char *qkv[3] = { qn, kn, vn };
        int64_t off = 0;
        uint16_t *d = dmalloc((size_t)3 * H * H * 2);
        for (int q = 0; q < 3; ++q) {
            const gguf_tensor *t = need_t(m, qkv[q]);
            CHECK_HIP(hipMemcpy(d + off, t->data, t->nbytes, hipMemcpyHostToDevice));
            off += H * H;
        }
        L->wqkv = d;
        snprintf(a, sizeof a, "vit.blk.%d.attn_q.bias", i);
        float *hb = host_f32(m, a, 0);
        float *bq = hb;
        snprintf(a, sizeof a, "vit.blk.%d.attn_k.bias", i);
        float *bk = host_f32(m, a, 0);
        snprintf(a, sizeof a, "vit.blk.%d.attn_v.bias", i);
        float *bv = host_f32(m, a, 0);
        const int64_t qbw = 3 * H;
        float *bh = malloc((size_t)qbw * 4);
        memcpy(bh, bq, (size_t)H * 4);
        memcpy(bh + H, bk, (size_t)H * 4);
        memcpy(bh + 2 * H, bv, (size_t)H * 4);
        L->bqkv = dmalloc((size_t)qbw * 4);
        CHECK_HIP(hipMemcpy(L->bqkv, bh, (size_t)qbw * 4, hipMemcpyHostToDevice));
        free(bh);
        free(bq);
        free(bk);
        free(bv);
        snprintf(a, sizeof a, "vit.blk.%d.attn_o.weight", i);
        L->wo = up_bf16(m, a, H);
        snprintf(a, sizeof a, "vit.blk.%d.attn_o.bias", i);
        L->bo = up_f32(m, a, H);
        snprintf(a, sizeof a, "vit.blk.%d.fc1.weight", i);
        L->wfc1 = up_bf16(m, a, H);
        snprintf(a, sizeof a, "vit.blk.%d.fc1.bias", i);
        L->bfc1 = up_f32(m, a, m->vit_inter);
        snprintf(a, sizeof a, "vit.blk.%d.fc2.weight", i);
        L->wfc2 = up_gemm_bf16(m, a, m->ldvi - m->vit_inter);
        snprintf(a, sizeof a, "vit.blk.%d.fc2.bias", i);
        L->bfc2 = up_f32(m, a, H);
        snprintf(a, sizeof a, "vit.blk.%d.ln1.weight", i);
        L->ln1w = up_f32(m, a, H);
        snprintf(a, sizeof a, "vit.blk.%d.ln1.bias", i);
        L->ln1b = up_f32(m, a, H);
        snprintf(a, sizeof a, "vit.blk.%d.ln2.weight", i);
        L->ln2w = up_f32(m, a, H);
        snprintf(a, sizeof a, "vit.blk.%d.ln2.bias", i);
        L->ln2b = up_f32(m, a, H);
        if (m->vit_packed) {
            L->wqkv = pack_bf16(m, L->wqkv, 3 * H, H);
            L->wo = pack_bf16(m, L->wo, H, H);
            L->wfc1 = pad_rows(L->wfc1, (size_t)H * 2, m->vit_inter, m->vit_n1);
            L->wfc1 = pack_bf16(m, L->wfc1, m->vit_n1, H);
            L->bfc1 = pad_rows(L->bfc1, 4, m->vit_inter, m->vit_n1);
            L->wfc2 = pack_bf16(m, L->wfc2, H, m->ldvi);
        }
    }
    m->patch_w  = up_f32(m, "vit.patch_embd.weight", (int64_t)H * 3 * m->patch * m->patch);
    m->patch_b  = up_f32(m, "vit.patch_embd.bias", H);
    m->pos      = up_f32(m, "vit.pos_embd", (int64_t)H * m->n_patch);
    m->post_lnw = up_f32(m, "vit.post_ln.weight", H);
    m->post_lnb = up_f32(m, "vit.post_ln.bias", H);
    m->mm_proj  = up_bf16(m, "mm.proj.weight", H);
    const gguf_tensor *pb = gguf_find(&m->g, "mm.proj.bias");
    m->mm_proj_b = pb ? up_f32(m, "mm.proj.bias", m->hidden) : NULL;

    m->pl = calloc((size_t)m->n_layers, sizeof(gemma_layer));
    m->ex = calloc((size_t)m->n_layers, sizeof(gemma_layer));
    const int qkv_n = qf_dim(m) + 2 * kv_dim(m);
    for (int i = 0; i < m->n_layers; ++i) {
        char n0[160], n1[160], n2[160];
        const char *cat[3] = { n0, n1, n2 };
        for (int e = 0; e < 2; ++e) {
            const char *pfx = e ? "aex" : "vlm";
            gemma_layer *L = e ? &m->ex[i] : &m->pl[i];
            const int pad = e ? 0 : LD_PAD; /* expert weights are packed instead */
            snprintf(n0, sizeof n0, "%s.blk.%d.attn_q.weight", pfx, i);
            snprintf(n1, sizeof n1, "%s.blk.%d.attn_k.weight", pfx, i);
            snprintf(n2, sizeof n2, "%s.blk.%d.attn_v.weight", pfx, i);
            L->wqkv = up_gemm_bf16_cat(m, cat, 3, pad, 0,
                                       e && m->ex_fused ? qf_dim(m) + kv_dim(m) : 0);
            snprintf(a, sizeof a, "%s.blk.%d.attn_o.weight", pfx, i);
            L->wo = up_gemm_bf16(m, a, pad);
            snprintf(n0, sizeof n0, "%s.blk.%d.ffn_gate.weight", pfx, i);
            snprintf(n1, sizeof n1, "%s.blk.%d.ffn_up.weight", pfx, i);
            /* gate / up interleaved for the fused GeGLU epilogues */
            L->wgu = up_gemm_bf16_cat(m, cat, 2, pad, e ? (m->ex_fused ? 8 : 0) : 16, 0);
            snprintf(a, sizeof a, "%s.blk.%d.ffn_down.weight", pfx, i);
            L->wdown = up_gemm_bf16(m, a, pad);
        }
        gemma_layer *P = &m->pl[i];
        snprintf(a, sizeof a, "vlm.blk.%d.attn_norm.weight", i);
        P->ln_in = up_gemma_norm(m, a, m->hidden);
        snprintf(a, sizeof a, "vlm.blk.%d.ffn_norm.weight", i);
        P->ln_post = up_gemma_norm(m, a, m->hidden);

        if (m->expert_i8) {
            gemma_layer *E = &m->ex[i];
            E->wqkv  = pack_i8(m, E->wqkv, qkv_n, m->ex_h, &E->sqkv);
            E->wo    = pack_i8(m, E->wo, m->ex_h, qf_dim(m), &E->so);
            E->wgu   = pack_i8(m, E->wgu, 2 * m->ex_inter, m->ex_h, &E->sgu);
            E->wdown = pack_i8(m, E->wdown, m->ex_h, m->ex_inter, &E->sdown);
        } else if (m->packed) {
            gemma_layer *E = &m->ex[i];
            E->wqkv  = pack_bf16(m, E->wqkv, qkv_n, m->ex_h);
            E->wo    = pack_bf16(m, E->wo, m->ex_h, qf_dim(m));
            E->wgu   = pack_bf16(m, E->wgu, 2 * m->ex_inter, m->ex_h);
            E->wdown = pack_bf16(m, E->wdown, m->ex_h, m->ex_inter);
        }
    }

    m->w_ain  = up_f32(m, "action_in_proj.weight", (int64_t)m->max_action * m->ex_h);
    m->b_ain  = up_f32(m, "action_in_proj.bias", m->ex_h);
    m->w_aout = up_f32(m, "action_out_proj.weight", (int64_t)m->ex_h * m->max_action);
    m->b_aout = up_f32(m, "action_out_proj.bias", m->max_action);

    m->action_mean = host_f32(m, "action_mean", m->real_action);
    m->action_std  = host_f32(m, "action_std", m->real_action);
    if (m->quantile_norm) {
        m->action_q01 = host_f32(m, "action_q01", m->real_action);
        m->action_q99 = host_f32(m, "action_q99", m->real_action);
    }
    const gguf_tensor *sq = gguf_find(&m->g, "state_q01");
    if (sq && gguf_find(&m->g, "state_q99")) {
        m->n_state_q = (int)gguf_nelem(sq);
        m->state_q01 = host_f32(m, "state_q01", m->n_state_q);
        m->state_q99 = host_f32(m, "state_q99", m->n_state_q);
    }

    const gguf_tensor *te = need_t(m, "token_embd.weight");
    if (te->type != GGUF_T_F32 || te->ne[0] != m->hidden) {
        fprintf(stderr, "vla-hip(pi05): token_embd.weight must be f32 [hidden,vocab]\n");
        exit(2);
    }
    m->vocab   = (int)te->ne[1];
    m->tok_emb = (const float *)te->data;
    if (bake_adarms(m))
        exit(2);
    const size_t ada_bytes =
        (size_t)m->steps * (2 * m->n_layers + 1) * 3 * m->ex_h * sizeof(float);
    m->d_ada_mod = dmalloc(ada_bytes);
    CHECK_HIP(hipMemcpy(m->d_ada_mod, m->ada_mod, ada_bytes, hipMemcpyHostToDevice));
}

static void alloc_activations(pi05_model *m) {
    const int V = m->max_views, H = m->vit_h, np = n_prefix_max(m, V), nf = np + m->chunk;
    const int qf = qf_dim(m), kv = kv_dim(m);
    const size_t rows = (size_t)V * m->n_patch;
    const int mlp_w = m->inter > m->ex_inter ? m->inter : m->ex_inter;
    const int mlp_r = np > m->chunk ? np : m->chunk;

    m->d_rgb     = dmalloc((size_t)V * m->side * m->side * 3);
    m->d_rgbf    = dmalloc((size_t)V * m->side * m->side * 3 * 4);
    m->d_pxf32   = dmalloc(VLA_MAX_VIEWS * sizeof(int));
    m->d_chw     = dmalloc((size_t)V * 3 * m->side * m->side * 4);
    m->d_cols    = dmalloc((size_t)np * m->hidden * 4);
    m->d_hv      = dmalloc(rows * H * 4);
    m->d_big     = dmalloc(rows * (size_t)m->vit_inter * 4);
    const int sc_side = np > m->n_patch ? np : m->n_patch;
    const int sc_heads = m->n_q > m->vit_heads ? m->n_q : m->vit_heads;
    m->scores_floats = (size_t)sc_heads * sc_side * sc_side;
    m->d_scores  = dmalloc(m->scores_floats * 4);
    m->d_vb      = dmalloc(rows * (size_t)m->vit_inter * 2);
    m->d_vgelu   = dmalloc(rows * (size_t)m->ldvi * 2);
    m->d_img_emb = dmalloc((size_t)V * m->n_img_tok * m->hidden * 4);
    m->d_hpre    = dmalloc((size_t)np * m->hidden * 4);
    m->d_norm    = dmalloc((size_t)mlp_r * mlp_w * 4);
    m->d_q       = dmalloc((size_t)np * qf * 4);
    m->d_attn    = dmalloc((size_t)np * m->hidden * 2);
    m->d_xb      = dmalloc((size_t)np * m->ldh * 2);
    m->d_act     = dmalloc((size_t)np * m->ldi * 2);
    m->d_pk      = calloc((size_t)m->n_layers, sizeof(float *));
    m->d_pv      = calloc((size_t)m->n_layers, sizeof(float *));
    for (int i = 0; i < m->n_layers; ++i) {
        m->d_pk[i] = dmalloc((size_t)nf * kv * 4);
        m->d_pv[i] = dmalloc((size_t)nf * kv * 4);
    }
    if (m->kvt) {
        /* V^T columns past the live keys stay zero: the kernel reads whole key tiles */
        m->vt_ld = (nf + 63) / 64 * 64 + 64;
        m->d_q16 = dmalloc((size_t)mlp_r * qf * 2);
        m->d_k16 = calloc((size_t)m->n_layers, sizeof(uint16_t *));
        m->d_vt16 = calloc((size_t)m->n_layers, sizeof(uint16_t *));
        for (int i = 0; i < m->n_layers; ++i) {
            m->d_k16[i] = dmalloc((size_t)nf * kv * 2);
            m->d_vt16[i] = dmalloc((size_t)kv * m->vt_ld * 2);
        }
    }
    m->d_lang     = dmalloc((size_t)m->n_lang * m->hidden * 4);
    m->d_pos_pre  = dmalloc((size_t)np * 4);
    m->d_pos_suf  = dmalloc((size_t)m->chunk * 4);
    m->d_rope_pre = dmalloc((size_t)np * m->head_dim * 4);
    m->d_rope_suf = dmalloc((size_t)m->chunk * m->head_dim * 4);
    m->d_x        = dmalloc((size_t)m->chunk * m->max_action * 4);
    m->d_h        = dmalloc((size_t)m->chunk * m->ex_h * 4);
    m->d_hn       = dmalloc((size_t)m->chunk * m->ex_h * 4);
    m->d_vt       = dmalloc((size_t)m->chunk * m->max_action * 4);
    m->d_mlp      = dmalloc((size_t)mlp_r * 2 * mlp_w * 4);
    m->d_exb      = dmalloc((size_t)mlp_r * mlp_w * 2);
    if (m->ex_fused)
        m->d_exg = dmalloc((size_t)m->chunk * m->ex_inter * 2);
}

pi05_model *pi05_model_load(const char *path, int max_views, const vla_hip_opts *opts) {
    pi05_model *m = calloc(1, sizeof(*m));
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
    CHECK_BLAS(hipblasCreate(&m->blas));
    CHECK_BLAS(hipblasSetStream(m->blas, m->stream));
    const char *eb = getenv("VLA_HIP_BLAS");
    m->use_blas = eb && *eb && strcmp(eb, "0");
    m->packed = !m->use_blas && vk_have_wmma();
    const char *ei = getenv("VLA_HIP_EXPERT_I8");
    m->expert_i8 = m->packed && ei && *ei && strcmp(ei, "0");
    const char *ea = getenv("VLA_HIP_ATTN_F32");
    m->attn_f32 = m->use_blas || (ea && *ea && strcmp(ea, "0"));
    const char *ek = getenv("VLA_HIP_ATTN_KVT");
    m->kvt = !m->attn_f32 && vk_have_wmma() && !(ek && !strcmp(ek, "0"));
    load_config(m);
    /* Bench-only overrides (GGUF defaults: chunk=50, num_steps=10 for pi05-libero). */
    const char *ec = getenv("VLA_HIP_CHUNK");
    if (ec && *ec) {
        const int c = atoi(ec);
        if (c < 1 || c > m->chunk) {
            fprintf(stderr, "vla-hip(pi05): VLA_HIP_CHUNK=%d invalid (1..%d)\n", c, m->chunk);
            exit(2);
        }
        m->chunk = c;
    }
    const char *es = getenv("VLA_HIP_STEPS");
    if (es && *es) {
        const int s = atoi(es);
        if (s < 1 || s > m->steps) {
            fprintf(stderr, "vla-hip(pi05): VLA_HIP_STEPS=%d invalid (1..%d)\n", s, m->steps);
            exit(2);
        }
        m->steps = s;
    }
    m->ex_fused = m->packed && m->chunk <= 64 && m->ex_inter % 8 == 0 && m->head_dim % 16 == 0;
    load_weights(m);
    alloc_activations(m);
    CHECK_HIP(hipDeviceSynchronize());
    return m;
}

void pi05_model_get_dims(const pi05_model *m, vla_hip_dims *d) {
    d->chunk           = m->chunk;
    d->max_action_dim  = m->max_action;
    d->real_action_dim = m->real_action;
    d->max_state_dim   = m->max_state;
    d->image_side      = m->side;
    d->num_steps       = m->steps;
}

/* Gemma MLP on the bf16 post-norm rows already in d_xb (row stride ldh). */
static void pl_mlp(pi05_model *m, gemma_layer *L, int rows) {
    const int gu = 2 * m->inter;
    if (m->use_blas || vk_gemm_bf16_ldw(L->wgu, m->ldh, m->d_xb, m->ldh, m->d_act, m->ldi, gu,
                                        m->hidden, rows, 0.f, NULL, VK_EPI_GEGLU_IL16,
                                        m->stream)) {
        gemm_pl(m, L->wgu, m->ldh, m->d_xb, m->ldh, m->d_mlp, gu, gu, m->hidden, rows, 0.f);
        vk_geglu_il16_bf16(m->d_mlp, m->d_act, m->ldi, rows, m->inter, m->stream);
    }
    gemm_pl(m, L->wdown, m->ldi, m->d_act, m->ldi, m->d_hpre, m->hidden, m->hidden, m->inter, rows,
            1.f);
}

/* input: d_exb (bf16, rows x ex_h); output: d_hn */
static void ex_mlp(pi05_model *m, gemma_layer *L, int rows) {
    hipStream_t s = m->stream;
    const int gu = 2 * m->ex_inter;
    if (m->ex_fused) {
        if (vk_gemm_packed_geglu(L->wgu, L->sgu, m->d_exb, m->ex_h, m->d_exg, m->ex_inter, gu,
                                 m->ex_h, rows, s)) {
            fprintf(stderr, "vla-hip(pi05): GeGLU GEMM (T=%d) unsupported\n", rows);
            exit(3);
        }
        gemm_pk(m, L->wdown, L->sdown, m->d_exg, m->ex_inter, m->d_hn, m->ex_h, m->ex_h,
                m->ex_inter, rows, 0.f);
        return;
    }
    gemm_pk(m, L->wgu, L->sgu, m->d_exb, m->ex_h, m->d_mlp, gu, gu, m->ex_h, rows, 0.f);
    vk_geglu_cat_bf16(m->d_mlp, m->d_exb, m->ex_inter, rows, m->ex_inter, s);
    gemm_pk(m, L->wdown, L->sdown, m->d_exb, m->ex_inter, m->d_hn, m->ex_h, m->ex_h, m->ex_inter, rows,
            0.f);
}

/*
 * ViT GEMM on the packed weights (vit_packed). In rocWMMA's lane order with
 * K = vit_h / ldvi (no power of two, so the tiled kernel does not rotate it)
 * every output equals the tiled path's: biases after a residual stay separate
 * (vk_bias), as there.
 */
static void vit_gemm(pi05_model *m, const uint16_t *P, const uint16_t *X, int ldx, void *Y,
                     int ldy, int N, int K, int T, float beta, const float *bias, int epi) {
    if (vk_gemm_packed_wide(P, X, ldx, Y, ldy, N, K, T, beta, bias, epi, 1, m->stream)) {
        fprintf(stderr, "vla-hip(pi05): ViT GEMM %dx%d (T=%d) unsupported\n", N, K, T);
        exit(3);
    }
}

static void run_vision(pi05_model *m, int n_views) {
    hipStream_t s = m->stream;
    const int H = m->vit_h, P = m->n_patch, rows = n_views * P;
    const int qkv_w = 3 * H, heads = m->vit_heads, hd = m->vit_hd;
    const size_t img = (size_t)m->side * m->side;

    for (int v = 0; v < n_views; ++v) {
        vk_px_to_chw(m->d_rgb + (size_t)v * img * 3, m->d_rgbf + (size_t)v * img * 3, m->d_pxf32 + v,
                     m->d_chw + (size_t)v * img * 3, m->side, s);
        vk_im2col_patch(m->d_chw + (size_t)v * img * 3,
                        m->d_cols + (size_t)v * P * 3 * m->patch * m->patch, m->side, m->patch,
                        s);
    }
    const int pd = 3 * m->patch * m->patch;
    gemm_f32(m, m->patch_w, m->d_cols, pd, m->d_hv, H, H, pd, rows, 0.f);
    for (int v = 0; v < n_views; ++v)
        vk_bias_pos(m->d_hv + (size_t)v * P * H, m->patch_b, m->pos, P, H, s);

    for (int l = 0; l < m->vit_layers; ++l) {
        vit_layer *L = &m->vit[l];
        vk_layernorm(m->d_hv, L->ln1w, L->ln1b, NULL, m->d_vb, rows, H, m->vit_eps, s);
        if (m->vit_packed) {
            vit_gemm(m, L->wqkv, m->d_vb, H, m->d_big, qkv_w, qkv_w, H, rows, 0.f, L->bqkv,
                     VK_EPI_F32);
        } else {
            gemm_bf16(m, L->wqkv, m->d_vb, H, m->d_big, qkv_w, qkv_w, H, rows, 0.f);
            vk_bias(m->d_big, L->bqkv, rows, qkv_w, qkv_w, s);
        }
        attn_vit(m, m->d_big, qkv_w, H, P, heads, hd, n_views, m->d_vb);
        if (m->vit_packed)
            vit_gemm(m, L->wo, m->d_vb, H, m->d_hv, H, H, H, rows, 1.f, NULL, VK_EPI_F32);
        else
            gemm_bf16(m, L->wo, m->d_vb, H, m->d_hv, H, H, H, rows, 1.f);
        vk_bias(m->d_hv, L->bo, rows, H, H, s);
        vk_layernorm(m->d_hv, L->ln2w, L->ln2b, NULL, m->d_vb, rows, H, m->vit_eps, s);
        if (m->vit_packed) {
            /* rows vit_inter.. of W and the bias are zero: GELU(0) = 0 keeps fc2's pad columns */
            vit_gemm(m, L->wfc1, m->d_vb, H, m->d_vgelu, m->ldvi, m->vit_n1, H, rows, 0.f,
                     L->bfc1, m->opts.gelu_fp16_lut ? VK_EPI_GELU_BF16_LUT : VK_EPI_GELU_BF16);
            vit_gemm(m, L->wfc2, m->d_vgelu, m->ldvi, m->d_hv, H, H, m->ldvi, rows, 1.f, NULL,
                     VK_EPI_F32);
        } else {
            gemm_bf16(m, L->wfc1, m->d_vb, H, m->d_big, m->vit_inter, m->vit_inter, H, rows,
                      0.f);
            vk_bias_gelu_bf16_ld(m->d_big, L->bfc1, m->d_vgelu, m->ldvi, rows, m->vit_inter,
                                 m->opts.gelu_fp16_lut, s);
            gemm_pl(m, L->wfc2, m->ldvi, m->d_vgelu, m->ldvi, m->d_hv, H, H, m->ldvi, rows, 1.f);
        }
        vk_bias(m->d_hv, L->bfc2, rows, H, H, s);
    }
    vk_layernorm(m->d_hv, m->post_lnw, m->post_lnb, NULL, m->d_vb, rows, H, m->vit_eps, s);
    gemm_bf16(m, m->mm_proj, m->d_vb, H, m->d_img_emb, m->hidden, m->hidden, H,
              n_views * m->n_img_tok, 0.f);
    if (m->mm_proj_b)
        vk_bias(m->d_img_emb, m->mm_proj_b, n_views * m->n_img_tok, m->hidden, m->hidden, s);
}

static void run_prefix(pi05_model *m, int n_views, int n_lang) {
    hipStream_t s = m->stream;
    const int np = n_views * m->n_img_tok + n_lang;
    const int qf = qf_dim(m), kv = kv_dim(m), qkv_w = qf + 2 * kv;
    const float lscale = sqrtf((float)m->hidden);

    CHECK_HIP(hipMemcpyAsync(m->d_hpre, m->d_img_emb,
                             (size_t)n_views * m->n_img_tok * m->hidden * 4, hipMemcpyDeviceToDevice,
                             s));
    vk_scale(m->d_lang, m->d_hpre + (size_t)n_views * m->n_img_tok * m->hidden,
             (int64_t)n_lang * m->hidden, lscale, s);

    vk_rope_table(m->d_pos_pre, np, m->head_dim, m->rope_base, m->d_rope_pre, s);
    for (int l = 0; l < m->n_layers; ++l) {
        gemma_layer *P = &m->pl[l];
        vk_rmsnorm_ld(m->d_hpre, P->ln_in, NULL, m->d_xb, m->ldh, np, m->hidden, m->rms_eps, s);
        gemm_pl(m, P->wqkv, m->ldh, m->d_xb, m->ldh, m->d_mlp, qkv_w, qkv_w, m->hidden, np, 0.f);
        vk_qkv_rope_tab(m->d_mlp, qkv_w, m->d_rope_pre, np, m->n_q, m->n_kv, m->head_dim, m->d_q,
                        qf, m->d_pk[l], m->d_pv[l], kv, m->d_q16, m->kvt ? m->d_k16[l] : NULL,
                        m->kvt ? m->d_vt16[l] : NULL, m->vt_ld, s);
        attn_lm(m, l, m->d_q, np, m->d_pk[l], m->d_pv[l], np, m->d_xb, m->ldh);
        gemm_pl(m, P->wo, m->ldh, m->d_xb, m->ldh, m->d_hpre, m->hidden, m->hidden, m->hidden, np,
                1.f);
        vk_rmsnorm_ld(m->d_hpre, P->ln_post, NULL, m->d_xb, m->ldh, np, m->hidden, m->rms_eps, s);
        pl_mlp(m, P, np);
    }
}

static void run_denoise(pi05_model *m, int n_views, int n_lang) {
    hipStream_t s = m->stream;
    const int np = n_views * m->n_img_tok + n_lang, nf = np + m->chunk;
    const int qf = qf_dim(m), kv = kv_dim(m), qkv_w = qf + 2 * kv;
    const int nj = 2 * m->n_layers + 1;
    const float dt = -1.f / (float)m->steps;

    const int E3 = 3 * m->ex_h;
    vk_rope_table(m->d_pos_suf, m->chunk, m->head_dim, m->rope_base, m->d_rope_suf, s);
    for (int step = 0; step < m->steps; ++step) {
        gemm_f32(m, m->w_ain, m->d_x, m->max_action, m->d_h, m->ex_h, m->ex_h, m->max_action,
                 m->chunk, 0.f);
        vk_bias(m->d_h, m->b_ain, m->chunk, m->ex_h, m->ex_h, s);
        /* gate of the residual add still pending from the previous sublayer */
        const float *gate = NULL;
        for (int l = 0; l < m->n_layers; ++l) {
            gemma_layer *E = &m->ex[l];
            const float *mod_a = m->d_ada_mod + ((size_t)step * nj + 2 * l) * E3;
            const float *mod_f = m->d_ada_mod + ((size_t)step * nj + 2 * l + 1) * E3;
            vk_add_adarms(m->d_h, gate ? m->d_hn : NULL, gate, mod_a, NULL, m->d_exb, m->chunk,
                          m->ex_h, m->rms_eps, s);
            uint16_t *k16 = m->kvt ? m->d_k16[l] + (size_t)np * kv : NULL;
            uint16_t *vt16 = m->kvt ? m->d_vt16[l] + np : NULL;
            if (m->ex_fused) {
                vk_rope_out o = { 0 };
                o.nq = m->n_q;
                o.nkv = m->n_kv;
                o.q = m->d_q;
                o.q_ld = qf;
                o.k = m->d_pk[l] + (size_t)np * kv;
                o.v = m->d_pv[l] + (size_t)np * kv;
                o.kv_ld = kv;
                o.k16 = k16;
                o.cs = m->d_rope_suf;
                o.hd = m->head_dim;
                o.q16 = m->d_q16;
                o.vt16 = vt16;
                o.vt_ld = m->vt_ld;
                if (vk_gemm_packed_rope_tab(E->wqkv, E->sqkv, m->d_exb, m->ex_h, m->ex_h,
                                            m->chunk, &o, s)) {
                    fprintf(stderr, "vla-hip(pi05): RoPE GEMM (T=%d) unsupported\n", m->chunk);
                    exit(3);
                }
            } else {
                gemm_pk(m, E->wqkv, E->sqkv, m->d_exb, m->ex_h, m->d_mlp, qkv_w, qkv_w, m->ex_h,
                        m->chunk, 0.f);
                vk_qkv_rope_tab(m->d_mlp, qkv_w, m->d_rope_suf, m->chunk, m->n_q, m->n_kv,
                                m->head_dim, m->d_q, qf, m->d_pk[l] + (size_t)np * kv,
                                m->d_pv[l] + (size_t)np * kv, kv, m->d_q16, k16, vt16, m->vt_ld,
                                s);
            }
            attn_lm(m, l, m->d_q, m->chunk, m->d_pk[l], m->d_pv[l], nf, m->d_exb, qf);
            gemm_pk(m, E->wo, E->so, m->d_exb, qf, m->d_hn, m->ex_h, m->ex_h, qf, m->chunk, 0.f);
            vk_add_adarms(m->d_h, m->d_hn, mod_a + 2 * m->ex_h, mod_f, NULL, m->d_exb, m->chunk,
                          m->ex_h, m->rms_eps, s);
            ex_mlp(m, E, m->chunk);
            gate = mod_f + 2 * m->ex_h;
        }
        const float *mod_o = m->d_ada_mod + ((size_t)step * nj + 2 * m->n_layers) * E3;
        vk_add_adarms(m->d_h, m->d_hn, gate, mod_o, m->d_hn, NULL, m->chunk, m->ex_h, m->rms_eps,
                      s);
        gemm_f32(m, m->w_aout, m->d_hn, m->ex_h, m->d_vt, m->max_action, m->max_action, m->ex_h,
                 m->chunk, 0.f);
        vk_euler(m->d_x, m->d_vt, m->b_aout, m->chunk, m->max_action, dt, s);
    }
}

static int upload_inputs(pi05_model *m, const vla_inputs_host *in) {
    const int V = in->n_views, n_lang = in->n_tokens;
    const int np = V * m->n_img_tok + n_lang;
    if (n_lang < 1 || n_lang > m->n_lang) {
        fprintf(stderr, "vla-hip(pi05): %d tokens, expected 1..%d\n", n_lang, m->n_lang);
        return -1;
    }
    /* Allow a longer noise file when VLA_HIP_CHUNK shortens the horizon; use the first rows. */
    if (in->n_noise < m->chunk * m->max_action) {
        fprintf(stderr, "vla-hip(pi05): noise size mismatch (need >= %d, got %d)\n",
                m->chunk * m->max_action, in->n_noise);
        return -1;
    }
    const size_t img = (size_t)m->side * m->side * 3;
    for (int v = 0; v < V; ++v) {
        m->h_pxf32[v] = in->images_f32[v] != NULL;
        if (m->h_pxf32[v])
            CHECK_HIP(hipMemcpyAsync(m->d_rgbf + v * img, in->images_f32[v], img * 4,
                                     hipMemcpyHostToDevice, m->stream));
        else if (in->images[v])
            CHECK_HIP(hipMemcpyAsync(m->d_rgb + v * img, in->images[v], img, hipMemcpyHostToDevice,
                                     m->stream));
        else {
            fprintf(stderr, "vla-hip(pi05): view %d has no pixels\n", v);
            return -1;
        }
    }
    CHECK_HIP(hipMemcpyAsync(m->d_pxf32, m->h_pxf32, (size_t)V * sizeof(int), hipMemcpyHostToDevice,
                             m->stream));

    float *lang = calloc((size_t)n_lang * m->hidden, sizeof(float));
    for (int i = 0; i < n_lang; ++i) {
        const int id = in->tokens[i];
        if (id < 0 || id >= m->vocab) {
            free(lang);
            return -1;
        }
        memcpy(lang + (size_t)i * m->hidden, m->tok_emb + (size_t)id * m->hidden,
               (size_t)m->hidden * 4);
    }
    int32_t *pp = malloc((size_t)np * 4);
    int32_t *sp = malloc((size_t)m->chunk * 4);
    for (int i = 0; i < np; ++i)
        pp[i] = i;
    for (int i = 0; i < m->chunk; ++i)
        sp[i] = np + i;

    CHECK_HIP(hipMemcpyAsync(m->d_lang, lang, (size_t)n_lang * m->hidden * 4,
                             hipMemcpyHostToDevice, m->stream));
    CHECK_HIP(hipMemcpyAsync(m->d_pos_pre, pp, (size_t)np * 4, hipMemcpyHostToDevice, m->stream));
    CHECK_HIP(hipMemcpyAsync(m->d_pos_suf, sp, (size_t)m->chunk * 4, hipMemcpyHostToDevice,
                             m->stream));
    CHECK_HIP(hipMemcpyAsync(m->d_x, in->noise, (size_t)m->chunk * m->max_action * 4,
                             hipMemcpyHostToDevice, m->stream));
    CHECK_HIP(hipStreamSynchronize(m->stream));
    free(lang);
    free(pp);
    free(sp);
    return 0;
}

/* [chunk][max_action] model-space actions -> robot units in place; padding columns zeroed. */
static void unnormalize_actions(const pi05_model *m, float *actions) {
    for (int r = 0; r < m->chunk; ++r) {
        float *row = actions + (size_t)r * m->max_action;
        for (int j = 0; j < m->max_action; ++j) {
            if (j >= m->real_action)
                row[j] = 0.f;
            else if (m->quantile_norm)
                row[j] = (row[j] + 1.f) * (m->action_q99[j] - m->action_q01[j]) * 0.5f +
                         m->action_q01[j];
            else
                row[j] = row[j] * (m->action_std[j] + m->norm_eps) + m->action_mean[j];
        }
    }
}

int pi05_model_predict(pi05_model *m, const vla_inputs_host *in, float *actions, vla_hip_stats *st) {
    const double t0 = vla_now_ms();
    if (in->n_views < 1 || in->n_views > m->max_views || in->side != m->side) {
        fprintf(stderr, "vla-hip(pi05): bad view count or image side\n");
        return -1;
    }
    if (upload_inputs(m, in))
        return -1;
    memset(st, 0, sizeof(*st));
    const int timed = m->opts.phase_timing;
    if (timed)
        CHECK_HIP(hipEventRecord(m->ev[0], m->stream));
    run_vision(m, in->n_views);
    if (timed)
        CHECK_HIP(hipEventRecord(m->ev[1], m->stream));
    run_prefix(m, in->n_views, in->n_tokens);
    if (timed)
        CHECK_HIP(hipEventRecord(m->ev[2], m->stream));
    m->prefix_views = in->n_views;
    m->prefix_tokens = in->n_tokens;
    run_denoise(m, in->n_views, in->n_tokens);
    if (timed)
        CHECK_HIP(hipEventRecord(m->ev[3], m->stream));
    CHECK_HIP(hipMemcpyAsync(actions, m->d_x, (size_t)m->chunk * m->max_action * 4,
                             hipMemcpyDeviceToHost, m->stream));
    CHECK_HIP(hipStreamSynchronize(m->stream));
    if (timed) {
        float a, b, c;
        CHECK_HIP(hipEventElapsedTime(&a, m->ev[0], m->ev[1]));
        CHECK_HIP(hipEventElapsedTime(&b, m->ev[1], m->ev[2]));
        CHECK_HIP(hipEventElapsedTime(&c, m->ev[2], m->ev[3]));
        st->ms_vision = a;
        st->ms_prefix = b;
        st->ms_denoise = c;
    }
    unnormalize_actions(m, actions);
    st->ms_total = vla_now_ms() - t0;
    return 0;
}

int pi05_model_predict_reuse(pi05_model *m, const float *noise, int n_noise, float *actions,
                             vla_hip_stats *st) {
    const double t0 = vla_now_ms();
    if (!m->prefix_views) {
        fprintf(stderr, "vla-hip(pi05): no prefix to reuse before the first predict\n");
        return -1;
    }
    if (n_noise < m->chunk * m->max_action) {
        fprintf(stderr, "vla-hip(pi05): noise size mismatch (need >= %d, got %d)\n",
                m->chunk * m->max_action, n_noise);
        return -1;
    }
    memset(st, 0, sizeof(*st));
    const int timed = m->opts.phase_timing;
    CHECK_HIP(hipMemcpyAsync(m->d_x, noise, (size_t)m->chunk * m->max_action * 4,
                             hipMemcpyHostToDevice, m->stream));
    if (timed)
        CHECK_HIP(hipEventRecord(m->ev[2], m->stream));
    /* the suffix K/V rows start at the prefix length, so the prefix rows stay intact */
    run_denoise(m, m->prefix_views, m->prefix_tokens);
    if (timed)
        CHECK_HIP(hipEventRecord(m->ev[3], m->stream));
    CHECK_HIP(hipMemcpyAsync(actions, m->d_x, (size_t)m->chunk * m->max_action * 4,
                             hipMemcpyDeviceToHost, m->stream));
    CHECK_HIP(hipStreamSynchronize(m->stream));
    if (timed) {
        float c;
        CHECK_HIP(hipEventElapsedTime(&c, m->ev[2], m->ev[3]));
        st->ms_denoise = c;
    }
    unnormalize_actions(m, actions);
    st->ms_total = vla_now_ms() - t0;
    return 0;
}

int pi05_model_state_quantiles(const pi05_model *m, float *q01, float *q99, int cap) {
    const int n = m->n_state_q < cap ? m->n_state_q : cap;
    if (n > 0) {
        memcpy(q01, m->state_q01, (size_t)n * 4);
        memcpy(q99, m->state_q99, (size_t)n * 4);
    }
    return m->n_state_q;
}

void pi05_model_free(pi05_model *m) {
    if (!m)
        return;
    hipblasDestroy(m->blas);
    for (int i = 0; i < 4; ++i)
        hipEventDestroy(m->ev[i]);
    hipStreamDestroy(m->stream);
    gguf_close(&m->g);
    free(m->ada_mod);
    free(m->action_mean);
    free(m->action_std);
    free(m->action_q01);
    free(m->action_q99);
    free(m->state_q01);
    free(m->state_q99);
    free(m->vit);
    free(m->pl);
    free(m->ex);
    free(m->d_pk);
    free(m->d_pv);
    free(m);
}
