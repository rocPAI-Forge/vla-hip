/*
 * SmolVLA forward on HIP: SigLIP tower -> pixel shuffle -> 32-layer VLM prefix
 * (K/V kept resident) -> 10 Euler steps of the 32-layer action expert.
 *
 * The numeric contract follows vla.cpp's CPU path: BF16 weights multiply BF16
 * activations (rounded to nearest even) with f32 accumulation, F32 weights take
 * an f32 GEMM, and norms, RoPE, softmax and the residual stream stay f32.
 */
#include "smolvla_internal.h"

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
            fprintf(stderr, "vla-hip: %s:%d %s: %s\n", __FILE__, __LINE__, #x,        \
                    hipGetErrorString(e_));                                            \
            exit(3);                                                                   \
        }                                                                              \
    } while (0)

#define CHECK_BLAS(x)                                                                  \
    do {                                                                               \
        hipblasStatus_t e_ = (x);                                                      \
        if (e_ != HIPBLAS_STATUS_SUCCESS) {                                            \
            fprintf(stderr, "vla-hip: %s:%d %s: hipblas status %d\n", __FILE__,       \
                    __LINE__, #x, (int)e_);                                            \
            exit(3);                                                                   \
        }                                                                              \
    } while (0)

#define HDIM 64

typedef struct {
    uint16_t *wqkv, *wo, *wgu, *wdown; /* bf16 [out][in] */
    /* expert with VLA_HIP_EXPERT_I8: the w* buffers hold vk_quant_pack_i8 bytes */
    float *sqkv, *so, *sgu, *sdown;
    float *ln_in, *ln_post;
    float *wk_x, *wv_x;                /* expert cross layers: f32 [kv][kv] */
    int self_attn;
} lm_layer;

typedef struct {
    uint16_t *wqkv, *wo, *wfc1, *wfc2;
    float *bqkv, *bo, *bfc1, *bfc2;
    float *ln1w, *ln1b, *ln2w, *ln2b;
} vit_layer;

struct smol_model {
    vla_hip_opts opts;
    gguf_file g;
    hipStream_t stream;
    hipblasHandle_t blas;
    int use_blas; /* VLA_HIP_BLAS=1: hipBLAS GEMMs and the f32 reference attention */
    int attn_f32; /* VLA_HIP_ATTN_F32=1: f32 reference attention only */
    int packed; /* LM, expert and mm_fc bf16 weights are fragment-major (vk_pack_bf16) */
    int vit_packed; /* so are the ViT layers' (vk_gemm_packed_wide), unless attn_f32 */
    int expert_i8; /* VLA_HIP_EXPERT_I8=1: expert weights int8 per-row (vk_quant_pack_i8) */
    /*
     * Expert GEMM epilogues (packed, chunk <= 64): gate / up interleaved by 8
     * with the SwiGLU in the GEMM (vk_gemm_packed_swiglu), q / k rows in
     * vk_rope_rows order with RoPE and the K/V stores in the GEMM
     * (vk_gemm_packed_rope).
     */
    int fused;

    /* config */
    int hidden, inter, n_q, n_kv, n_layers, vocab;
    int ex_h, ex_inter, chunk, steps, max_state, max_action, real_state, real_action;
    int self_every, n_lang;
    float norm_eps, rms_eps, rope_base;
    double min_period, max_period;
    int vit_h, vit_layers, vit_heads, vit_inter, side, patch, shuffle, n_img_tok;
    float vit_eps;
    int grid, n_patch;
    int max_views;

    /* weights */
    vit_layer *vit;
    float *patch_w, *patch_b, *pos, *post_lnw, *post_lnb;
    uint16_t *mm_fc;
    lm_layer *vlm, *ex;
    float *ex_norm;
    float *w_state, *b_state, *w_ain, *b_ain, *w_at1, *b_at1, *w_at2, *b_at2, *w_aout, *b_aout;
    float *state_mean, *state_std, *action_mean, *action_std;
    const uint16_t *tok_emb; /* host mmap, [vocab][hidden] bf16 */

    /*
     * Action-time MLP input per step, [steps][chunk][2 * ex_h]: the action
     * embedding (written each step) then the step's time embedding (set at load).
     */
    float *at_steps;

    /* activations */
    uint8_t *d_rgb;
    float *d_rgbf;                /* views passed as float RGB */
    int *d_pxf32, h_pxf32[VLA_MAX_VIEWS]; /* per view: 1 when d_rgbf holds it */
    float *d_chw, *d_cols, *d_hv, *d_big, *d_scores, *d_img_emb;
    uint16_t *d_vb, *d_shuf;
    float *d_hpre, *d_qkv, *d_q, *d_gu, *d_tmpk, *d_tmpv;
    uint16_t *d_xb, *d_attn;
    float **d_kfull, **d_vfull;  /* even expert layers: [n_prefix + chunk][kv] */
    float **d_krep, **d_vrep;    /* odd expert layers: [n_prefix][kv] */
    uint16_t **d_k16, **d_v16;   /* fp16 copies of kfull / krep per layer */
    uint16_t *d_tmpk16, *d_tmpv16;
    float *d_lang, *d_state;
    float *d_mask_pre, *d_mask_full, *d_mask_pfx;
    int32_t *d_pos_pre, *d_pos_full, *d_pos_reb;
    float *d_x, *d_h, *d_hn, *d_vt, *d_mlp1;
    uint16_t *d_exb, *d_ex_attn, *d_exm; /* d_exm: fused SwiGLU output [chunk][ex_inter] */
    float *d_ex_qkv, *d_ex_q, *d_ex_gu;

    /* graph cache, keyed by view count */
    hipGraphExec_t graph[VLA_MAX_VIEWS + 1];
    hipEvent_t ev[4];
};

/* ---------------------------------------------------------------------------- */

/* Tail slack covers the WMMA GEMM reading a partial last row tile. */
#define DM_SLACK ((size_t)512 << 10)

static void *dmalloc(size_t n) {
    void *p = NULL;
    CHECK_HIP(hipMalloc(&p, n + DM_SLACK));
    /* hipMemset is async on the null stream, which our non-blocking stream does not wait on */
    CHECK_HIP(hipMemset(p, 0, n + DM_SLACK));
    CHECK_HIP(hipDeviceSynchronize());
    return p;
}

static const gguf_tensor *need_t(smol_model *m, const char *name) {
    const gguf_tensor *t = gguf_find(&m->g, name);
    if (!t) {
        fprintf(stderr, "vla-hip: missing tensor %s\n", name);
        exit(2);
    }
    return t;
}

static float *up_f32(smol_model *m, const char *name, int64_t expect) {
    const gguf_tensor *t = need_t(m, name);
    const int64_t n = gguf_nelem(t);
    if (expect && n != expect) {
        fprintf(stderr, "vla-hip: %s has %lld elements, expected %lld\n", name, (long long)n,
                (long long)expect);
        exit(2);
    }
    float *h = malloc((size_t)n * 4);
    if (gguf_read_f32(t, h))
        exit(2);
    float *d = dmalloc((size_t)n * 4);
    CHECK_HIP(hipMemcpy(d, h, (size_t)n * 4, hipMemcpyHostToDevice));
    free(h);
    return d;
}

static float *host_f32(smol_model *m, const char *name, int64_t expect) {
    const gguf_tensor *t = need_t(m, name);
    if (gguf_nelem(t) != expect) {
        fprintf(stderr, "vla-hip: %s size mismatch\n", name);
        exit(2);
    }
    float *h = malloc((size_t)expect * 4);
    if (gguf_read_f32(t, h))
        exit(2);
    return h;
}

/* Concatenates bf16 [out_i][in] matrices along out into one device matrix. */
static uint16_t *up_bf16_cat(smol_model *m, const char **names, int n, int64_t in) {
    int64_t rows = 0;
    for (int i = 0; i < n; ++i) {
        const gguf_tensor *t = need_t(m, names[i]);
        if (t->type != GGUF_T_BF16 || t->ne[0] != in) {
            fprintf(stderr, "vla-hip: %s: expected bf16 with %lld inputs\n", names[i],
                    (long long)in);
            exit(2);
        }
        rows += t->ne[1];
    }
    uint16_t *d = dmalloc((size_t)(rows * in) * 2);
    int64_t off = 0;
    for (int i = 0; i < n; ++i) {
        const gguf_tensor *t = need_t(m, names[i]);
        CHECK_HIP(hipMemcpy(d + off, t->data, t->nbytes, hipMemcpyHostToDevice));
        off += t->ne[1] * in;
    }
    return d;
}

static uint16_t *up_bf16(smol_model *m, const char *name, int64_t in) {
    const char *names[1] = { name };
    return up_bf16_cat(m, names, 1, in);
}

/* up_bf16_cat with the first rope_rows rows (q / k heads) in vk_rope_rows order. */
static uint16_t *up_bf16_cat_rope(smol_model *m, const char **names, int n, int64_t in,
                                  int rope_rows) {
    int64_t rows = 0;
    for (int i = 0; i < n; ++i)
        rows += need_t(m, names[i])->ne[1];
    uint16_t *cat = malloc((size_t)(rows * in) * 2), *h = malloc((size_t)(rows * in) * 2);
    int64_t off = 0;
    for (int i = 0; i < n; ++i) {
        const gguf_tensor *t = need_t(m, names[i]);
        if (t->type != GGUF_T_BF16 || t->ne[0] != in) {
            fprintf(stderr, "vla-hip: %s: expected bf16 with %lld inputs\n", names[i],
                    (long long)in);
            exit(2);
        }
        memcpy(cat + off, t->data, t->nbytes);
        off += t->ne[1] * in;
    }
    for (int64_t r = 0; r < rows; ++r) {
        const int64_t src = r < rope_rows ? vk_rope_rows((int)r) : r;
        memcpy(h + (size_t)(r * in), cat + (size_t)(src * in), (size_t)in * 2);
    }
    uint16_t *d = dmalloc((size_t)(rows * in) * 2);
    CHECK_HIP(hipMemcpy(d, h, (size_t)(rows * in) * 2, hipMemcpyHostToDevice));
    free(cat);
    free(h);
    return d;
}

/* bf16 gate and up [inter][in] as one [2 * inter][in] matrix, rows interleaved by 8. */
static uint16_t *up_bf16_il8(smol_model *m, const char *gate, const char *up, int64_t in) {
    const gguf_tensor *tg = need_t(m, gate), *tu = need_t(m, up);
    const int64_t inter = tg->ne[1];
    if (tg->type != GGUF_T_BF16 || tu->type != GGUF_T_BF16 || tg->ne[0] != in || tu->ne[0] != in ||
        tu->ne[1] != inter || inter % 8) {
        fprintf(stderr, "vla-hip: %s / %s: expected matching bf16 [%lld][8k]\n", gate, up,
                (long long)in);
        exit(2);
    }
    const uint16_t *g = tg->data, *u = tu->data;
    uint16_t *h = malloc((size_t)(2 * inter * in) * 2);
    for (int64_t t = 0; t < inter / 8; ++t) {
        memcpy(h + (size_t)(16 * t) * in, g + (size_t)(8 * t) * in, (size_t)(8 * in) * 2);
        memcpy(h + (size_t)(16 * t + 8) * in, u + (size_t)(8 * t) * in, (size_t)(8 * in) * 2);
    }
    uint16_t *d = dmalloc((size_t)(2 * inter * in) * 2);
    CHECK_HIP(hipMemcpy(d, h, (size_t)(2 * inter * in) * 2, hipMemcpyHostToDevice));
    free(h);
    return d;
}

/* Replaces a device bf16 [N][K] matrix with its fragment-major packing. */
static uint16_t *pack_bf16(smol_model *m, uint16_t *W, int N, int K) {
    uint16_t *P = dmalloc((size_t)N * K * 2);
    if (vk_pack_bf16(W, P, N, K, m->stream)) {
        fprintf(stderr, "vla-hip: cannot pack %dx%d weight\n", N, K);
        exit(2);
    }
    CHECK_HIP(hipStreamSynchronize(m->stream));
    CHECK_HIP(hipFree(W));
    return P;
}

/* Replaces a device bf16 [N][K] matrix with packed int8 + per-row scales. */
static uint16_t *pack_i8(smol_model *m, uint16_t *W, int N, int K, float **scale) {
    uint8_t *P = dmalloc((size_t)N * K);
    *scale = dmalloc((size_t)N * 4);
    if (vk_quant_pack_i8(W, P, *scale, N, K, m->stream)) {
        fprintf(stderr, "vla-hip: cannot quantize %dx%d expert weight\n", N, K);
        exit(2);
    }
    CHECK_HIP(hipStreamSynchronize(m->stream));
    CHECK_HIP(hipFree(W));
    return (uint16_t *)P;
}

/* Concatenates f32 vectors (biases) into one device vector. */
static float *up_f32_cat(smol_model *m, const char **names, int n) {
    int64_t total = 0;
    for (int i = 0; i < n; ++i)
        total += gguf_nelem(need_t(m, names[i]));
    float *h = malloc((size_t)total * 4);
    int64_t off = 0;
    for (int i = 0; i < n; ++i) {
        const gguf_tensor *t = need_t(m, names[i]);
        gguf_read_f32(t, h + off);
        off += gguf_nelem(t);
    }
    float *d = dmalloc((size_t)total * 4);
    CHECK_HIP(hipMemcpy(d, h, (size_t)total * 4, hipMemcpyHostToDevice));
    free(h);
    return d;
}

/* ---------------------------------------------------------------------------- */

/* Y[T][out] (+)= X[T][in] . W^T, W bf16 [out][in], X bf16 at row stride ldx. */
static void gemm_bf16(smol_model *m, const uint16_t *W, const uint16_t *X, int ldx, float *Y,
                      int ldy, int out, int in, int T, float beta) {
    if (!m->use_blas && !vk_gemm_bf16(W, X, ldx, Y, ldy, out, in, T, beta, m->stream))
        return;
    const float alpha = 1.0f;
    CHECK_BLAS(hipblasGemmEx(m->blas, HIPBLAS_OP_T, HIPBLAS_OP_N, out, T, in, &alpha, W,
                             HIP_R_16BF, in, X, HIP_R_16BF, ldx, &beta, Y, HIP_R_32F, ldy,
                             HIPBLAS_COMPUTE_32F, HIPBLAS_GEMM_DEFAULT));
}

/*
 * GEMM on a weight that pack_bf16 (LM, expert, mm_fc) or pack_i8 (expert,
 * scale != NULL) may have repacked. Rows go in chunks of 128: on gfx1151 two
 * 128-row passes (the second re-reading the weight from the last-level cache)
 * beat one 192-row pass.
 */
static void gemm_pk(smol_model *m, const uint16_t *W, const float *scale, const uint16_t *X,
                    int ldx, float *Y, int ldy, int out, int in, int T, float beta) {
    if (!m->packed) {
        gemm_bf16(m, W, X, ldx, Y, ldy, out, in, T, beta);
        return;
    }
    static int pmid = -1;
    if (pmid < 0) {
        const char *e = getenv("VLA_HIP_SMOL_PMID");
        pmid = e ? atoi(e) != 0 : 1;
    }
    for (int r = 0; r < T; r += 128) {
        const int t = T - r < 128 ? T - r : 128;
        const uint16_t *x = X + (size_t)r * ldx;
        float *y = Y + (size_t)r * ldy;
        /* vk_gemm_bf16_packed_mid must keep vk_gemm_bf16_packed's summation: either may run */
        if (!scale && pmid && t > 64 &&
            !vk_gemm_bf16_packed_mid(W, x, ldx, y, ldy, out, in, t, beta, m->stream))
            continue;
        if (scale ? vk_gemm_i8_packed((const uint8_t *)W, scale, x, ldx, y, ldy, out, in, t, beta,
                                      m->stream)
                  : vk_gemm_bf16_packed(W, x, ldx, y, ldy, out, in, t, beta, m->stream)) {
            fprintf(stderr, "vla-hip: packed GEMM %dx%d (T=%d) unsupported\n", out, in, t);
            exit(3);
        }
    }
}

/* Same with f32 W [out][in] and f32 X. */
static void gemm_f32(smol_model *m, const float *W, const float *X, int ldx, float *Y, int ldy,
                     int out, int in, int T, float beta) {
    if (!m->use_blas && !vk_gemm_f32(W, X, ldx, Y, ldy, out, in, T, beta, m->stream))
        return;
    const float alpha = 1.0f;
    CHECK_BLAS(hipblasSgemm(m->blas, HIPBLAS_OP_T, HIPBLAS_OP_N, out, T, in, &alpha, W, in, X,
                            ldx, &beta, Y, ldy));
}

/* gemm_f32 (beta 0) then vk_bias / vk_bias_silu, in one kernel when vk_gemm_f32_epi takes it. */
static void gemm_f32_bias(smol_model *m, const float *W, const float *X, int ldx, float *Y, int ldy,
                          int out, int in, int T, const float *b, int silu) {
    if (!m->use_blas && !vk_gemm_f32_epi(W, X, ldx, Y, ldy, out, in, T, b,
                                         silu ? VK_F32_BIAS_SILU : VK_F32_BIAS, 0.f, m->stream))
        return;
    gemm_f32(m, W, X, ldx, Y, ldy, out, in, T, 0.f);
    if (silu)
        vk_bias_silu(Y, b, T, out, ldy, m->stream);
    else
        vk_bias(Y, b, T, out, ldy, m->stream);
}

/* LM attention: fp16 K/V cache on WMMA targets, f32 K/V otherwise. */
static void attention(smol_model *m, const float *q, int q_ld, const float *k, const float *v,
                      const uint16_t *k16, const uint16_t *v16, int kv_ld, const float *mask,
                      uint16_t *out, int out_ld, int T, int S, int Hq, int Hkv, float scale) {
    if (!m->attn_f32 && !vk_attn_kv16(q, q_ld, k16, v16, kv_ld, mask, out, out_ld, T, S, Hq, Hkv,
                                      scale, m->stream))
        return;
    vk_attention_bf16out(q, q_ld, k, kv_ld, v, kv_ld, mask, out, out_ld, T, S, Hq, Hkv, scale,
                         m->stream);
}

static int n_prefix_of(const smol_model *m, int n_views) {
    return n_views * m->n_img_tok + m->n_lang + 1;
}

/* ---------------------------------------------------------------------------- */

static void load_config(smol_model *m) {
    gguf_file *g = &m->g;
    m->hidden      = (int)gguf_u(g, "smolvla.hidden", 0);
    m->inter       = (int)gguf_u(g, "smolvla.intermediate", 0);
    m->n_q         = (int)gguf_u(g, "smolvla.n_q_heads", 0);
    m->n_kv        = (int)gguf_u(g, "smolvla.n_kv_heads", 0);
    m->n_layers    = (int)gguf_u(g, "smolvla.n_layers", 0);
    m->vocab       = (int)gguf_u(g, "smolvla.vocab_size", 0);
    m->ex_h        = (int)gguf_u(g, "smolvla.expert_h", 0);
    m->ex_inter    = (int)gguf_u(g, "smolvla.expert_inter", 0);
    m->chunk       = (int)gguf_u(g, "smolvla.chunk_size", 0);
    m->steps       = (int)gguf_u(g, "smolvla.num_steps", 0);
    m->max_state   = (int)gguf_u(g, "smolvla.max_state_dim", 0);
    m->max_action  = (int)gguf_u(g, "smolvla.max_action_dim", 0);
    m->real_state  = (int)gguf_u(g, "smolvla.real_state_dim", 0);
    m->real_action = (int)gguf_u(g, "smolvla.real_action_dim", 0);
    m->self_every  = (int)gguf_u(g, "smolvla.self_attn_every_n_layers", 0);
    m->n_lang      = (int)gguf_u(g, "smolvla.tokenizer_max_length", 0);
    m->min_period  = gguf_f(g, "smolvla.min_period", 4e-3);
    m->max_period  = gguf_f(g, "smolvla.max_period", 4.0);
    m->norm_eps    = (float)gguf_f(g, "smolvla.norm_eps", 1e-8);
    m->rms_eps     = 1e-5f;
    m->rope_base   = 10000.f;
    m->vit_h       = (int)gguf_u(g, "smolvla.vit_hidden", 768);
    m->vit_layers  = (int)gguf_u(g, "smolvla.vit_layers", 12);
    m->vit_heads   = (int)gguf_u(g, "smolvla.vit_heads", 12);
    m->vit_inter   = (int)gguf_u(g, "smolvla.vit_inter", 3072);
    m->side        = (int)gguf_u(g, "smolvla.image_size", 512);
    m->patch       = (int)gguf_u(g, "smolvla.patch_size", 16);
    m->shuffle     = (int)gguf_u(g, "smolvla.vit_pixel_shuffle", 4);
    m->n_img_tok   = (int)gguf_u(g, "smolvla.n_img_tokens", 64);
    m->vit_eps     = (float)gguf_f(g, "smolvla.vit_ln_eps", 1e-6);
    m->grid        = m->side / m->patch;
    m->n_patch     = m->grid * m->grid;
    if (!m->hidden || !m->n_layers || m->n_q * HDIM != m->hidden || m->n_q % m->n_kv ||
        m->vit_h / m->vit_heads != HDIM || (m->grid / m->shuffle) * (m->grid / m->shuffle) != m->n_img_tok) {
        fprintf(stderr, "vla-hip: unsupported SmolVLA geometry\n");
        exit(2);
    }
}

static void load_weights(smol_model *m) {
    char a[160], b[160], c[160];
    const int H = m->vit_h, kv = m->n_kv * HDIM;
    m->fused = m->packed && m->chunk <= 64 && m->ex_inter % 8 == 0;
    m->vit_packed = m->packed && !m->attn_f32 && H % 128 == 0 && m->vit_inter % 128 == 0;

    m->vit = calloc((size_t)m->vit_layers, sizeof(vit_layer));
    for (int i = 0; i < m->vit_layers; ++i) {
        vit_layer *L = &m->vit[i];
        snprintf(a, sizeof a, "vit.blk.%d.attn_q.weight", i);
        snprintf(b, sizeof b, "vit.blk.%d.attn_k.weight", i);
        snprintf(c, sizeof c, "vit.blk.%d.attn_v.weight", i);
        const char *qkv[3] = { a, b, c };
        L->wqkv = up_bf16_cat(m, qkv, 3, H);
        snprintf(a, sizeof a, "vit.blk.%d.attn_q.bias", i);
        snprintf(b, sizeof b, "vit.blk.%d.attn_k.bias", i);
        snprintf(c, sizeof c, "vit.blk.%d.attn_v.bias", i);
        L->bqkv = up_f32_cat(m, qkv, 3);
        snprintf(a, sizeof a, "vit.blk.%d.attn_o.weight", i); L->wo = up_bf16(m, a, H);
        snprintf(a, sizeof a, "vit.blk.%d.attn_o.bias", i);   L->bo = up_f32(m, a, H);
        snprintf(a, sizeof a, "vit.blk.%d.fc1.weight", i);    L->wfc1 = up_bf16(m, a, H);
        snprintf(a, sizeof a, "vit.blk.%d.fc1.bias", i);      L->bfc1 = up_f32(m, a, m->vit_inter);
        snprintf(a, sizeof a, "vit.blk.%d.fc2.weight", i);    L->wfc2 = up_bf16(m, a, m->vit_inter);
        snprintf(a, sizeof a, "vit.blk.%d.fc2.bias", i);      L->bfc2 = up_f32(m, a, H);
        snprintf(a, sizeof a, "vit.blk.%d.ln1.weight", i);    L->ln1w = up_f32(m, a, H);
        snprintf(a, sizeof a, "vit.blk.%d.ln1.bias", i);      L->ln1b = up_f32(m, a, H);
        snprintf(a, sizeof a, "vit.blk.%d.ln2.weight", i);    L->ln2w = up_f32(m, a, H);
        snprintf(a, sizeof a, "vit.blk.%d.ln2.bias", i);      L->ln2b = up_f32(m, a, H);
        if (m->vit_packed) {
            L->wqkv = pack_bf16(m, L->wqkv, 3 * H, H);
            L->wo   = pack_bf16(m, L->wo, H, H);
            L->wfc1 = pack_bf16(m, L->wfc1, m->vit_inter, H);
            L->wfc2 = pack_bf16(m, L->wfc2, H, m->vit_inter);
        }
    }
    m->patch_w  = up_f32(m, "vit.patch_embd.weight", (int64_t)H * 3 * m->patch * m->patch);
    m->patch_b  = up_f32(m, "vit.patch_embd.bias", H);
    m->pos      = up_f32(m, "vit.pos_embd", (int64_t)H * m->n_patch);
    m->post_lnw = up_f32(m, "vit.post_ln.weight", H);
    m->post_lnb = up_f32(m, "vit.post_ln.bias", H);
    m->mm_fc    = up_bf16(m, "mm.fc.weight", (int64_t)H * m->shuffle * m->shuffle);
    if (m->packed)
        m->mm_fc = pack_bf16(m, m->mm_fc, m->hidden, H * m->shuffle * m->shuffle);

    m->vlm = calloc((size_t)m->n_layers, sizeof(lm_layer));
    m->ex  = calloc((size_t)m->n_layers, sizeof(lm_layer));
    for (int i = 0; i < m->n_layers; ++i) {
        lm_layer *L = &m->vlm[i];
        snprintf(a, sizeof a, "vlm.blk.%d.attn_q.weight", i);
        snprintf(b, sizeof b, "vlm.blk.%d.attn_k.weight", i);
        snprintf(c, sizeof c, "vlm.blk.%d.attn_v.weight", i);
        const char *qkv[3] = { a, b, c };
        L->wqkv = up_bf16_cat(m, qkv, 3, m->hidden);
        snprintf(a, sizeof a, "vlm.blk.%d.attn_o.weight", i);   L->wo = up_bf16(m, a, m->hidden);
        snprintf(a, sizeof a, "vlm.blk.%d.ffn_gate.weight", i);
        snprintf(b, sizeof b, "vlm.blk.%d.ffn_up.weight", i);
        const char *gu[2] = { a, b };
        L->wgu = up_bf16_cat(m, gu, 2, m->hidden);
        snprintf(a, sizeof a, "vlm.blk.%d.ffn_down.weight", i); L->wdown = up_bf16(m, a, m->inter);
        snprintf(a, sizeof a, "vlm.blk.%d.attn_norm.weight", i); L->ln_in = up_f32(m, a, m->hidden);
        snprintf(a, sizeof a, "vlm.blk.%d.ffn_norm.weight", i);  L->ln_post = up_f32(m, a, m->hidden);
        if (m->packed) {
            L->wqkv  = pack_bf16(m, L->wqkv, m->hidden + 2 * kv, m->hidden);
            L->wo    = pack_bf16(m, L->wo, m->hidden, m->hidden);
            L->wgu   = pack_bf16(m, L->wgu, 2 * m->inter, m->hidden);
            L->wdown = pack_bf16(m, L->wdown, m->hidden, m->inter);
        }

        lm_layer *E = &m->ex[i];
        E->self_attn = m->self_every > 0 && i % m->self_every == 0;
        if (E->self_attn) {
            snprintf(a, sizeof a, "aex.blk.%d.attn_q.weight", i);
            snprintf(b, sizeof b, "aex.blk.%d.attn_k.weight", i);
            snprintf(c, sizeof c, "aex.blk.%d.attn_v.weight", i);
            const char *eqkv[3] = { a, b, c };
            E->wqkv = m->fused ? up_bf16_cat_rope(m, eqkv, 3, m->ex_h, m->hidden + kv)
                               : up_bf16_cat(m, eqkv, 3, m->ex_h);
        } else {
            snprintf(a, sizeof a, "aex.blk.%d.attn_q.weight", i);
            const char *eq[1] = { a };
            E->wqkv = m->fused ? up_bf16_cat_rope(m, eq, 1, m->ex_h, m->hidden)
                               : up_bf16(m, a, m->ex_h);
            snprintf(a, sizeof a, "aex.blk.%d.attn_k.weight", i); E->wk_x = up_f32(m, a, (int64_t)kv * kv);
            snprintf(a, sizeof a, "aex.blk.%d.attn_v.weight", i); E->wv_x = up_f32(m, a, (int64_t)kv * kv);
        }
        snprintf(a, sizeof a, "aex.blk.%d.attn_o.weight", i);   E->wo = up_bf16(m, a, m->hidden);
        snprintf(a, sizeof a, "aex.blk.%d.ffn_gate.weight", i);
        snprintf(b, sizeof b, "aex.blk.%d.ffn_up.weight", i);
        const char *egu[2] = { a, b };
        E->wgu = m->fused ? up_bf16_il8(m, a, b, m->ex_h) : up_bf16_cat(m, egu, 2, m->ex_h);
        snprintf(a, sizeof a, "aex.blk.%d.ffn_down.weight", i); E->wdown = up_bf16(m, a, m->ex_inter);
        snprintf(a, sizeof a, "aex.blk.%d.attn_norm.weight", i); E->ln_in = up_f32(m, a, m->ex_h);
        snprintf(a, sizeof a, "aex.blk.%d.ffn_norm.weight", i);  E->ln_post = up_f32(m, a, m->ex_h);
        const int qrows = E->self_attn ? m->hidden + 2 * kv : m->hidden;
        if (m->expert_i8) {
            E->wqkv  = pack_i8(m, E->wqkv, qrows, m->ex_h, &E->sqkv);
            E->wo    = pack_i8(m, E->wo, m->ex_h, m->hidden, &E->so);
            E->wgu   = pack_i8(m, E->wgu, 2 * m->ex_inter, m->ex_h, &E->sgu);
            E->wdown = pack_i8(m, E->wdown, m->ex_h, m->ex_inter, &E->sdown);
        } else if (m->packed) {
            E->wqkv  = pack_bf16(m, E->wqkv, qrows, m->ex_h);
            E->wo    = pack_bf16(m, E->wo, m->ex_h, m->hidden);
            E->wgu   = pack_bf16(m, E->wgu, 2 * m->ex_inter, m->ex_h);
            E->wdown = pack_bf16(m, E->wdown, m->ex_h, m->ex_inter);
        }
    }
    m->ex_norm = up_f32(m, "aex.output_norm.weight", m->ex_h);
    m->w_state = up_f32(m, "state_proj.weight", (int64_t)m->max_state * m->hidden);
    m->b_state = up_f32(m, "state_proj.bias", m->hidden);
    m->w_ain   = up_f32(m, "action_in_proj.weight", (int64_t)m->max_action * m->ex_h);
    m->b_ain   = up_f32(m, "action_in_proj.bias", m->ex_h);
    m->w_at1   = up_f32(m, "action_time_mlp_in.weight", (int64_t)2 * m->ex_h * m->ex_h);
    m->b_at1   = up_f32(m, "action_time_mlp_in.bias", m->ex_h);
    m->w_at2   = up_f32(m, "action_time_mlp_out.weight", (int64_t)m->ex_h * m->ex_h);
    m->b_at2   = up_f32(m, "action_time_mlp_out.bias", m->ex_h);
    m->w_aout  = up_f32(m, "action_out_proj.weight", (int64_t)m->ex_h * m->max_action);
    m->b_aout  = up_f32(m, "action_out_proj.bias", m->max_action);
    m->state_mean  = host_f32(m, "state_mean", m->real_state);
    m->state_std   = host_f32(m, "state_std", m->real_state);
    m->action_mean = host_f32(m, "action_mean", m->real_action);
    m->action_std  = host_f32(m, "action_std", m->real_action);

    const gguf_tensor *te = need_t(m, "token_embd.weight");
    if (te->type != GGUF_T_BF16 || te->ne[0] != m->hidden) {
        fprintf(stderr, "vla-hip: token_embd.weight must be bf16 [hidden, vocab]\n");
        exit(2);
    }
    m->vocab   = (int)te->ne[1];
    m->tok_emb = te->data;

    /* Same sinusoid as vla.cpp's sinusoidal_time_emb, in the second half of every chunk row. */
    const int E = m->ex_h, half = E / 2;
    const size_t tile = (size_t)m->chunk * 2 * E;
    float *tt = calloc(tile * m->steps, sizeof(float));
    const float dt = -1.f / (float)m->steps;
    for (int s = 0; s < m->steps; ++s) {
        const double time = 1.0 + (double)s * (double)dt;
        float *row = tt + (size_t)s * tile + E;
        for (int i = 0; i < half; ++i) {
            const double frac = half == 1 ? 0.0 : (double)i / (double)(half - 1);
            const double period = m->min_period * pow(m->max_period / m->min_period, frac);
            const double ang = (2.0 * M_PI / period) * time;
            row[i]        = (float)sin(ang);
            row[half + i] = (float)cos(ang);
        }
        for (int t = 1; t < m->chunk; ++t)
            memcpy(row + (size_t)t * 2 * E, row, (size_t)E * sizeof(float));
    }
    m->at_steps = dmalloc(tile * m->steps * sizeof(float));
    CHECK_HIP(hipMemcpy(m->at_steps, tt, tile * m->steps * sizeof(float), hipMemcpyHostToDevice));
    free(tt);
}

static void alloc_activations(smol_model *m) {
    const int V = m->max_views, H = m->vit_h;
    const size_t rows = (size_t)V * m->n_patch;
    const int c4 = H * m->shuffle * m->shuffle;
    const int kv = m->n_kv * HDIM;
    const int np = n_prefix_of(m, V), nf = np + m->chunk;
    const int qkv_w = m->hidden + 2 * kv;

    m->d_rgb     = dmalloc((size_t)V * m->side * m->side * 3);
    m->d_rgbf    = dmalloc((size_t)V * m->side * m->side * 3 * 4);
    m->d_pxf32   = dmalloc(VLA_MAX_VIEWS * sizeof(int));
    m->d_chw     = dmalloc((size_t)V * 3 * m->side * m->side * 4);
    m->d_cols    = dmalloc(rows * 3 * m->patch * m->patch * 4);
    m->d_hv      = dmalloc(rows * H * 4);
    m->d_big     = dmalloc(rows * (size_t)(m->vit_inter > 3 * H ? m->vit_inter : 3 * H) * 4);
    m->d_vb      = dmalloc(rows * (size_t)m->vit_inter * 2);
    m->d_scores  = dmalloc((size_t)m->vit_heads * m->n_patch * m->n_patch * 4);
    m->d_shuf    = dmalloc((size_t)V * m->n_img_tok * c4 * 2);
    m->d_img_emb = dmalloc((size_t)V * m->n_img_tok * m->hidden * 4);

    m->d_hpre = dmalloc((size_t)np * m->hidden * 4);
    m->d_qkv  = dmalloc((size_t)np * qkv_w * 4);
    m->d_q    = dmalloc((size_t)np * m->hidden * 4);
    m->d_gu   = dmalloc((size_t)np * 2 * m->inter * 4);
    m->d_xb   = dmalloc((size_t)np * m->inter * 2);
    m->d_attn = dmalloc((size_t)np * m->hidden * 2);
    m->d_tmpk = dmalloc((size_t)np * kv * 4);
    m->d_tmpv = dmalloc((size_t)np * kv * 4);
    m->d_kfull = calloc((size_t)m->n_layers, sizeof(float *));
    m->d_vfull = calloc((size_t)m->n_layers, sizeof(float *));
    m->d_krep  = calloc((size_t)m->n_layers, sizeof(float *));
    m->d_vrep  = calloc((size_t)m->n_layers, sizeof(float *));
    m->d_k16   = calloc((size_t)m->n_layers, sizeof(uint16_t *));
    m->d_v16   = calloc((size_t)m->n_layers, sizeof(uint16_t *));
    m->d_tmpk16 = dmalloc((size_t)np * kv * 2);
    m->d_tmpv16 = dmalloc((size_t)np * kv * 2);
    for (int i = 0; i < m->n_layers; ++i) {
        if (m->ex[i].self_attn) {
            m->d_kfull[i] = dmalloc((size_t)nf * kv * 4);
            m->d_vfull[i] = dmalloc((size_t)nf * kv * 4);
            m->d_k16[i] = dmalloc((size_t)nf * kv * 2);
            m->d_v16[i] = dmalloc((size_t)nf * kv * 2);
        } else {
            m->d_krep[i] = dmalloc((size_t)np * kv * 4);
            m->d_vrep[i] = dmalloc((size_t)np * kv * 4);
            m->d_k16[i] = dmalloc((size_t)np * kv * 2);
            m->d_v16[i] = dmalloc((size_t)np * kv * 2);
        }
    }
    m->d_lang      = dmalloc((size_t)m->n_lang * m->hidden * 4);
    m->d_state     = dmalloc((size_t)m->max_state * 4);
    m->d_mask_pre  = dmalloc((size_t)np * np * 4);
    m->d_mask_full = dmalloc((size_t)m->chunk * nf * 4);
    m->d_mask_pfx  = dmalloc((size_t)m->chunk * np * 4);
    m->d_pos_pre   = dmalloc((size_t)np * 4);
    m->d_pos_full  = dmalloc((size_t)m->chunk * 4);
    m->d_pos_reb   = dmalloc((size_t)m->chunk * 4);

    const int ch = m->chunk;
    m->d_x      = dmalloc((size_t)ch * m->max_action * 4);
    m->d_vt     = dmalloc((size_t)ch * m->max_action * 4);
    m->d_h      = dmalloc((size_t)ch * m->ex_h * 4);
    m->d_hn     = dmalloc((size_t)ch * m->ex_h * 4);
    m->d_mlp1   = dmalloc((size_t)ch * m->ex_h * 4);
    m->d_exb    = dmalloc((size_t)ch * (m->ex_inter > m->ex_h ? m->ex_inter : m->ex_h) * 2);
    m->d_ex_attn= dmalloc((size_t)ch * m->hidden * 2);
    m->d_ex_qkv = dmalloc((size_t)ch * qkv_w * 4);
    m->d_ex_q   = dmalloc((size_t)ch * m->hidden * 4);
    m->d_ex_gu  = dmalloc((size_t)ch * 2 * m->ex_inter * 4);
    m->d_exm    = dmalloc((size_t)ch * m->ex_inter * 2);
}

smol_model *smol_model_load(const char *path, int max_views, const vla_hip_opts *opts) {
    smol_model *m = calloc(1, sizeof(*m));
    if (opts)
        m->opts = *opts;
    m->max_views = max_views < 1 ? 1 : (max_views > VLA_MAX_VIEWS ? VLA_MAX_VIEWS : max_views);
    if (gguf_open(&m->g, path)) {
        free(m);
        return NULL;
    }
    CHECK_HIP(hipStreamCreateWithFlags(&m->stream, hipStreamNonBlocking));
    CHECK_BLAS(hipblasCreate(&m->blas));
    CHECK_BLAS(hipblasSetStream(m->blas, m->stream));
    const char *eb = getenv("VLA_HIP_BLAS");
    m->use_blas = eb && *eb && strcmp(eb, "0");
    const char *ea = getenv("VLA_HIP_ATTN_F32");
    m->attn_f32 = m->use_blas || (ea && *ea && strcmp(ea, "0"));
    m->packed = !m->use_blas && vk_have_wmma();
    const char *ei = getenv("VLA_HIP_EXPERT_I8");
    m->expert_i8 = m->packed && ei && *ei && strcmp(ei, "0");
    for (int i = 0; i < 4; ++i)
        CHECK_HIP(hipEventCreate(&m->ev[i]));
    load_config(m);
    load_weights(m);
    alloc_activations(m);
    CHECK_HIP(hipDeviceSynchronize());
    return m;
}

void smol_model_get_dims(const smol_model *m, vla_hip_dims *d) {
    d->chunk           = m->chunk;
    d->max_action_dim  = m->max_action;
    d->real_action_dim = m->real_action;
    d->max_state_dim   = m->max_state;
    d->image_side      = m->side;
    d->num_steps       = m->steps;
}

/* ---------------------------------------------------------------------------- */

/*
 * ViT GEMM Y = X . W^T + bias (beta 1: Y += ...) with epilogue epi: on the
 * packed weights when vit_packed, else vk_gemm_bf16_ex. Both give the same
 * bits: the wide GEMM runs in rocWMMA's lane order, and the tower's K (768,
 * 3072) is not a power of two, so the tiled one does not rotate it. Nonzero
 * when it did not run (VLA_HIP_BLAS, or a shape vk_gemm_bf16_ex does not take).
 */
static int vit_gemm(smol_model *m, const uint16_t *W, const uint16_t *X, int ldx, void *Y,
                    int ldy, int N, int K, int T, float beta, const float *bias, int epi) {
    if (!m->vit_packed)
        return m->use_blas ||
               vk_gemm_bf16_ex(W, X, ldx, Y, ldy, N, K, T, beta, bias, epi, m->stream);
    if (vk_gemm_packed_wide(W, X, ldx, Y, ldy, N, K, T, beta, bias, epi, 1, m->stream)) {
        fprintf(stderr, "vla-hip: ViT GEMM %dx%d (T=%d) unsupported\n", N, K, T);
        exit(3);
    }
    return 0;
}

static void run_vision(smol_model *m, int n_views) {
    hipStream_t s = m->stream;
    const int H = m->vit_h, P = m->n_patch, rows = n_views * P;
    const int qkv_w = 3 * H, heads = m->vit_heads;
    const float scale = 1.0f / sqrtf((float)HDIM);
    const size_t img = (size_t)m->side * m->side;

    for (int v = 0; v < n_views; ++v) {
        vk_px_to_chw(m->d_rgb + (size_t)v * img * 3, m->d_rgbf + (size_t)v * img * 3, m->d_pxf32 + v,
                     m->d_chw + (size_t)v * img * 3, m->side, s);
        vk_im2col_patch(m->d_chw + (size_t)v * img * 3,
                        m->d_cols + (size_t)v * P * 3 * m->patch * m->patch, m->side, m->patch, s);
    }
    const int pd = 3 * m->patch * m->patch;
    gemm_f32(m, m->patch_w, m->d_cols, pd, m->d_hv, H, H, pd, rows, 0.f);
    for (int v = 0; v < n_views; ++v)
        vk_bias_pos(m->d_hv + (size_t)v * P * H, m->patch_b, m->pos, P, H, s);

    for (int l = 0; l < m->vit_layers; ++l) {
        const vit_layer *L = &m->vit[l];
        vk_layernorm(m->d_hv, L->ln1w, L->ln1b, NULL, m->d_vb, rows, H, m->vit_eps, s);
        const int64_t zqk = (int64_t)P * qkv_w;
        uint16_t *qkv16 = (uint16_t *)m->d_big;
        if (!m->attn_f32 &&
            !vit_gemm(m, L->wqkv, m->d_vb, H, qkv16, qkv_w, qkv_w, H, rows, 0.f, L->bqkv,
                      VK_EPI_F16) &&
            !vk_flash_attn16(qkv16, qkv_w, qkv16 + H, qkv_w, qkv16 + 2 * H, qkv_w, m->d_vb, H, P,
                             P, heads, scale, n_views, zqk, zqk, (int64_t)P * H, s))
            goto attn_done;
        if (m->vit_packed) {
            vit_gemm(m, L->wqkv, m->d_vb, H, m->d_big, qkv_w, qkv_w, H, rows, 0.f, L->bqkv,
                     VK_EPI_F32);
        } else {
            gemm_bf16(m, L->wqkv, m->d_vb, H, m->d_big, qkv_w, qkv_w, H, rows, 0.f);
            vk_bias(m->d_big, L->bqkv, rows, qkv_w, qkv_w, s);
        }
        if (!m->attn_f32 && !vk_flash_attn(m->d_big, qkv_w, m->d_big + H, qkv_w, m->d_big + 2 * H,
                                           qkv_w, NULL, m->d_vb, H, P, P, heads, heads, scale,
                                           n_views, zqk, zqk, (int64_t)P * H, s))
            goto attn_done;
        for (int v = 0; v < n_views; ++v) {
            float *qkv = m->d_big + (size_t)v * P * qkv_w;
            const float one = 1.f, zero = 0.f;
            /* scores_h[i][j] = K_h[j] . Q_h[i] for each head h */
            CHECK_BLAS(hipblasSgemmStridedBatched(m->blas, HIPBLAS_OP_T, HIPBLAS_OP_N, P, P, HDIM,
                                                  &one, qkv + H, qkv_w, HDIM, qkv, qkv_w, HDIM,
                                                  &zero, m->d_scores, P, (long long)P * P, heads));
            vk_softmax_rows(m->d_scores, heads * P, P, scale, s);
            /* O_h = V_h . P_h, written straight into the f32 head-split layout */
            float *o = m->d_cols; /* free after patch embed; reused as [rows][H] f32 */
            CHECK_BLAS(hipblasSgemmStridedBatched(m->blas, HIPBLAS_OP_N, HIPBLAS_OP_N, HDIM, P, P,
                                                  &one, qkv + 2 * H, qkv_w, HDIM, m->d_scores, P,
                                                  (long long)P * P, &zero, o + (size_t)v * P * H,
                                                  H, HDIM, heads));
        }
        vk_f32_to_bf16(m->d_cols, m->d_vb, (int64_t)rows * H, s);
    attn_done:
        /* fused epilogues add the bias before the residual, as the CPU graph does */
        if (vit_gemm(m, L->wo, m->d_vb, H, m->d_hv, H, H, H, rows, 1.f, L->bo, VK_EPI_F32)) {
            gemm_bf16(m, L->wo, m->d_vb, H, m->d_hv, H, H, H, rows, 1.f);
            vk_bias(m->d_hv, L->bo, rows, H, H, s);
        }
        vk_layernorm(m->d_hv, L->ln2w, L->ln2b, NULL, m->d_vb, rows, H, m->vit_eps, s);
        const int inter = m->vit_inter;
        const uint16_t *act = (const uint16_t *)m->d_big;
        if (vit_gemm(m, L->wfc1, m->d_vb, H, m->d_big, inter, inter, H, rows, 0.f, L->bfc1,
                     m->opts.gelu_fp16_lut ? VK_EPI_GELU_BF16_LUT : VK_EPI_GELU_BF16)) {
            gemm_bf16(m, L->wfc1, m->d_vb, H, m->d_big, inter, inter, H, rows, 0.f);
            vk_bias_gelu_bf16(m->d_big, L->bfc1, m->d_vb, rows, inter, m->opts.gelu_fp16_lut, s);
            act = m->d_vb;
        }
        if (vit_gemm(m, L->wfc2, act, inter, m->d_hv, H, H, inter, rows, 1.f, L->bfc2,
                     VK_EPI_F32)) {
            gemm_bf16(m, L->wfc2, act, inter, m->d_hv, H, H, inter, rows, 1.f);
            vk_bias(m->d_hv, L->bfc2, rows, H, H, s);
        }
    }
    vk_layernorm(m->d_hv, m->post_lnw, m->post_lnb, m->d_big, NULL, rows, H, m->vit_eps, s);
    const int c4 = H * m->shuffle * m->shuffle;
    for (int v = 0; v < n_views; ++v)
        vk_pixel_shuffle_bf16(m->d_big + (size_t)v * P * H,
                              m->d_shuf + (size_t)v * m->n_img_tok * c4, m->grid, m->shuffle, H, s);
    gemm_pk(m, m->mm_fc, NULL, m->d_shuf, c4, m->d_img_emb, m->hidden, m->hidden, c4,
            n_views * m->n_img_tok, 0.f);
}

static void run_prefix(smol_model *m, int n_views) {
    hipStream_t s = m->stream;
    const int D = m->hidden, kv = m->n_kv * HDIM, qkv_w = D + 2 * kv;
    const int n_img = n_views * m->n_img_tok, np = n_prefix_of(m, n_views);
    const float lscale = sqrtf((float)D);
    const float ascale = 1.0f / sqrtf((float)HDIM);

    vk_scale(m->d_img_emb, m->d_hpre, (int64_t)n_img * D, lscale, s);
    vk_scale(m->d_lang, m->d_hpre + (size_t)n_img * D, (int64_t)m->n_lang * D, lscale, s);
    float *srow = m->d_hpre + (size_t)(np - 1) * D;
    gemm_f32_bias(m, m->w_state, m->d_state, m->max_state, srow, D, D, m->max_state, 1, m->b_state, 0);

    for (int l = 0; l < m->n_layers; ++l) {
        const lm_layer *L = &m->vlm[l];
        const lm_layer *E = &m->ex[l];
        float *kb = E->self_attn ? m->d_kfull[l] : m->d_tmpk;
        float *vb = E->self_attn ? m->d_vfull[l] : m->d_tmpv;

        vk_rmsnorm(m->d_hpre, L->ln_in, NULL, m->d_xb, np, D, m->rms_eps, s);
        gemm_pk(m, L->wqkv, NULL, m->d_xb, D, m->d_qkv, qkv_w, qkv_w, D, np, 0.f);
        uint16_t *kb16 = E->self_attn ? m->d_k16[l] : m->d_tmpk16;
        uint16_t *vb16 = E->self_attn ? m->d_v16[l] : m->d_tmpv16;
        vk_qkv_store(m->d_qkv, qkv_w, m->d_pos_pre, np, m->n_q, m->n_kv, m->rope_base, m->d_q, D,
                     kb, vb, kv, kb16, vb16, s);
        if (!E->self_attn) {
            gemm_f32(m, E->wk_x, kb, kv, m->d_krep[l], kv, kv, kv, np, 0.f);
            gemm_f32(m, E->wv_x, vb, kv, m->d_vrep[l], kv, kv, kv, np, 0.f);
            vk_f32_to_f16_2d(m->d_krep[l], kv, m->d_k16[l], kv, np, kv, s);
            vk_f32_to_f16_2d(m->d_vrep[l], kv, m->d_v16[l], kv, np, kv, s);
        }
        if (l == m->n_layers - 1)
            break; /* the expert only reads this layer's K/V */
        attention(m, m->d_q, D, kb, vb, kb16, vb16, kv, m->d_mask_pre, m->d_attn, D, np, np,
                  m->n_q, m->n_kv, ascale);
        gemm_pk(m, L->wo, NULL, m->d_attn, D, m->d_hpre, D, D, D, np, 1.f);
        vk_rmsnorm(m->d_hpre, L->ln_post, NULL, m->d_xb, np, D, m->rms_eps, s);
        gemm_pk(m, L->wgu, NULL, m->d_xb, D, m->d_gu, 2 * m->inter, 2 * m->inter, D, np, 0.f);
        vk_silu_mul_bf16(m->d_gu, m->d_xb, np, m->inter, s);
        gemm_pk(m, L->wdown, NULL, m->d_xb, m->inter, m->d_hpre, D, D, m->inter, np, 1.f);
    }
}

/* Expert q (cross) or qkv (self) projection of d_exb with RoPE and stores fused (m->fused). */
static void qkv_rope(smol_model *m, const lm_layer *L, const vk_rope_out *o) {
    if (vk_gemm_packed_rope(L->wqkv, L->sqkv, m->d_exb, m->ex_h, m->ex_h, m->chunk, o, m->stream)) {
        fprintf(stderr, "vla-hip: fused RoPE GEMM (T=%d) unsupported\n", m->chunk);
        exit(3);
    }
}

static void run_denoise(smol_model *m, int n_views) {
    hipStream_t s = m->stream;
    const int D = m->hidden, E = m->ex_h, kv = m->n_kv * HDIM, qkv_w = D + 2 * kv;
    const int ch = m->chunk, np = n_prefix_of(m, n_views), nf = np + ch;
    const float ascale = 1.0f / sqrtf((float)HDIM);
    const float dt = -1.f / (float)m->steps;

    for (int step = 0; step < m->steps; ++step) {
        float *at = m->at_steps + (size_t)step * ch * 2 * E;
        gemm_f32_bias(m, m->w_ain, m->d_x, m->max_action, at, 2 * E, E, m->max_action, ch,
                      m->b_ain, 0);
        gemm_f32_bias(m, m->w_at1, at, 2 * E, m->d_mlp1, E, E, 2 * E, ch, m->b_at1, 1);
        gemm_f32_bias(m, m->w_at2, m->d_mlp1, E, m->d_h, E, E, E, ch, m->b_at2, 0);

        for (int l = 0; l < m->n_layers; ++l) {
            const lm_layer *L = &m->ex[l];
            vk_rmsnorm(m->d_h, L->ln_in, NULL, m->d_exb, ch, E, m->rms_eps, s);
            if (L->self_attn) {
                float *kf = m->d_kfull[l], *vf = m->d_vfull[l];
                float *kn = kf + (size_t)np * kv, *vn = vf + (size_t)np * kv;
                uint16_t *kn16 = m->d_k16[l] + (size_t)np * kv, *vn16 = m->d_v16[l] + (size_t)np * kv;
                if (m->fused) {
                    const vk_rope_out o = { m->d_pos_full, m->rope_base, m->n_q, m->n_kv,
                                            m->d_ex_q, D, kn, vn, kv, kn16, vn16,
                                            NULL, 0, NULL, NULL, 0 };
                    qkv_rope(m, L, &o);
                } else {
                    gemm_pk(m, L->wqkv, L->sqkv, m->d_exb, E, m->d_ex_qkv, qkv_w, qkv_w, E, ch, 0.f);
                    vk_qkv_store(m->d_ex_qkv, qkv_w, m->d_pos_full, ch, m->n_q, m->n_kv,
                                 m->rope_base, m->d_ex_q, D, kn, vn, kv, kn16, vn16, s);
                }
                attention(m, m->d_ex_q, D, kf, vf, m->d_k16[l], m->d_v16[l], kv, m->d_mask_full,
                          m->d_ex_attn, D, ch, nf, m->n_q, m->n_kv, ascale);
            } else {
                if (m->fused) {
                    const vk_rope_out o = { m->d_pos_reb, m->rope_base, m->n_q, 0,
                                            m->d_ex_q, D, NULL, NULL, 0, NULL, NULL,
                                            NULL, 0, NULL, NULL, 0 };
                    qkv_rope(m, L, &o);
                } else {
                    gemm_pk(m, L->wqkv, L->sqkv, m->d_exb, E, m->d_ex_qkv, D, D, E, ch, 0.f);
                    vk_rope_neox(m->d_ex_qkv, D, m->d_ex_q, D, m->d_pos_reb, ch, m->n_q,
                                 m->rope_base, s);
                }
                attention(m, m->d_ex_q, D, m->d_krep[l], m->d_vrep[l], m->d_k16[l], m->d_v16[l],
                          kv, m->d_mask_pfx, m->d_ex_attn, D, ch, np, m->n_q, m->n_kv, ascale);
            }
            gemm_pk(m, L->wo, L->so, m->d_ex_attn, D, m->d_h, E, E, D, ch, 1.f);
            vk_rmsnorm(m->d_h, L->ln_post, NULL, m->d_exb, ch, E, m->rms_eps, s);
            uint16_t *mid = m->d_exb;
            if (m->fused) {
                mid = m->d_exm;
                if (vk_gemm_packed_swiglu(L->wgu, L->sgu, m->d_exb, E, mid, m->ex_inter,
                                          2 * m->ex_inter, E, ch, s)) {
                    fprintf(stderr, "vla-hip: fused SwiGLU GEMM (T=%d) unsupported\n", ch);
                    exit(3);
                }
            } else {
                gemm_pk(m, L->wgu, L->sgu, m->d_exb, E, m->d_ex_gu, 2 * m->ex_inter,
                        2 * m->ex_inter, E, ch, 0.f);
                vk_silu_mul_bf16(m->d_ex_gu, m->d_exb, ch, m->ex_inter, s);
            }
            gemm_pk(m, L->wdown, L->sdown, mid, m->ex_inter, m->d_h, E, E, m->ex_inter, ch, 1.f);
        }
        vk_rmsnorm(m->d_h, m->ex_norm, m->d_hn, NULL, ch, E, m->rms_eps, s);
        if (m->use_blas || vk_gemm_f32_epi(m->w_aout, m->d_hn, E, m->d_x, m->max_action,
                                           m->max_action, E, ch, m->b_aout, VK_F32_EULER, dt, s)) {
            gemm_f32(m, m->w_aout, m->d_hn, E, m->d_vt, m->max_action, m->max_action, E, ch, 0.f);
            vk_euler(m->d_x, m->d_vt, m->b_aout, ch, m->max_action, dt, s);
        }
    }
}

static void run_forward(smol_model *m, int n_views, int timed) {
    if (timed) CHECK_HIP(hipEventRecord(m->ev[0], m->stream));
    run_vision(m, n_views);
    if (timed) CHECK_HIP(hipEventRecord(m->ev[1], m->stream));
    run_prefix(m, n_views);
    if (timed) CHECK_HIP(hipEventRecord(m->ev[2], m->stream));
    run_denoise(m, n_views);
    if (timed) CHECK_HIP(hipEventRecord(m->ev[3], m->stream));
}

/* Host-side inputs: masks and positions follow vla.cpp's smolvla predict. */
static int upload_inputs(smol_model *m, const vla_inputs_host *in) {
    const int V = in->n_views, n_img = V * m->n_img_tok;
    const int np = n_prefix_of(m, V), nf = np + m->chunk;
    if (in->n_tokens < 1 || in->n_tokens > m->n_lang) {
        fprintf(stderr, "vla-hip: %d tokens, expected 1..%d\n", in->n_tokens, m->n_lang);
        return -1;
    }
    if (in->n_noise != m->chunk * m->max_action) {
        fprintf(stderr, "vla-hip: noise has %d floats, expected %d\n", in->n_noise,
                m->chunk * m->max_action);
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
            fprintf(stderr, "vla-hip: view %d has no pixels\n", v);
            return -1;
        }
    }
    CHECK_HIP(hipMemcpyAsync(m->d_pxf32, m->h_pxf32, (size_t)V * sizeof(int), hipMemcpyHostToDevice,
                             m->stream));

    const int D = m->hidden;
    float *lang = calloc((size_t)m->n_lang * D, sizeof(float));
    for (int i = 0; i < m->n_lang; ++i) {
        const int id = i < in->n_tokens ? in->tokens[i] : 0;
        if (id < 0 || id >= m->vocab) {
            fprintf(stderr, "vla-hip: token %d out of range\n", id);
            free(lang);
            return -1;
        }
        const uint16_t *row = m->tok_emb + (size_t)id * D;
        for (int c = 0; c < D; ++c) {
            const uint32_t u = (uint32_t)row[c] << 16;
            memcpy(&lang[(size_t)i * D + c], &u, 4);
        }
    }

    float *state = calloc((size_t)m->max_state, sizeof(float));
    for (int i = 0; i < in->n_state && i < m->max_state; ++i)
        state[i] = in->state[i];
    for (int i = 0; i < m->real_state; ++i)
        state[i] = (state[i] - m->state_mean[i]) / (m->state_std[i] + m->norm_eps);

    const int pad_start = n_img + in->n_tokens, pad_end = n_img + m->n_lang;
    const int state_pos = n_img + in->n_tokens;
    float *mpre = malloc((size_t)np * np * 4);
    int32_t *ppre = malloc((size_t)np * 4);
    for (int i = 0; i < np; ++i) {
        for (int j = 0; j < np; ++j) {
            int blocked = (i < np - 1 && j == np - 1) || (j >= pad_start && j < pad_end);
            mpre[(size_t)i * np + j] = blocked ? -INFINITY : 0.f;
        }
        ppre[i] = i == np - 1 ? state_pos : i;
    }
    const int ch = m->chunk;
    float *mfull = malloc((size_t)ch * nf * 4);
    float *mpfx = malloc((size_t)ch * np * 4);
    int32_t *pfull = malloc((size_t)ch * 4), *preb = malloc((size_t)ch * 4);
    for (int i = 0; i < ch; ++i) {
        for (int j = 0; j < nf; ++j) {
            const int blocked = j < np ? (j >= pad_start && j < pad_end) : (j - np > i);
            mfull[(size_t)i * nf + j] = blocked ? -INFINITY : 0.f;
        }
        for (int j = 0; j < np; ++j)
            mpfx[(size_t)i * np + j] = (j >= pad_start && j < pad_end) ? -INFINITY : 0.f;
        pfull[i] = state_pos + 1 + i;
        preb[i]  = i;
    }

    hipStream_t s = m->stream;
    CHECK_HIP(hipMemcpyAsync(m->d_lang, lang, (size_t)m->n_lang * D * 4, hipMemcpyHostToDevice, s));
    CHECK_HIP(hipMemcpyAsync(m->d_state, state, (size_t)m->max_state * 4, hipMemcpyHostToDevice, s));
    CHECK_HIP(hipMemcpyAsync(m->d_mask_pre, mpre, (size_t)np * np * 4, hipMemcpyHostToDevice, s));
    CHECK_HIP(hipMemcpyAsync(m->d_pos_pre, ppre, (size_t)np * 4, hipMemcpyHostToDevice, s));
    CHECK_HIP(hipMemcpyAsync(m->d_mask_full, mfull, (size_t)ch * nf * 4, hipMemcpyHostToDevice, s));
    CHECK_HIP(hipMemcpyAsync(m->d_mask_pfx, mpfx, (size_t)ch * np * 4, hipMemcpyHostToDevice, s));
    CHECK_HIP(hipMemcpyAsync(m->d_pos_full, pfull, (size_t)ch * 4, hipMemcpyHostToDevice, s));
    CHECK_HIP(hipMemcpyAsync(m->d_pos_reb, preb, (size_t)ch * 4, hipMemcpyHostToDevice, s));
    CHECK_HIP(hipMemcpyAsync(m->d_x, in->noise, (size_t)ch * m->max_action * 4,
                             hipMemcpyHostToDevice, s));
    /* The copies read pageable host memory; finish them before freeing. */
    CHECK_HIP(hipStreamSynchronize(s));
    free(lang); free(state); free(mpre); free(ppre);
    free(mfull); free(mpfx); free(pfull); free(preb);
    return 0;
}

static hipGraphExec_t capture_graph(smol_model *m, int n_views) {
    hipGraph_t g;
    hipGraphExec_t ge = NULL;
    if (hipStreamBeginCapture(m->stream, hipStreamCaptureModeThreadLocal) != hipSuccess)
        return NULL;
    run_forward(m, n_views, 0);
    if (hipStreamEndCapture(m->stream, &g) != hipSuccess)
        return NULL;
    if (hipGraphInstantiate(&ge, g, NULL, NULL, 0) != hipSuccess)
        ge = NULL;
    hipGraphDestroy(g);
    return ge;
}

int smol_model_predict(smol_model *m, const vla_inputs_host *in, float *actions, vla_hip_stats *st) {
    const double t0 = vla_now_ms();
    if (in->n_views < 1 || in->n_views > m->max_views || in->side != m->side) {
        fprintf(stderr, "vla-hip: %d views of %d px; this model takes 1..%d views of %d px\n",
                in->n_views, in->side, m->max_views, m->side);
        return -1;
    }
    if (upload_inputs(m, in))
        return -1;

    const int V = in->n_views;
    memset(st, 0, sizeof(*st));
    if (m->opts.use_graph && !m->opts.phase_timing) {
        if (!m->graph[V]) {
            /* Eager pass first so hipBLAS settles its kernels before capture. The
             * noise in d_x is consumed by the eager pass, so restore it. */
            run_forward(m, V, 0);
            CHECK_HIP(hipMemcpyAsync(m->d_x, in->noise, (size_t)m->chunk * m->max_action * 4,
                                     hipMemcpyHostToDevice, m->stream));
            CHECK_HIP(hipStreamSynchronize(m->stream));
            m->graph[V] = capture_graph(m, V);
            if (!m->graph[V]) {
                fprintf(stderr, "vla-hip: graph capture failed; running eagerly\n");
                (void)hipGetLastError();
                m->opts.use_graph = 0;
            }
        }
    }
    if (m->opts.use_graph && !m->opts.phase_timing && m->graph[V]) {
        CHECK_HIP(hipGraphLaunch(m->graph[V], m->stream));
        st->used_graph = 1;
    } else {
        run_forward(m, V, m->opts.phase_timing);
    }

    const size_t n = (size_t)m->chunk * m->max_action;
    CHECK_HIP(hipMemcpyAsync(actions, m->d_x, n * 4, hipMemcpyDeviceToHost, m->stream));
    CHECK_HIP(hipStreamSynchronize(m->stream));
    if (m->opts.phase_timing && !(m->opts.use_graph && m->graph[V])) {
        float a, b, c;
        hipEventElapsedTime(&a, m->ev[0], m->ev[1]);
        hipEventElapsedTime(&b, m->ev[1], m->ev[2]);
        hipEventElapsedTime(&c, m->ev[2], m->ev[3]);
        st->ms_vision = a;
        st->ms_prefix = b;
        st->ms_denoise = c;
    }
    for (int r = 0; r < m->chunk; ++r) {
        float *row = actions + (size_t)r * m->max_action;
        for (int j = 0; j < m->max_action; ++j)
            row[j] = j < m->real_action ? row[j] * (m->action_std[j] + m->norm_eps) + m->action_mean[j]
                                        : 0.0f;
    }
    st->ms_total = vla_now_ms() - t0;
    return 0;
}

void smol_model_free(smol_model *m) {
    if (!m)
        return;
    for (int v = 0; v <= VLA_MAX_VIEWS; ++v)
        if (m->graph[v])
            hipGraphExecDestroy(m->graph[v]);
    hipblasDestroy(m->blas);
    hipStreamDestroy(m->stream);
    gguf_close(&m->g);
    /* Device memory is released with the process; the CLI loads one model. */
    free(m->state_mean); free(m->state_std); free(m->action_mean); free(m->action_std);
    free(m->vit); free(m->vlm); free(m->ex);
    free(m->d_kfull); free(m->d_vfull); free(m->d_krep); free(m->d_vrep);
    free(m->d_k16); free(m->d_v16);
    free(m);
}
