/*
 * X-VLA on HIP, as Embodied.cpp's models/xvla.cpp runs it from the GGUF its
 * scripts/convert_xvla_to_gguf.py writes (arch "xvla", 2toINF/X-VLA-Libero).
 *
 * Vision: Florence-2's DaViT on 224 px views, all views one batch. Four
 * stages of a strided conv (im2col + GEMM) with a LayerNorm after it (stage
 * 0) or before it, then pairs of a window-attention block (12 x 12 windows,
 * padded at the right and bottom; the pad rows are zero before qkv and stay
 * keys) and a channel-attention block (32 channels per group, softmax over
 * channel pairs, scale 1 / sqrt(tokens)), each with a residual depthwise 3x3
 * conv before the attention and before the erf-GELU FFN. Per view: learned 2D
 * positions and temporal row 0 on the 7 x 7 map, [mean | 49 patches]
 * projected to 1024 and LayerNormed: 50 tokens.
 *
 * Prefix: the BART encoder (12 post-LN layers, no mask) over [view 0's 50
 * tokens; 50 prompt ids], learned positions at index + 2. The encoder output
 * and the other views' tokens (two slots; a missing view is aux_proj's bias)
 * are projected to the action width once, positions added.
 *
 * Denoise: 10 steps of a 24-block pre-LN transformer over [30 action tokens,
 * 100 encoder rows, 100 aux rows, 32 soft prompts]; positions on all but the
 * prompts. The action tokens come from the domain's linear on [x_t | proprio |
 * time sinusoid] and leave through the domain's output linear; x_t = noise t +
 * prev (1 - t) for t = 1 .. 0.1 from prev = 0, gripper channels 9 and 19
 * zeroed on the way in and passed through a sigmoid at the end.
 *
 * Numeric contract: BF16 weights for every GEMM (the stage convs included),
 * activations rounded to bf16 into them, f32 accumulate; LayerNorm, softmax,
 * the depthwise convs, the domain linears and the residual stream stay f32.
 * VLA_HIP_EXPERT_I8=1 quantizes the action transformer's GEMMs. The domain
 * is VLA_XVLA_DOMAIN (default 3, LIBERO).
 */
#include "xvla_internal.h"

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
            fprintf(stderr, "vla-hip(xvla): %s:%d %s: %s\n", __FILE__, __LINE__, #x,      \
                    hipGetErrorString(e_));                                              \
            exit(3);                                                                     \
        }                                                                                \
    } while (0)

#define DM_SLACK ((size_t)512 << 10)
#define DM_SLACK_W ((size_t)64 << 10)
#define XV_GRAPHS 3
#define KP "xvla"
#define MAX_STEPS 32
#define LN_EPS 1e-5f
#define AUX_SLOTS 2

typedef struct {
    void *p;
    float *scale;
} pw;

typedef struct {
    float *dw1_w, *dw1_b, *dw2_w, *dw2_b, *n1w, *n1b, *n2w, *n2b;
    float *bqkv, *bproj, *bfc1, *bfc2;
    pw qkv, proj, fc1, fc2;
} davit_blk;

typedef struct {
    int C, cin, k, stride, pad, prenorm, depth, heads, groups, ffn;
    int hw, L, nwin, lpad, kp;
    pw conv;
    float *conv_b, *nw, *nb;
    int32_t *d_win; /* [lpad]: token of window slot r, -1 for padding */
    davit_blk *blk; /* depth pairs: window, channel */
} davit_stage;

typedef struct {
    pw qkv, o, fc1, fc2;
    float *bqkv, *bo, *bfc1, *bfc2, *n1w, *n1b, *n2w, *n2b;
} enc_layer;

typedef struct {
    pw qkv, proj, fc1, fc2;
    float *bqkv, *bproj, *bfc1, *bfc2, *n1w, *n1b, *n2w, *n2b;
} act_layer;

struct xv_model {
    vla_hip_opts opts;
    gguf_file g;
    hipStream_t stream;
    hipEvent_t ev[4];
    hipGraphExec_t graph[XV_GRAPHS];
    int gkey[XV_GRAPHS];
    unsigned gused[XV_GRAPHS], gtick;

    int side, win, grid, npatch, imtok, vis_dim, proj_dim;
    int dm, enc_layers, enc_heads, enc_ffn, text_len, vocab, max_pos;
    int H, depth, heads, ffn, ndom, nsp, dt, max_len, A, D, Dp, steps, g0, g1, domain;
    int seq, max_views, expert_i8;
    int attn_f32; /* VLA_HIP_ATTN_F32=1: the DiT's attention in f32, not fp16 flash */
    float temb[MAX_STEPS][64], tval[MAX_STEPS];

    davit_stage st[4];
    float *d_pe, *d_temporal, *vp_nw, *vp_nb;
    pw vproj;
    float *emb_nw, *emb_nb, *d_imgpos;
    enc_layer *enc;
    const gguf_tensor *tok_emb, *pos_emb;
    pw vlm_proj, aux_proj;
    float *vlm_b, *aux_b, *d_auxpad, *d_apos, *out_nw, *out_nb;
    float *aenc_w, *aenc_b, *adec_w, *adec_b, *d_prompts, *d_temb;
    act_layer *act;

    int n_views;

    float *d_px, *d_xa, *d_xb, *d_qkv, *d_pj, *d_ff, *d_img;
    uint16_t *d_cols, *d_hb, *d_hw, *d_ao, *d_ffb, *d_feat, *d_imgb;
    float *d_txt, *d_ex, *d_ctx, *d_seq, *d_hn;
    uint16_t *d_exb, *d_sb;
    float *d_noise, *d_prev, *d_prop, *d_in;
    float *h_px, *h_txt, *h_row, *h_out;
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
        fprintf(stderr, "vla-hip(xvla): missing tensor %s\n", name);
        exit(2);
    }
    return t;
}

static float *host_f32(const gguf_file *g, const char *name, int64_t expect) {
    const gguf_tensor *t = need_g(g, name);
    if (expect && gguf_nelem(t) != expect) {
        fprintf(stderr, "vla-hip(xvla): %s has %lld elements, expected %lld\n", name,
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

static uint16_t f32_to_bf16(float f) {
    uint32_t u;
    memcpy(&u, &f, 4);
    if ((u & 0x7fffffffu) > 0x7f800000u)
        return (uint16_t)((u >> 16) | 64);
    return (uint16_t)((u + (0x7fffu + ((u >> 16) & 1u))) >> 16);
}

/* bf16 copy of a host f32 [rows][in] weight, packed for the GEMMs (frees nothing) */
static pw pack_host(xv_model *m, const float *w, int64_t rows, int64_t in, int i8,
                    const char *what) {
    uint16_t *b = malloc((size_t)(rows * in) * 2);
    if (!b)
        exit(2);
    for (int64_t k = 0; k < rows * in; ++k)
        b[k] = f32_to_bf16(w[k]);
    uint16_t *d = upload(b, (size_t)(rows * in) * 2);
    free(b);
    pw r = { NULL, NULL };
    int err;
    if (i8) {
        r.p = dmalloc_s((size_t)(rows * in), DM_SLACK_W);
        r.scale = dmalloc_s((size_t)rows * 4, DM_SLACK_W);
        err = vk_quant_pack_i8(d, r.p, r.scale, (int)rows, (int)in, m->stream);
    } else {
        r.p = dmalloc_s((size_t)(rows * in) * 2, DM_SLACK_W);
        err = vk_pack_bf16(d, r.p, (int)rows, (int)in, m->stream);
    }
    if (err) {
        fprintf(stderr, "vla-hip(xvla): cannot pack %s (%lld x %lld)\n", what, (long long)rows,
                (long long)in);
        exit(3);
    }
    CHECK_HIP(hipStreamSynchronize(m->stream));
    CHECK_HIP(hipFree(d));
    return r;
}

/* [rows][in] linear weights, concatenated along rows */
static pw up_lin(xv_model *m, const char *const *names, int n, int64_t in, int i8) {
    int64_t rows = 0;
    for (int i = 0; i < n; ++i) {
        const gguf_tensor *t = need_g(&m->g, names[i]);
        if (t->ne[0] != in) {
            fprintf(stderr, "vla-hip(xvla): %s has %lld inputs, expected %lld\n", names[i],
                    (long long)t->ne[0], (long long)in);
            exit(2);
        }
        rows += gguf_nelem(t) / in;
    }
    float *w = malloc((size_t)(rows * in) * 4);
    if (!w)
        exit(2);
    int64_t off = 0;
    for (int i = 0; i < n; ++i) {
        const gguf_tensor *t = need_g(&m->g, names[i]);
        if (gguf_read_f32(t, w + off))
            exit(2);
        off += gguf_nelem(t);
    }
    pw r = pack_host(m, w, rows, in, i8, names[0]);
    free(w);
    return r;
}

static pw up_lin1(xv_model *m, const char *name, int64_t in, int i8) {
    return up_lin(m, &name, 1, in, i8);
}

/* f32 concatenation of 1-D tensors */
static float *up_cat_f32(xv_model *m, const char *const *names, int n) {
    int64_t len = 0;
    for (int i = 0; i < n; ++i)
        len += gguf_nelem(need_g(&m->g, names[i]));
    float *h = malloc((size_t)len * 4);
    int64_t off = 0;
    for (int i = 0; i < n; ++i) {
        const gguf_tensor *t = need_g(&m->g, names[i]);
        if (!h || gguf_read_f32(t, h + off))
            exit(2);
        off += gguf_nelem(t);
    }
    float *d = upload(h, (size_t)len * 4);
    free(h);
    return d;
}

/* ---------------------------------------------------------------------------- */

static void lin_p(xv_model *m, const pw *W, const uint16_t *X, int ldx, void *Y, int ldy, int N,
                  int K, int T, const float *bias, int acc, int epi) {
    const size_t es = epi == VK_EPI_F32 ? 4 : 2;
    const int cap = !W->scale && N % 128 == 0 && K % 128 == 0 ? 384 : 192;
    const int nb = (T + cap - 1) / cap, per = ((T + nb - 1) / nb + 15) / 16 * 16;
    for (int r0 = 0; r0 < T; r0 += per) {
        const int t = T - r0 < per ? T - r0 : per;
        const uint16_t *xr = X + (size_t)r0 * ldx;
        void *yr = (char *)Y + (size_t)r0 * ldy * es;
        const float beta = acc ? 1.f : 0.f;
        if (!W->scale && t > 64 &&
            !vk_gemm_packed_mid(W->p, xr, ldx, yr, ldy, N, K, t, beta, bias, epi, m->stream))
            continue;
        if (vk_gemm_packed_ex(W->p, W->scale, xr, ldx, yr, ldy, N, K, t, beta, bias, epi,
                              m->stream)) {
            fprintf(stderr, "vla-hip(xvla): packed GEMM %dx%d (T=%d) unsupported\n", N, K, t);
            exit(3);
        }
    }
}

/* Y[T][N] (+)= X . W^T (+ bias): the wide kernels (bf16 or int8 weights) where they apply */
static void lin(xv_model *m, const pw *W, const uint16_t *X, int ldx, void *Y, int ldy, int N,
                int K, int T, const float *bias, int acc, int epi) {
    const float beta = acc ? 1.f : 0.f;
    if (W->scale ? vk_gemm_i8_wide(W->p, W->scale, X, ldx, Y, ldy, N, K, T, beta, bias, epi,
                                   m->stream)
                 : vk_gemm_packed_wide(W->p, X, ldx, Y, ldy, N, K, T, beta, bias, epi, 0,
                                       m->stream))
        lin_p(m, W, X, ldx, Y, ldy, N, K, T, bias, acc, epi);
}

static int gelu_epi(const xv_model *m) {
    return m->opts.gelu_fp16_lut ? VK_EPI_GELU_BF16_LUT : VK_EPI_GELU_BF16;
}

static void attn(xv_model *m, const float *qkv, int ld, int width, uint16_t *out, int T, int H,
                 int hd, int batch) {
    const float *k = qkv + width, *v = qkv + 2 * width;
    if (vk_attn_f32(qkv, ld, k, ld, v, ld, out, width, T, T, H, H, hd, 1.0f / sqrtf((float)hd), 0,
                    batch, (int64_t)T * ld, (int64_t)T * ld, (int64_t)T * width, m->stream)) {
        fprintf(stderr, "vla-hip(xvla): attention %d x %d x %d (hd %d) unsupported\n", H, T, T, hd);
        exit(3);
    }
}

/* ---------------------------------------------------------------------------- */

static int64_t cfg_u(const xv_model *m, const char *k, int64_t def) {
    char b[128];
    snprintf(b, sizeof b, "%s.%s", KP, k);
    return gguf_u(&m->g, b, def);
}

static int64_t cfg_ui(const xv_model *m, const char *k, int i, int64_t def) {
    char b[64];
    snprintf(b, sizeof b, "%s_%d", k, i);
    return cfg_u(m, b, def);
}

/* emb = [cos(t f) | sin(t f)], f = exp(-ln(100) i / half), as Embodied.cpp computes it */
static void time_embedding(float t, int dim, float *dst) {
    const int half = dim / 2;
    for (int f = 0; f < half; ++f) {
        const double freq = exp(-log(100.0) * (double)f / (double)half);
        const double arg = (double)t * freq;
        dst[f] = (float)cos(arg);
        dst[half + f] = (float)sin(arg);
    }
}

static void load_config(xv_model *m) {
    static const int dd[4] = { 1, 1, 9, 1 }, dims[4] = { 256, 512, 1024, 2048 };
    static const int pk[4] = { 7, 3, 3, 3 }, ps[4] = { 4, 2, 2, 2 }, pp[4] = { 3, 1, 1, 1 };
    m->side = (int)cfg_u(m, "image_size", 224);
    m->win = (int)cfg_u(m, "window_size", 12);
    m->proj_dim = (int)cfg_u(m, "projection_dim", 1024);
    int hw = m->side, cin = 3;
    for (int s = 0; s < 4; ++s) {
        davit_stage *S = &m->st[s];
        S->depth = (int)cfg_ui(m, "davit_depth", s, dd[s]);
        S->C = (int)cfg_ui(m, "davit_dim", s, dims[s]);
        S->heads = (int)cfg_ui(m, "davit_heads", s, dims[s] / 32);
        S->groups = (int)cfg_ui(m, "davit_groups", s, dims[s] / 32);
        S->k = (int)cfg_ui(m, "davit_patch", s, pk[s]);
        S->stride = (int)cfg_ui(m, "davit_stride", s, ps[s]);
        S->pad = (int)cfg_ui(m, "davit_padding", s, pp[s]);
        S->prenorm = (int)cfg_ui(m, "davit_prenorm", s, s > 0);
        S->cin = cin;
        hw = (hw + 2 * S->pad - S->k) / S->stride + 1;
        S->hw = hw;
        S->L = hw * hw;
        const int nwx = (hw + m->win - 1) / m->win;
        S->nwin = nwx * nwx;
        S->lpad = S->nwin * m->win * m->win;
        S->kp = (S->k * S->k * cin + 63) / 64 * 64;
        if (S->C / S->heads != 32 || S->C / S->groups != 32 || (s == 0 && S->prenorm)) {
            fprintf(stderr, "vla-hip(xvla): DaViT stage %d (C %d, %d heads, %d groups%s) unsupported\n",
                    s, S->C, S->heads, S->groups, S->prenorm ? ", pre-norm" : "");
            exit(2);
        }
        cin = S->C;
    }
    m->vis_dim = cin;
    m->grid = hw;
    m->npatch = hw * hw;
    m->imtok = m->npatch + 1;
    m->dm = (int)cfg_u(m, "d_model", 1024);
    m->enc_layers = (int)cfg_u(m, "enc_layers", 12);
    m->enc_heads = (int)cfg_u(m, "enc_heads", 16);
    m->enc_ffn = (int)cfg_u(m, "enc_ffn", 4096);
    m->text_len = (int)cfg_u(m, "text_len", 50);
    m->vocab = (int)cfg_u(m, "vocab", 51289);
    m->max_pos = (int)cfg_u(m, "max_pos", 4096);
    m->H = (int)cfg_u(m, "hidden", 1024);
    m->depth = (int)cfg_u(m, "depth", 24);
    m->heads = (int)cfg_u(m, "heads", 16);
    m->ndom = (int)cfg_u(m, "num_domains", 30);
    m->nsp = (int)cfg_u(m, "soft_prompts", 32);
    m->dt = (int)cfg_u(m, "dim_time", 32);
    m->max_len = (int)cfg_u(m, "max_len_seq", 512);
    m->A = (int)cfg_u(m, "num_actions", 30);
    m->D = (int)cfg_u(m, "dim_action", 20);
    m->Dp = (int)cfg_u(m, "dim_proprio", 20);
    m->steps = (int)cfg_u(m, "denoise_steps", 10);
    m->g0 = (int)cfg_u(m, "gripper_idx_0", 9);
    m->g1 = (int)cfg_u(m, "gripper_idx_1", 19);
    m->seq = m->A + m->imtok + m->text_len + AUX_SLOTS * m->imtok + m->nsp;
    const char *e = getenv("VLA_XVLA_DOMAIN");
    m->domain = e && *e ? atoi(e) : 3;
    if (m->domain < 0 || m->domain >= m->ndom) {
        fprintf(stderr, "vla-hip(xvla): VLA_XVLA_DOMAIN %d out of range [0, %d)\n", m->domain,
                m->ndom);
        exit(2);
    }
    if (m->steps < 1 || m->steps > MAX_STEPS || m->dt > 64 || m->dt % 2 ||
        m->seq - m->nsp > m->max_len || m->Dp > 256 || m->g0 >= m->D || m->g1 >= m->D ||
        m->g0 >= m->Dp || m->g1 >= m->Dp ||
        m->H % m->heads || m->H / m->heads != 64 || m->dm / m->enc_heads != 64 ||
        m->imtok + m->text_len + 2 > m->max_pos + 2) {
        fprintf(stderr, "vla-hip(xvla): unsupported configuration\n");
        exit(2);
    }
    for (int s = 0; s < m->steps; ++s) {
        m->tval[s] = (float)(m->steps - s) / (float)m->steps;
        time_embedding(m->tval[s], m->dt, m->temb[s]);
    }
}

/* ---------------------------------------------------------------------------- */

static void load_block(xv_model *m, int s, int j, int kind, davit_blk *B) {
    const davit_stage *S = &m->st[s];
    const int C = S->C;
    const char *kn = kind ? "ch" : "sp";
    char name[160], q[160], b1[160], b2[160];
#define VN(field) (snprintf(name, sizeof name, "vit.s%d.p%d.%s.%s", s, j, kn, field), name)
    B->dw1_w = up_f32(&m->g, VN("conv1.w"), (int64_t)C * 9);
    B->dw1_b = up_f32(&m->g, VN("conv1.b"), C);
    B->dw2_w = up_f32(&m->g, VN("conv2.w"), (int64_t)C * 9);
    B->dw2_b = up_f32(&m->g, VN("conv2.b"), C);
    B->n1w = up_f32(&m->g, VN("norm.w"), C);
    B->n1b = up_f32(&m->g, VN("norm.b"), C);
    B->n2w = up_f32(&m->g, VN("ffn_norm.w"), C);
    B->n2b = up_f32(&m->g, VN("ffn_norm.b"), C);
    snprintf(q, sizeof q, "vit.s%d.p%d.%s.qkv.w", s, j, kn);
    B->qkv = up_lin1(m, q, C, 0);
    B->bqkv = up_f32(&m->g, VN("qkv.b"), 3 * C);
    snprintf(q, sizeof q, "vit.s%d.p%d.%s.proj.w", s, j, kn);
    B->proj = up_lin1(m, q, C, 0);
    B->bproj = up_f32(&m->g, VN("proj.b"), C);
    snprintf(b1, sizeof b1, "vit.s%d.p%d.%s.fc1.w", s, j, kn);
    snprintf(b2, sizeof b2, "vit.s%d.p%d.%s.fc2.w", s, j, kn);
    const int F = (int)(gguf_nelem(need_g(&m->g, b1)) / C);
    if (S->ffn && F != S->ffn) {
        fprintf(stderr, "vla-hip(xvla): stage %d FFN widths differ\n", s);
        exit(2);
    }
    m->st[s].ffn = F;
    B->fc1 = up_lin1(m, b1, C, 0);
    B->bfc1 = up_f32(&m->g, VN("fc1.b"), F);
    B->fc2 = up_lin1(m, b2, F, 0);
    B->bfc2 = up_f32(&m->g, VN("fc2.b"), C);
#undef VN
}

static void load_vision(xv_model *m) {
    char name[96];
    for (int s = 0; s < 4; ++s) {
        davit_stage *S = &m->st[s];
        const int k = S->k, cin = S->cin, C = S->C;
        /* [OC][IC][k][k] -> [OC][Kp] with column (ky k + kx) IC + ic */
        snprintf(name, sizeof name, "vit.s%d.conv.w", s);
        float *w = host_f32(&m->g, name, (int64_t)C * cin * k * k);
        float *r = calloc((size_t)C * S->kp, 4);
        if (!r)
            exit(2);
        for (int oc = 0; oc < C; ++oc)
            for (int ic = 0; ic < cin; ++ic)
                for (int ky = 0; ky < k; ++ky)
                    for (int kx = 0; kx < k; ++kx)
                        r[(size_t)oc * S->kp + (ky * k + kx) * cin + ic] =
                            w[(((size_t)oc * cin + ic) * k + ky) * k + kx];
        S->conv = pack_host(m, r, C, S->kp, 0, name);
        free(w);
        free(r);
        snprintf(name, sizeof name, "vit.s%d.conv.b", s);
        S->conv_b = up_f32(&m->g, name, C);
        snprintf(name, sizeof name, "vit.s%d.norm.w", s);
        S->nw = up_f32(&m->g, name, S->prenorm ? cin : C);
        snprintf(name, sizeof name, "vit.s%d.norm.b", s);
        S->nb = up_f32(&m->g, name, S->prenorm ? cin : C);

        int32_t *idx = malloc((size_t)S->lpad * 4);
        const int nwx = (S->hw + m->win - 1) / m->win, ws = m->win;
        int o = 0;
        for (int wy = 0; wy < nwx; ++wy)
            for (int wx = 0; wx < nwx; ++wx)
                for (int iy = 0; iy < ws; ++iy)
                    for (int ix = 0; ix < ws; ++ix, ++o) {
                        const int x = wx * ws + ix, y = wy * ws + iy;
                        idx[o] = y < S->hw && x < S->hw ? y * S->hw + x : -1;
                    }
        S->d_win = upload(idx, (size_t)S->lpad * 4);
        free(idx);

        S->blk = calloc((size_t)S->depth * 2, sizeof(davit_blk));
        for (int j = 0; j < S->depth; ++j)
            for (int kind = 0; kind < 2; ++kind)
                load_block(m, s, j, kind, &S->blk[j * 2 + kind]);
    }

    /* pe[p] = [col[x] | row[y]] for patch p = y grid + x */
    const int Dv = m->vis_dim, half = Dv / 2, G = m->grid;
    float *row = host_f32(&m->g, "vproj.pos_row", 0), *col = host_f32(&m->g, "vproj.pos_col", 0);
    float *pe = malloc((size_t)m->npatch * Dv * 4);
    for (int y = 0; y < G; ++y)
        for (int x = 0; x < G; ++x) {
            float *d = pe + (size_t)(y * G + x) * Dv;
            memcpy(d, col + (size_t)x * half, (size_t)half * 4);
            memcpy(d + half, row + (size_t)y * (Dv - half), (size_t)(Dv - half) * 4);
        }
    m->d_pe = upload(pe, (size_t)m->npatch * Dv * 4);
    free(pe);
    free(row);
    free(col);
    m->d_temporal = up_f32(&m->g, "vproj.temporal", Dv);
    m->vproj = up_lin1(m, "vproj.proj.w", Dv, 0);
    m->vp_nw = up_f32(&m->g, "vproj.proj_norm.w", m->proj_dim);
    m->vp_nb = up_f32(&m->g, "vproj.proj_norm.b", m->proj_dim);
}

static void load_encoder(xv_model *m) {
    const int Dm = m->dm;
    m->tok_emb = need_g(&m->g, "text.tok_emb");
    m->pos_emb = need_g(&m->g, "text.pos_emb");
    if (m->tok_emb->ne[0] != Dm || m->pos_emb->ne[0] != Dm ||
        m->pos_emb->ne[1] < m->imtok + m->text_len + 2 || m->tok_emb->type != GGUF_T_F32 ||
        m->pos_emb->type != GGUF_T_F32 || m->proj_dim != Dm) {
        fprintf(stderr, "vla-hip(xvla): text embeddings: expected f32 rows of %d\n", Dm);
        exit(2);
    }
    m->vocab = (int)m->tok_emb->ne[1];
    m->d_imgpos = upload((const float *)m->pos_emb->data + (size_t)2 * Dm,
                         (size_t)m->imtok * Dm * 4);
    m->emb_nw = up_f32(&m->g, "text.emb_norm.w", Dm);
    m->emb_nb = up_f32(&m->g, "text.emb_norm.b", Dm);
    m->enc = calloc((size_t)m->enc_layers, sizeof(enc_layer));
    char a[4][96], b[4][96], name[96];
    for (int i = 0; i < m->enc_layers; ++i) {
        enc_layer *E = &m->enc[i];
        static const char *const kq[4] = { "q", "k", "v", "o" };
        const char *wn[4], *bn[4];
        for (int j = 0; j < 4; ++j) {
            snprintf(a[j], sizeof a[j], "text.blk.%d.attn_%s.w", i, kq[j]);
            snprintf(b[j], sizeof b[j], "text.blk.%d.attn_%s.b", i, kq[j]);
            wn[j] = a[j];
            bn[j] = b[j];
        }
        E->qkv = up_lin(m, wn, 3, Dm, 0);
        E->bqkv = up_cat_f32(m, bn, 3);
        E->o = up_lin1(m, a[3], Dm, 0);
        E->bo = up_f32(&m->g, b[3], Dm);
#define EN(field) (snprintf(name, sizeof name, "text.blk.%d.%s", i, field), name)
        E->n1w = up_f32(&m->g, EN("attn_norm.w"), Dm);
        E->n1b = up_f32(&m->g, EN("attn_norm.b"), Dm);
        E->n2w = up_f32(&m->g, EN("ffn_norm.w"), Dm);
        E->n2b = up_f32(&m->g, EN("ffn_norm.b"), Dm);
        E->fc1 = up_lin1(m, EN("fc1.w"), Dm, 0);
        E->bfc1 = up_f32(&m->g, EN("fc1.b"), m->enc_ffn);
        E->fc2 = up_lin1(m, EN("fc2.w"), m->enc_ffn, 0);
        E->bfc2 = up_f32(&m->g, EN("fc2.b"), Dm);
#undef EN
    }
}

static void load_action(xv_model *m) {
    const int H = m->H, dom = m->domain, in = m->D + m->Dp + m->dt;
    m->vlm_proj = up_lin1(m, "act.vlm_proj.w", m->dm, 0);
    m->vlm_b = up_f32(&m->g, "act.vlm_proj.b", H);
    m->aux_proj = up_lin1(m, "act.aux_proj.w", m->proj_dim, 0);
    float *ab = host_f32(&m->g, "act.aux_proj.b", H);
    m->aux_b = upload(ab, (size_t)H * 4);
    float *pad = malloc((size_t)AUX_SLOTS * m->imtok * H * 4);
    for (int r = 0; r < AUX_SLOTS * m->imtok; ++r)
        memcpy(pad + (size_t)r * H, ab, (size_t)H * 4);
    m->d_auxpad = upload(pad, (size_t)AUX_SLOTS * m->imtok * H * 4);
    free(pad);
    free(ab);
    const gguf_tensor *pos = need_g(&m->g, "act.pos_emb");
    if (pos->ne[0] != H || pos->ne[1] < m->seq - m->nsp || pos->type != GGUF_T_F32) {
        fprintf(stderr, "vla-hip(xvla): act.pos_emb: expected f32 [%d][%d]\n", m->max_len, H);
        exit(2);
    }
    m->d_apos = upload(pos->data, (size_t)(m->seq - m->nsp) * H * 4);
    m->out_nw = up_f32(&m->g, "act.out_norm.w", H);
    m->out_nb = up_f32(&m->g, "act.out_norm.b", H);

    float *w = host_f32(&m->g, "act.aenc.fc", (int64_t)m->ndom * in * H);
    m->aenc_w = upload(w + (size_t)dom * in * H, (size_t)in * H * 4);
    free(w);
    w = host_f32(&m->g, "act.aenc.bias", (int64_t)m->ndom * H);
    m->aenc_b = upload(w + (size_t)dom * H, (size_t)H * 4);
    free(w);
    w = host_f32(&m->g, "act.adec.fc", (int64_t)m->ndom * m->D * H);
    m->adec_w = upload(w + (size_t)dom * m->D * H, (size_t)m->D * H * 4);
    free(w);
    w = host_f32(&m->g, "act.adec.bias", (int64_t)m->ndom * m->D);
    m->adec_b = upload(w + (size_t)dom * m->D, (size_t)m->D * 4);
    free(w);
    w = host_f32(&m->g, "act.prompts", (int64_t)m->ndom * m->nsp * H);
    m->d_prompts = upload(w + (size_t)dom * m->nsp * H, (size_t)m->nsp * H * 4);
    free(w);
    float tb[MAX_STEPS * 64];
    for (int s = 0; s < m->steps; ++s)
        memcpy(tb + s * m->dt, m->temb[s], (size_t)m->dt * 4);
    m->d_temb = upload(tb, (size_t)m->steps * m->dt * 4);

    const int i8 = m->expert_i8;
    char name[96], nm2[96];
    m->act = calloc((size_t)m->depth, sizeof(act_layer));
    for (int i = 0; i < m->depth; ++i) {
        act_layer *L = &m->act[i];
#define AN(field) (snprintf(name, sizeof name, "act.blk.%d.%s", i, field), name)
        L->n1w = up_f32(&m->g, AN("norm1.w"), H);
        L->n1b = up_f32(&m->g, AN("norm1.b"), H);
        L->n2w = up_f32(&m->g, AN("norm2.w"), H);
        L->n2b = up_f32(&m->g, AN("norm2.b"), H);
        L->qkv = up_lin1(m, AN("qkv.w"), H, i8);
        L->bqkv = up_f32(&m->g, AN("qkv.b"), 3 * H);
        L->proj = up_lin1(m, AN("proj.w"), H, i8);
        L->bproj = up_f32(&m->g, AN("proj.b"), H);
        snprintf(nm2, sizeof nm2, "act.blk.%d.fc1.w", i);
        m->ffn = (int)(gguf_nelem(need_g(&m->g, nm2)) / H);
        L->fc1 = up_lin1(m, nm2, H, i8);
        L->bfc1 = up_f32(&m->g, AN("fc1.b"), m->ffn);
        L->fc2 = up_lin1(m, AN("fc2.w"), m->ffn, i8);
        L->bfc2 = up_f32(&m->g, AN("fc2.b"), H);
#undef AN
    }
}

static size_t mx(size_t a, size_t b) { return a > b ? a : b; }

static void alloc_activations(xv_model *m) {
    const size_t V = (size_t)m->max_views, S = (size_t)m->seq, H = (size_t)m->H;
    const size_t P = (size_t)m->imtok + m->text_len;
    size_t tok = 0, win = 0, qkv = 0, ff = 0, cols = 0;
    for (int s = 0; s < 4; ++s) {
        const davit_stage *St = &m->st[s];
        tok = mx(tok, V * St->L * St->C);
        win = mx(win, V * St->lpad * St->C);
        qkv = mx(qkv, V * mx(St->L, St->lpad) * 3 * St->C);
        ff = mx(ff, V * St->L * St->ffn);
        cols = mx(cols, V * St->L * St->kp);
        if (s > 0)
            tok = mx(tok, V * m->st[s - 1].L * St->cin);
    }
    tok = mx(tok, V * m->side * m->side * 3);
    qkv = mx(qkv, mx(P * 3 * m->dm, S * 3 * H));
    win = mx(win, mx(P * m->dm, S * H));
    ff = mx(ff, mx(P * m->enc_ffn, S * m->ffn));
    m->d_px = dmalloc(V * m->side * m->side * 3 * 4);
    m->d_xa = dmalloc(tok * 4);
    m->d_xb = dmalloc(tok * 4);
    m->d_hb = dmalloc(tok * 2);
    m->d_hw = dmalloc(win * 2);
    m->d_qkv = dmalloc(qkv * 4);
    m->d_ao = dmalloc(win * 2);
    m->d_pj = dmalloc(win * 4);
    m->d_ff = dmalloc(ff * 4);
    m->d_ffb = dmalloc(ff * 2);
    m->d_cols = dmalloc(cols * 2);
    m->d_feat = dmalloc(V * m->imtok * m->vis_dim * 2);
    m->d_img = dmalloc(V * m->imtok * m->proj_dim * 4);
    m->d_imgb = dmalloc(V * m->imtok * m->proj_dim * 2);
    m->d_txt = dmalloc((size_t)m->text_len * m->dm * 4);
    m->d_ex = dmalloc(P * m->dm * 4);
    m->d_exb = dmalloc(P * m->dm * 2);
    m->d_ctx = dmalloc((S - m->A - m->nsp) * H * 4);
    m->d_seq = dmalloc(S * H * 4);
    m->d_sb = dmalloc(S * H * 2);
    m->d_hn = dmalloc((size_t)m->A * H * 4);
    m->d_noise = dmalloc((size_t)m->A * m->D * 4);
    m->d_prev = dmalloc((size_t)m->A * m->D * 4);
    m->d_prop = dmalloc((size_t)m->Dp * 4);
    m->d_in = dmalloc((size_t)m->A * (m->D + m->Dp + m->dt) * 4);
    m->h_px = malloc(V * m->side * m->side * 3 * 4);
    m->h_txt = malloc((size_t)m->text_len * m->dm * 4);
    m->h_row = malloc((size_t)m->dm * 4);
    m->h_out = malloc((size_t)m->A * m->D * 4);
}

/* ---------------------------------------------------------------------------- */

static void run_ffn_tail(xv_model *m, const davit_stage *S, const davit_blk *B, float **x,
                         float **x2, int rows) {
    hipStream_t s = m->stream;
    const int C = S->C, V = m->n_views;
    vk_dwconv3_res(*x, B->dw2_w, B->dw2_b, *x2, V, S->hw, S->hw, C, s);
    float *t = *x;
    *x = *x2;
    *x2 = t;
    vk_layernorm(*x, B->n2w, B->n2b, NULL, m->d_hb, rows, C, LN_EPS, s);
    lin(m, &B->fc1, m->d_hb, C, m->d_ff, S->ffn, S->ffn, C, rows, NULL, 0, VK_EPI_F32);
    vk_bias_gelu_erf_bf16(m->d_ff, B->bfc1, m->d_ffb, rows, S->ffn, s);
    lin(m, &B->fc2, m->d_ffb, S->ffn, *x, C, C, S->ffn, rows, B->bfc2, 1, VK_EPI_F32);
}

static void run_vision(xv_model *m) {
    hipStream_t s = m->stream;
    const int V = m->n_views;
    float *x = m->d_xa, *x2 = m->d_xb;
    const float *src = m->d_px;
    int hw = m->side;
    for (int si = 0; si < 4; ++si) {
        const davit_stage *S = &m->st[si];
        const int C = S->C, rows = V * S->L;
        if (si > 0 && S->prenorm) {
            vk_layernorm(x, S->nw, S->nb, x2, NULL, V * m->st[si - 1].L, S->cin, LN_EPS, s);
            src = x2;
        } else if (si > 0) {
            src = x;
        }
        /* the patches are taken before the conv GEMM overwrites x */
        vk_im2col_tok_bf16(src, V, hw, hw, S->cin, S->k, S->stride, S->pad, S->hw, S->hw,
                           m->d_cols, S->kp, s);
        lin(m, &S->conv, m->d_cols, S->kp, x, C, C, S->kp, rows, S->conv_b, 0, VK_EPI_F32);
        if (!S->prenorm)
            vk_layernorm(x, S->nw, S->nb, x, NULL, rows, C, LN_EPS, s);
        hw = S->hw;
        for (int j = 0; j < S->depth; ++j) {
            const davit_blk *W = &S->blk[j * 2], *Ch = &S->blk[j * 2 + 1];
            /* window attention */
            vk_dwconv3_res(x, W->dw1_w, W->dw1_b, x2, V, hw, hw, C, s);
            float *t = x;
            x = x2;
            x2 = t;
            vk_layernorm(x, W->n1w, W->n1b, NULL, m->d_hb, rows, C, LN_EPS, s);
            vk_win_gather_bf16(m->d_hb, S->d_win, m->d_hw, V, S->L, S->lpad, C, s);
            const int wr = V * S->lpad, ws2 = m->win * m->win;
            lin(m, &W->qkv, m->d_hw, C, m->d_qkv, 3 * C, 3 * C, C, wr, W->bqkv, 0, VK_EPI_F32);
            attn(m, m->d_qkv, 3 * C, C, m->d_ao, ws2, S->heads, 32, V * S->nwin);
            lin(m, &W->proj, m->d_ao, C, m->d_pj, C, C, C, wr, W->bproj, 0, VK_EPI_F32);
            vk_win_scatter_add(m->d_pj, S->d_win, x, V, S->L, S->lpad, C, s);
            run_ffn_tail(m, S, W, &x, &x2, rows);
            /* channel attention */
            vk_dwconv3_res(x, Ch->dw1_w, Ch->dw1_b, x2, V, hw, hw, C, s);
            t = x;
            x = x2;
            x2 = t;
            vk_layernorm(x, Ch->n1w, Ch->n1b, NULL, m->d_hb, rows, C, LN_EPS, s);
            lin(m, &Ch->qkv, m->d_hb, C, m->d_qkv, 3 * C, 3 * C, C, rows, Ch->bqkv, 0, VK_EPI_F32);
            vk_chan_attn32(m->d_qkv, 3 * C, m->d_ao, V, S->L, C, 1.0f / sqrtf((float)S->L), s);
            lin(m, &Ch->proj, m->d_ao, C, x, C, C, C, rows, Ch->bproj, 1, VK_EPI_F32);
            run_ffn_tail(m, S, Ch, &x, &x2, rows);
        }
    }
    const int Dv = m->vis_dim, Pd = m->proj_dim;
    vk_xvla_feats(x, m->d_pe, m->d_temporal, m->d_feat, V, m->npatch, Dv, s);
    lin(m, &m->vproj, m->d_feat, Dv, m->d_img, Pd, Pd, Dv, V * m->imtok, NULL, 0, VK_EPI_F32);
    vk_layernorm(m->d_img, m->vp_nw, m->vp_nb, m->d_img, m->d_imgb, V * m->imtok, Pd, LN_EPS, s);
}

static void run_prefix(xv_model *m) {
    hipStream_t s = m->stream;
    const int Dm = m->dm, T = m->imtok, P = T + m->text_len, H = m->H;
    CHECK_HIP(hipMemcpyAsync(m->d_ex, m->d_imgpos, (size_t)T * Dm * 4, hipMemcpyDeviceToDevice, s));
    vk_residual_add(m->d_ex, Dm, m->d_img, Dm, NULL, T, Dm, s);
    CHECK_HIP(hipMemcpyAsync(m->d_ex + (size_t)T * Dm, m->d_txt, (size_t)m->text_len * Dm * 4,
                             hipMemcpyDeviceToDevice, s));
    vk_layernorm(m->d_ex, m->emb_nw, m->emb_nb, m->d_ex, m->d_exb, P, Dm, LN_EPS, s);
    for (int i = 0; i < m->enc_layers; ++i) {
        const enc_layer *E = &m->enc[i];
        lin(m, &E->qkv, m->d_exb, Dm, m->d_qkv, 3 * Dm, 3 * Dm, Dm, P, E->bqkv, 0, VK_EPI_F32);
        attn(m, m->d_qkv, 3 * Dm, Dm, m->d_ao, P, m->enc_heads, 64, 1);
        lin(m, &E->o, m->d_ao, Dm, m->d_ex, Dm, Dm, Dm, P, E->bo, 1, VK_EPI_F32);
        vk_layernorm(m->d_ex, E->n1w, E->n1b, m->d_ex, m->d_exb, P, Dm, LN_EPS, s);
        lin(m, &E->fc1, m->d_exb, Dm, m->d_ff, m->enc_ffn, m->enc_ffn, Dm, P, NULL, 0, VK_EPI_F32);
        vk_bias_gelu_erf_bf16(m->d_ff, E->bfc1, m->d_ffb, P, m->enc_ffn, s);
        lin(m, &E->fc2, m->d_ffb, m->enc_ffn, m->d_ex, Dm, Dm, m->enc_ffn, P, E->bfc2, 1,
            VK_EPI_F32);
        vk_layernorm(m->d_ex, E->n2w, E->n2b, m->d_ex, m->d_exb, P, Dm, LN_EPS, s);
    }
    /* context rows: encoder (P), then AUX_SLOTS view slots of T, positions after the actions */
    lin(m, &m->vlm_proj, m->d_exb, Dm, m->d_ctx, H, H, Dm, P, m->vlm_b, 0, VK_EPI_F32);
    float *aux = m->d_ctx + (size_t)P * H;
    const int nv = m->n_views - 1 < AUX_SLOTS ? m->n_views - 1 : AUX_SLOTS;
    if (nv > 0)
        lin(m, &m->aux_proj, m->d_imgb + (size_t)T * m->proj_dim, m->proj_dim, aux, H, H,
            m->proj_dim, nv * T, m->aux_b, 0, VK_EPI_F32);
    if (nv < AUX_SLOTS)
        CHECK_HIP(hipMemcpyAsync(aux + (size_t)nv * T * H, m->d_auxpad,
                                 (size_t)(AUX_SLOTS - nv) * T * H * 4, hipMemcpyDeviceToDevice, s));
    vk_residual_add(m->d_ctx, H, m->d_apos + (size_t)m->A * H, H, NULL, P + AUX_SLOTS * T, H, s);
}

static void run_denoise(xv_model *m) {
    hipStream_t s = m->stream;
    const int H = m->H, A = m->A, S = m->seq, F = m->ffn, in = m->D + m->Dp + m->dt;
    const int nctx = S - A - m->nsp;
    CHECK_HIP(hipMemsetAsync(m->d_prev, 0, (size_t)A * m->D * 4, s));
    for (int st = 0; st < m->steps; ++st) {
        vk_xvla_tokens(m->d_noise, m->d_prev, m->d_prop, m->d_temb + (size_t)st * m->dt, m->d_in,
                       A, m->D, m->Dp, m->dt, m->tval[st], m->g0, m->g1, s);
        if (vk_gemm_f32_epi(m->aenc_w, m->d_in, in, m->d_seq, H, H, in, A, m->aenc_b, VK_F32_BIAS,
                            0.f, s)) {
            fprintf(stderr, "vla-hip(xvla): action encoder GEMM unsupported\n");
            exit(3);
        }
        vk_residual_add(m->d_seq, H, m->d_apos, H, NULL, A, H, s);
        CHECK_HIP(hipMemcpyAsync(m->d_seq + (size_t)A * H, m->d_ctx, (size_t)nctx * H * 4,
                                 hipMemcpyDeviceToDevice, s));
        CHECK_HIP(hipMemcpyAsync(m->d_seq + (size_t)(A + nctx) * H, m->d_prompts,
                                 (size_t)m->nsp * H * 4, hipMemcpyDeviceToDevice, s));
        for (int i = 0; i < m->depth; ++i) {
            const act_layer *L = &m->act[i];
            vk_layernorm(m->d_seq, L->n1w, L->n1b, NULL, m->d_sb, S, H, LN_EPS, s);
            lin(m, &L->qkv, m->d_sb, H, m->d_qkv, 3 * H, 3 * H, H, S, L->bqkv, 0, VK_EPI_F32);
            if (m->attn_f32 ||
                vk_flash_attn(m->d_qkv, 3 * H, m->d_qkv + H, 3 * H, m->d_qkv + 2 * H, 3 * H, NULL,
                              m->d_ao, H, S, S, m->heads, m->heads, 0.125f, 1, 0, 0, 0, s))
                attn(m, m->d_qkv, 3 * H, H, m->d_ao, S, m->heads, 64, 1);
            lin(m, &L->proj, m->d_ao, H, m->d_seq, H, H, H, S, L->bproj, 1, VK_EPI_F32);
            vk_layernorm(m->d_seq, L->n2w, L->n2b, NULL, m->d_sb, S, H, LN_EPS, s);
            lin(m, &L->fc1, m->d_sb, H, m->d_ffb, F, F, H, S, L->bfc1, 0, gelu_epi(m));
            lin(m, &L->fc2, m->d_ffb, F, m->d_seq, H, H, F, S, L->bfc2, 1, VK_EPI_F32);
        }
        vk_layernorm(m->d_seq, m->out_nw, m->out_nb, m->d_hn, NULL, A, H, LN_EPS, s);
        if (vk_gemm_f32_epi(m->adec_w, m->d_hn, H, m->d_prev, m->D, m->D, H, A, m->adec_b,
                            VK_F32_BIAS, 0.f, s)) {
            fprintf(stderr, "vla-hip(xvla): action decoder GEMM unsupported\n");
            exit(3);
        }
    }
}

static void run_forward(xv_model *m, int timing) {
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

static hipGraphExec_t capture_graph(xv_model *m) {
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

static int read_row(const gguf_tensor *t, int r, float *dst) {
    if (r < 0 || r >= t->ne[1])
        return -1;
    memcpy(dst, (const float *)t->data + (size_t)r * t->ne[0], (size_t)t->ne[0] * 4);
    return 0;
}

static int upload_inputs(xv_model *m, const vla_inputs_host *in) {
    hipStream_t s = m->stream;
    const int V = in->n_views, S = m->side, Dm = m->dm, T = m->imtok;
    static const float mean3[3] = { 0.485f, 0.456f, 0.406f }, std3[3] = { 0.229f, 0.224f, 0.225f };
    for (int v = 0; v < V; ++v) {
        float *d = m->h_px + (size_t)v * S * S * 3;
        for (int i = 0; i < S * S; ++i)
            for (int c = 0; c < 3; ++c) {
                const float px = in->images_f32[v] ? in->images_f32[v][i * 3 + c]
                                                   : (float)in->images[v][i * 3 + c] / 255.0f;
                d[i * 3 + c] = (px - mean3[c]) / std3[c];
            }
    }
    /* prompt ids padded with 1 (BART's pad) or cut to text_len; positions at T + i + 2 */
    for (int i = 0; i < m->text_len; ++i) {
        const int id = i < in->n_tokens ? in->tokens[i] : 1;
        float *d = m->h_txt + (size_t)i * Dm;
        if (read_row(m->tok_emb, id, d) || read_row(m->pos_emb, T + i + 2, m->h_row)) {
            fprintf(stderr, "vla-hip(xvla): token %d out of range\n", id);
            return -1;
        }
        for (int c = 0; c < Dm; ++c)
            d[c] += m->h_row[c];
    }
    float prop[256] = { 0 };
    for (int i = 0; i < m->Dp && i < in->n_state; ++i)
        prop[i] = in->state[i];
    prop[m->g0] = 0.f;
    prop[m->g1] = 0.f;
    m->n_views = V;
    CHECK_HIP(hipMemcpyAsync(m->d_px, m->h_px, (size_t)V * S * S * 3 * 4, hipMemcpyHostToDevice, s));
    CHECK_HIP(hipMemcpyAsync(m->d_txt, m->h_txt, (size_t)m->text_len * Dm * 4,
                             hipMemcpyHostToDevice, s));
    CHECK_HIP(hipMemcpyAsync(m->d_prop, prop, (size_t)m->Dp * 4, hipMemcpyHostToDevice, s));
    CHECK_HIP(hipMemcpyAsync(m->d_noise, in->noise, (size_t)m->A * m->D * 4, hipMemcpyHostToDevice,
                             s));
    CHECK_HIP(hipStreamSynchronize(s));
    return 0;
}

/* ---------------------------------------------------------------------------- */

xv_model *xv_model_load(const char *path, int max_views, const vla_hip_opts *opts) {
    xv_model *m = calloc(1, sizeof(*m));
    if (!m)
        return NULL;
    if (opts)
        m->opts = *opts;
    m->max_views = max_views < 1 ? 1 : (max_views > 1 + AUX_SLOTS ? 1 + AUX_SLOTS : max_views);
    const char *e = getenv("VLA_HIP_EXPERT_I8");
    m->expert_i8 = e && *e && strcmp(e, "0");
    const char *ea = getenv("VLA_HIP_ATTN_F32");
    m->attn_f32 = ea && *ea && strcmp(ea, "0");
    if (gguf_open(&m->g, path)) {
        free(m);
        return NULL;
    }
    CHECK_HIP(hipStreamCreateWithFlags(&m->stream, hipStreamNonBlocking));
    for (int i = 0; i < 4; ++i)
        CHECK_HIP(hipEventCreate(&m->ev[i]));
    load_config(m);
    fprintf(stderr, "vla-hip(xvla): packing DaViT + %d encoder layers + %d action blocks%s, domain %d\n",
            m->enc_layers, m->depth, m->expert_i8 ? " (int8)" : "", m->domain);
    load_vision(m);
    load_encoder(m);
    load_action(m);
    alloc_activations(m);
    CHECK_HIP(hipDeviceSynchronize());
    return m;
}

void xv_model_get_dims(const xv_model *m, vla_hip_dims *d) {
    d->chunk = m->A;
    d->max_action_dim = m->D;
    d->real_action_dim = m->D;
    d->max_state_dim = m->Dp;
    d->image_side = m->side;
    d->num_steps = m->steps;
}

int xv_model_predict(xv_model *m, const vla_inputs_host *in, float *actions, vla_hip_stats *st) {
    const double t0 = vla_now_ms();
    if (in->n_views < 1 || in->n_views > m->max_views || in->side != m->side) {
        fprintf(stderr, "vla-hip(xvla): %d views of %d px; this model takes 1..%d views of %d px\n",
                in->n_views, in->side, m->max_views, m->side);
        return -1;
    }
    if (in->n_noise != m->A * m->D) {
        fprintf(stderr, "vla-hip(xvla): noise has %d floats, expected %d\n", in->n_noise,
                m->A * m->D);
        return -1;
    }
    if (in->n_state > m->Dp) {
        fprintf(stderr, "vla-hip(xvla): state has %d floats, at most %d\n", in->n_state, m->Dp);
        return -1;
    }
    for (int v = 0; v < in->n_views; ++v)
        if (!in->images[v] && !in->images_f32[v]) {
            fprintf(stderr, "vla-hip(xvla): view %d has no pixels\n", v);
            return -1;
        }
    if (upload_inputs(m, in))
        return -1;
    memset(st, 0, sizeof(*st));
    hipStream_t s = m->stream;
    const int key = m->n_views;
    const int graph = m->opts.use_graph && !m->opts.phase_timing;
    int gi = -1;
    if (graph) {
        for (int i = 0; i < XV_GRAPHS && gi < 0; ++i)
            if (m->graph[i] && m->gkey[i] == key)
                gi = i;
        if (gi < 0) {
            gi = 0;
            for (int i = 0; i < XV_GRAPHS; ++i)
                if (!m->graph[i] || m->gused[i] < m->gused[gi]) {
                    gi = i;
                    if (!m->graph[i])
                        break;
                }
            if (m->graph[gi])
                CHECK_HIP(hipGraphExecDestroy(m->graph[gi]));
            run_forward(m, 0);
            CHECK_HIP(hipStreamSynchronize(s));
            m->graph[gi] = capture_graph(m);
            if (m->graph[gi])
                m->gkey[gi] = key;
            else {
                fprintf(stderr, "vla-hip(xvla): graph capture failed; running eagerly\n");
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
    CHECK_HIP(hipMemcpyAsync(m->h_out, m->d_prev, (size_t)m->A * m->D * 4, hipMemcpyDeviceToHost, s));
    CHECK_HIP(hipStreamSynchronize(s));
    for (int r = 0; r < m->A; ++r) {
        float *a = actions + (size_t)r * m->D;
        memcpy(a, m->h_out + (size_t)r * m->D, (size_t)m->D * 4);
        a[m->g0] = 1.0f / (1.0f + expf(-a[m->g0]));
        a[m->g1] = 1.0f / (1.0f + expf(-a[m->g1]));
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

void xv_model_free(xv_model *m) {
    if (!m)
        return;
    for (int i = 0; i < XV_GRAPHS; ++i)
        if (m->graph[i])
            hipGraphExecDestroy(m->graph[i]);
    hipStreamDestroy(m->stream);
    for (int i = 0; i < 4; ++i)
        hipEventDestroy(m->ev[i]);
    gguf_close(&m->g);
    for (int s = 0; s < 4; ++s)
        free(m->st[s].blk);
    free(m->enc);
    free(m->act);
    free(m->h_px);
    free(m->h_txt);
    free(m->h_row);
    free(m->h_out);
    free(m);
}
