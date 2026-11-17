/*
 * TurboVLA on HIP, as vla.cpp runs it (src/models/turbovla.cpp): DINOv3
 * ViT-B/16 over each view, BERT-base over the instruction, six bi-attention
 * fusion layers each with a text enhancer, a three-layer ACT decoder over 12
 * learned queries. One forward pass, no denoising loop.
 *
 * vla.cpp's reference runs every weight in f32. Here the ViT blocks take BF16
 * weights and activations with f32 accumulation (the checkpoint trained its
 * vision under bf16 autocast), the residual stream stays f32, and everything
 * else (patch embedding, BERT, fusion, decoder) is f32 throughout. BERT only
 * reruns when the instruction's tokens change; the rest is one HIP graph.
 */
#include "turbovla_internal.h"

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
            fprintf(stderr, "vla-hip: %s:%d %s: %s\n", __FILE__, __LINE__, #x,        \
                    hipGetErrorString(e_));                                            \
            exit(3);                                                                   \
        }                                                                              \
    } while (0)

#define LN_EPS 1e-5f
#define BERT_EPS 1e-12f
#define N_PRE 5 /* CLS + 4 registers */

typedef struct {
    uint16_t *wqkv, *wo, *wfc1, *wfc2; /* bf16, vk_pack_bf16 */
    float *bqkv, *bo, *bfc1, *bfc2, *ln1w, *ln1b, *ln2w, *ln2b;
} tv_vit;

/* BERT layers and the text enhancers: post-LN attention and FFN, f32. */
typedef struct {
    float *wqkv, *bqkv, *wo, *bo, *ln1w, *ln1b, *wfc1, *bfc1, *wfc2, *bfc2, *ln2w, *ln2b;
} tv_enc;

typedef struct {
    float *nvw, *nvb, *nlw, *nlb;
    float *wv, *bv, *wl, *bl; /* [v_proj ; values_v], [l_proj ; values_l] */
    float *wov, *bov, *wol, *bol, *gv, *gl;
} tv_fus;

typedef struct {
    float *ln1w, *ln1b, *wsqkv, *bsqkv, *wso, *bso;
    float *ln2w, *ln2b, *wcqkv, *bcqkv, *wco, *bco;
    float *ln3w, *ln3b, *wfc1, *bfc1, *wfc2, *bfc2;
} tv_dec;

typedef struct {
    int32_t *ids;
    int n, pad_to;
} tv_group;

struct tv_model {
    vla_hip_opts opts;
    gguf_file g;
    hipStream_t stream;
    hipEvent_t ev[4];

    /* config */
    int hidden, views, side, patch, n_reg, grid, np, seq;
    int vit_dim, vit_layers, vit_heads, vit_inter;
    int bert_dim, bert_layers, bert_heads, bert_inter, vocab, max_pos;
    int fus_layers, fus_heads, fus_dim, enh_heads, enh_inter;
    int dec_layers, dec_heads, dec_inter, horizon, action_dim, state_dim, n_state_tok, head_mid;
    int lt; /* max_text_length */
    float rope_theta;
    int32_t pad_id, cls_id, sep_id, period_id, question_id;
    tv_group *groups;
    int n_groups;

    /* weights */
    tv_vit *vit;
    float *patch_w, *patch_b, *prefix, *vnw, *vnb;
    float *vp_inw, *vp_inb, *vp_fc1w, *vp_fc1b, *vp_fc2w, *vp_fc2b, *vp_skip, *vp_outw, *vp_outb;
    float *view_emb;
    const float *word_emb, *pos_emb, *type_emb; /* host mmap */
    float *emb_lnw, *emb_lnb;
    tv_enc *bert, *enh;
    float *tp_w, *tp_b;
    tv_fus *fus;
    float *act_q;
    tv_dec *dec;
    float *ap0w, *ap0b, *ap1w, *ap1b, *ap2w, *ap2b;
    /* the state MLP runs on the host (8 inputs, 2 tokens) */
    float *h_st_lnw, *h_st_lnb, *h_st_fc1w, *h_st_fc1b, *h_st_fc2w, *h_st_fc2b, *h_st_pos;
    float *h_st_outw, *h_st_outb;

    /* activations */
    uint8_t *d_rgb;
    float *d_rgbf;
    int *d_pxf32, h_pxf32[VLA_MAX_VIEWS];
    float *d_chw, *d_cols, *d_x, *d_qkv, *d_big, *d_cs, *d_sn;
    uint16_t *d_xb, *d_attnb;
    float *d_vf, *d_v768, *d_vp1, *d_mem;
    float *d_vn, *d_lnm, *d_vproj, *d_lproj, *d_dv, *d_dl, *d_tv, *d_tl;
    float *d_eqkv, *d_eatt, *d_eh, *d_et;
    float *d_lang0, *d_fus_mask, *d_enh_mask;
    float *d_a, *d_an, *d_dqkv, *d_datt, *d_dq, *d_dkv, *d_dh, *d_t, *d_p0, *d_p1, *d_act;
    float *d_bt, *d_bqkv, *d_batt, *d_bh, *d_btmp, *d_bmask;
    float *d_ws; /* attention probabilities */
    size_t ws_floats;

    int32_t *cur_ids; /* the tokens BERT last ran on (NULL: none yet) */
    int cur_n;

    hipGraphExec_t graph;
};

/* ---------------------------------------------------------------------------- */

#define DM_SLACK ((size_t)512 << 10)

static void *dmalloc(size_t n) {
    void *p = NULL;
    CHECK_HIP(hipMalloc(&p, n + DM_SLACK));
    CHECK_HIP(hipMemset(p, 0, n + DM_SLACK));
    CHECK_HIP(hipDeviceSynchronize());
    return p;
}

static const gguf_tensor *need_t(tv_model *m, const char *name) {
    const gguf_tensor *t = gguf_find(&m->g, name);
    if (!t) {
        fprintf(stderr, "vla-hip: missing tensor %s\n", name);
        exit(2);
    }
    return t;
}

static float *host_f32(tv_model *m, const char *name, int64_t expect) {
    const gguf_tensor *t = need_t(m, name);
    if (gguf_nelem(t) != expect) {
        fprintf(stderr, "vla-hip: %s has %lld elements, expected %lld\n", name,
                (long long)gguf_nelem(t), (long long)expect);
        exit(2);
    }
    float *h = malloc((size_t)expect * 4);
    if (gguf_read_f32(t, h))
        exit(2);
    return h;
}

static float *up(const float *h, int64_t n) {
    float *d = dmalloc((size_t)n * 4);
    CHECK_HIP(hipMemcpy(d, h, (size_t)n * 4, hipMemcpyHostToDevice));
    return d;
}

static float *up_f32(tv_model *m, const char *name, int64_t expect) {
    float *h = host_f32(m, name, expect);
    float *d = up(h, expect);
    free(h);
    return d;
}

/* f32 tensors concatenated along their outer dim (rows of a weight, or biases). */
static float *up_f32_cat(tv_model *m, const char **names, int n, int64_t each) {
    float *h = malloc((size_t)(n * each) * 4);
    for (int i = 0; i < n; ++i) {
        float *p = host_f32(m, names[i], each);
        memcpy(h + (size_t)i * each, p, (size_t)each * 4);
        free(p);
    }
    float *d = up(h, n * each);
    free(h);
    return d;
}

static uint16_t f32_to_bf16(float f) {
    uint32_t u;
    memcpy(&u, &f, 4);
    if ((u & 0x7fffffffu) > 0x7f800000u)
        return (uint16_t)((u >> 16) | 0x40);
    return (uint16_t)((u + 0x7fffu + ((u >> 16) & 1u)) >> 16);
}

/* f32 weights [rows][in] (concatenated over names) rounded to bf16 and packed. */
static uint16_t *up_bf16_packed(tv_model *m, const char **names, int n, int rows_each, int in) {
    const int64_t total = (int64_t)n * rows_each * in;
    uint16_t *h = malloc((size_t)total * 2);
    for (int i = 0; i < n; ++i) {
        float *p = host_f32(m, names[i], (int64_t)rows_each * in);
        for (int64_t j = 0; j < (int64_t)rows_each * in; ++j)
            h[(size_t)i * rows_each * in + j] = f32_to_bf16(p[j]);
        free(p);
    }
    uint16_t *w = dmalloc((size_t)total * 2), *pk = dmalloc((size_t)total * 2);
    CHECK_HIP(hipMemcpy(w, h, (size_t)total * 2, hipMemcpyHostToDevice));
    free(h);
    if (vk_pack_bf16(w, pk, n * rows_each, in, m->stream)) {
        fprintf(stderr, "vla-hip: cannot pack %dx%d weight\n", n * rows_each, in);
        exit(2);
    }
    CHECK_HIP(hipStreamSynchronize(m->stream));
    CHECK_HIP(hipFree(w));
    return pk;
}

/* ---------------------------------------------------------------------------- */

/* Y[T][N] = X[T][K] . W[N][K]^T (+ bias, ReLU per epi), f32. */
static void gf(tv_model *m, const float *W, const float *X, int ldx, float *Y, int ldy, int N,
               int K, int T, const float *b, int epi) {
    if (T >= 128 && epi != VK_F32_BIAS_RELU) {
        /* hundreds of rows: the tiled f32 GEMM, then the bias */
        const int short_grid = ((N + 127) / 128) * ((T + 127) / 128) < 80;
        if (short_grid ? vk_gemm_f32_t64(W, X, ldx, Y, ldy, N, K, T, 0.f, m->stream)
                       : vk_gemm_f32(W, X, ldx, Y, ldy, N, K, T, 0.f, m->stream)) {
            fprintf(stderr, "vla-hip: f32 GEMM %dx%d (T=%d) failed\n", N, K, T);
            exit(3);
        }
        if (b)
            vk_bias(Y, b, T, N, ldy, m->stream);
        return;
    }
    for (int r = 0; r < T; r += 256) {
        const int t = T - r < 256 ? T - r : 256;
        const float *x = X + (size_t)r * ldx;
        float *y = Y + (size_t)r * ldy;
        if (!vk_gemm_f32_epi_wide(W, x, ldx, y, ldy, N, K, t, b, b ? epi : VK_F32_STORE, 0.f,
                                  m->stream))
            continue;
        if (vk_gemm_f32(W, x, ldx, y, ldy, N, K, t, 0.f, m->stream)) {
            fprintf(stderr, "vla-hip: f32 GEMM %dx%d (T=%d) failed\n", N, K, t);
            exit(3);
        }
        if (b)
            vk_bias(y, b, t, N, ldy, m->stream);
        if (epi == VK_F32_BIAS_RELU) {
            fprintf(stderr, "vla-hip: f32 GEMM %dx%d: no ReLU fallback\n", N, K);
            exit(3);
        }
    }
}

/* y += X . W^T + b (ggml_add(y, linear(W, b, X))), through tmp [T][N]. */
static void gf_res(tv_model *m, const float *W, const float *X, int ldx, float *y, int N, int K,
                   int T, const float *b, float *tmp) {
    gf(m, W, X, ldx, tmp, N, N, K, T, b, VK_F32_BIAS);
    vk_residual_add(y, N, tmp, N, NULL, T, N, m->stream);
}

static void vit_gemm(tv_model *m, const uint16_t *P, const uint16_t *X, int ldx, void *Y, int ldy,
                     int N, int K, int T, float beta, const float *bias) {
    if (vk_gemm_packed_wide(P, X, ldx, Y, ldy, N, K, T, beta, bias, VK_EPI_F32, 0, m->stream)) {
        fprintf(stderr, "vla-hip: ViT GEMM %dx%d (T=%d) unsupported\n", N, K, T);
        exit(3);
    }
}

static void attn(tv_model *m, const float *q, int q_ld, const float *k, int k_ld, const float *v,
                 int v_ld, const float *mask, int mask_ld, float *out, int out_ld, int T, int S,
                 int H, int hd) {
    if (vk_attn_small_f32(q, q_ld, k, k_ld, v, v_ld, mask, mask_ld, out, out_ld, T, S, H, hd,
                          1.0f / sqrtf((float)hd), m->d_ws, m->ws_floats, m->stream)) {
        fprintf(stderr, "vla-hip: attention T=%d S=%d hd=%d unsupported\n", T, S, hd);
        exit(3);
    }
}

/* ---------------------------------------------------------------------------- */

static int u(tv_model *m, const char *k, int def) {
    char key[96];
    snprintf(key, sizeof key, "turbovla.%s", k);
    return (int)gguf_u(&m->g, key, def);
}

static void load_config(tv_model *m) {
    m->hidden      = u(m, "hidden", 256);
    m->views       = u(m, "num_views", 2);
    m->side        = u(m, "image_size", 256);
    m->patch       = u(m, "patch_size", 16);
    m->n_reg       = u(m, "num_register_tokens", 4);
    m->vit_dim     = u(m, "vit_dim", 768);
    m->vit_layers  = u(m, "vit_layers", 12);
    m->vit_heads   = u(m, "vit_heads", 12);
    m->bert_dim    = u(m, "text_dim", 768);
    m->bert_layers = u(m, "text_layers", 12);
    m->bert_heads  = u(m, "text_heads", 12);
    m->vocab       = u(m, "vocab_size", 30522);
    m->fus_layers  = u(m, "num_fusion_layers", 6);
    m->fus_heads   = u(m, "fusion_heads", 4);
    m->fus_dim     = m->fus_heads * u(m, "fusion_head_dim", 256);
    m->enh_heads   = u(m, "text_enhancer_heads", 4);
    m->dec_layers  = u(m, "num_action_decoder_layers", 3);
    m->dec_heads   = u(m, "action_heads", 8);
    m->horizon     = u(m, "action_horizon", 12);
    m->action_dim  = u(m, "action_dim", 7);
    m->state_dim   = u(m, "state_dim", 8);
    m->n_state_tok = u(m, "num_state_tokens", 2);
    m->lt          = u(m, "max_text_length", 21);
    m->pad_id      = u(m, "pad_token_id", 0);
    m->cls_id      = u(m, "cls_token_id", 101);
    m->sep_id      = u(m, "sep_token_id", 102);
    m->period_id   = u(m, "period_token_id", 1012);
    m->question_id = u(m, "question_token_id", 1029);
    m->rope_theta  = (float)gguf_f(&m->g, "turbovla.rope_theta", 100.0);
    m->grid = m->side / m->patch;
    m->np   = m->grid * m->grid;
    m->seq  = 1 + m->n_reg + m->np;

    m->vit_inter  = (int)need_t(m, "vit.blk.0.fc1.weight")->ne[1];
    m->bert_inter = (int)need_t(m, "text.encoder.layer.0.intermediate.dense.weight")->ne[1];
    m->enh_inter  = (int)need_t(m, "vl_text.0.fc1.weight")->ne[1];
    m->dec_inter  = (int)need_t(m, "act.dec.0.fc1.weight")->ne[1];
    m->head_mid   = (int)need_t(m, "act.proj.0.weight")->ne[1];
    m->max_pos    = (int)need_t(m, "text.embed.position_embeddings")->ne[1];

    if (m->n_reg + 1 != N_PRE || m->vit_dim / m->vit_heads != 64 || m->views > VLA_MAX_VIEWS ||
        m->side % m->patch || m->vit_dim % 256 || m->vit_inter % 128 || m->hidden % m->enh_heads ||
        m->hidden % m->dec_heads || m->bert_dim % m->bert_heads || m->lt > m->max_pos ||
        m->hidden > 1024 || m->n_state_tok * m->hidden > 2048 || m->state_dim > 64) {
        fprintf(stderr, "vla-hip: unsupported TurboVLA geometry\n");
        exit(2);
    }

    /* the padding table: each training instruction's length (see text_len) */
    const gguf_kv *kn = gguf_find_kv(&m->g, "turbovla.text_groups.count");
    const gguf_kv *kt = gguf_find_kv(&m->g, "turbovla.text_groups.tokens");
    const gguf_kv *kl = gguf_find_kv(&m->g, "turbovla.text_groups.lengths");
    const gguf_kv *kp = gguf_find_kv(&m->g, "turbovla.text_groups.pad_to");
    if (!kn) {
        fprintf(stderr, "vla-hip: TurboVLA GGUF has no text padding table; re-convert it\n");
        exit(2);
    }
    m->n_groups = (int)kn->u;
    if (m->n_groups) {
        if (!kt || !kl || !kp || !kt->arr || !kl->arr || !kp->arr || kt->arr_type != 5 ||
            kl->arr_type != 5 || kp->arr_type != 5 || kl->arr_n != (uint64_t)m->n_groups ||
            kp->arr_n != (uint64_t)m->n_groups) {
            fprintf(stderr, "vla-hip: malformed turbovla.text_groups\n");
            exit(2);
        }
        const int32_t *tok = kt->arr, *len = kl->arr, *pad = kp->arr;
        m->groups = calloc((size_t)m->n_groups, sizeof(tv_group));
        uint64_t off = 0;
        for (int i = 0; i < m->n_groups; ++i) {
            if (len[i] <= 0 || off + (uint64_t)len[i] > kt->arr_n || pad[i] < len[i] ||
                pad[i] > m->lt) {
                fprintf(stderr, "vla-hip: malformed turbovla.text_groups entry %d\n", i);
                exit(2);
            }
            m->groups[i].ids = malloc((size_t)len[i] * 4);
            memcpy(m->groups[i].ids, tok + off, (size_t)len[i] * 4);
            m->groups[i].n = len[i];
            m->groups[i].pad_to = pad[i];
            off += (uint64_t)len[i];
        }
    }
}

static void load_weights(tv_model *m) {
    char a[160], b[160], c[160];
    const int V = m->vit_dim, Hd = m->hidden;

    m->vit = calloc((size_t)m->vit_layers, sizeof(tv_vit));
    for (int i = 0; i < m->vit_layers; ++i) {
        tv_vit *L = &m->vit[i];
        snprintf(a, sizeof a, "vit.blk.%d.attn_q.weight", i);
        snprintf(b, sizeof b, "vit.blk.%d.attn_k.weight", i);
        snprintf(c, sizeof c, "vit.blk.%d.attn_v.weight", i);
        const char *qkv[3] = { a, b, c };
        L->wqkv = up_bf16_packed(m, qkv, 3, V, V);
        snprintf(a, sizeof a, "vit.blk.%d.attn_q.bias", i);
        snprintf(b, sizeof b, "vit.blk.%d.attn_k.bias", i);
        snprintf(c, sizeof c, "vit.blk.%d.attn_v.bias", i);
        L->bqkv = up_f32_cat(m, qkv, 3, V);
        snprintf(a, sizeof a, "vit.blk.%d.attn_o.weight", i);
        const char *o[1] = { a };
        L->wo = up_bf16_packed(m, o, 1, V, V);
        snprintf(a, sizeof a, "vit.blk.%d.attn_o.bias", i); L->bo = up_f32(m, a, V);
        snprintf(a, sizeof a, "vit.blk.%d.fc1.weight", i);
        L->wfc1 = up_bf16_packed(m, o, 1, m->vit_inter, V);
        snprintf(a, sizeof a, "vit.blk.%d.fc1.bias", i); L->bfc1 = up_f32(m, a, m->vit_inter);
        snprintf(a, sizeof a, "vit.blk.%d.fc2.weight", i);
        L->wfc2 = up_bf16_packed(m, o, 1, V, m->vit_inter);
        snprintf(a, sizeof a, "vit.blk.%d.fc2.bias", i); L->bfc2 = up_f32(m, a, V);
        snprintf(a, sizeof a, "vit.blk.%d.ln1.weight", i); L->ln1w = up_f32(m, a, V);
        snprintf(a, sizeof a, "vit.blk.%d.ln1.bias", i);   L->ln1b = up_f32(m, a, V);
        snprintf(a, sizeof a, "vit.blk.%d.ln2.weight", i); L->ln2w = up_f32(m, a, V);
        snprintf(a, sizeof a, "vit.blk.%d.ln2.bias", i);   L->ln2b = up_f32(m, a, V);
    }
    const int pd = 3 * m->patch * m->patch;
    m->patch_w = up_f32(m, "vit.patch_embed.weight", (int64_t)V * pd);
    m->patch_b = up_f32(m, "vit.patch_embed.bias", V);
    {
        float *pre = malloc((size_t)N_PRE * V * 4);
        float *cls = host_f32(m, "vit.cls_token", V);
        float *reg = host_f32(m, "vit.register_tokens", (int64_t)m->n_reg * V);
        memcpy(pre, cls, (size_t)V * 4);
        memcpy(pre + V, reg, (size_t)m->n_reg * V * 4);
        m->prefix = up(pre, (int64_t)N_PRE * V);
        free(pre); free(cls); free(reg);
    }
    m->vnw = up_f32(m, "vit.norm.weight", V);
    m->vnb = up_f32(m, "vit.norm.bias", V);
    const int vpm = (int)need_t(m, "vit_proj.mlp.0.weight")->ne[1];
    m->vp_inw  = up_f32(m, "vit_proj.input_norm.weight", V);
    m->vp_inb  = up_f32(m, "vit_proj.input_norm.bias", V);
    m->vp_fc1w = up_f32(m, "vit_proj.mlp.0.weight", (int64_t)vpm * V);
    m->vp_fc1b = up_f32(m, "vit_proj.mlp.0.bias", vpm);
    m->vp_fc2w = up_f32(m, "vit_proj.mlp.3.weight", (int64_t)Hd * vpm);
    m->vp_fc2b = up_f32(m, "vit_proj.mlp.3.bias", Hd);
    m->vp_skip = up_f32(m, "vit_proj.skip.weight", (int64_t)Hd * V);
    m->vp_outw = up_f32(m, "vit_proj.output_norm.weight", Hd);
    m->vp_outb = up_f32(m, "vit_proj.output_norm.bias", Hd);
    m->view_emb = up_f32(m, "view_emb", (int64_t)Hd * m->views);

    /* BERT: embeddings stay in the mmap, the sum is taken on the host */
    const int B = m->bert_dim;
    const gguf_tensor *we = need_t(m, "text.embed.word_embeddings");
    const gguf_tensor *pe = need_t(m, "text.embed.position_embeddings");
    const gguf_tensor *te = need_t(m, "text.embed.token_type_embeddings");
    if (we->type != GGUF_T_F32 || pe->type != GGUF_T_F32 || te->type != GGUF_T_F32 ||
        we->ne[0] != B || we->ne[1] != m->vocab) {
        fprintf(stderr, "vla-hip: TurboVLA BERT embeddings must be f32 [%d, vocab]\n", B);
        exit(2);
    }
    m->word_emb = we->data;
    m->pos_emb  = pe->data;
    m->type_emb = te->data;
    m->emb_lnw = up_f32(m, "text.embed.LayerNorm.weight", B);
    m->emb_lnb = up_f32(m, "text.embed.LayerNorm.bias", B);
    m->bert = calloc((size_t)m->bert_layers, sizeof(tv_enc));
    for (int i = 0; i < m->bert_layers; ++i) {
        tv_enc *E = &m->bert[i];
        const int I = m->bert_inter;
#define BN(s) (snprintf(a, sizeof a, "text.encoder.layer.%d.%s", i, s), a)
        snprintf(a, sizeof a, "text.encoder.layer.%d.attention.self.query.weight", i);
        snprintf(b, sizeof b, "text.encoder.layer.%d.attention.self.key.weight", i);
        snprintf(c, sizeof c, "text.encoder.layer.%d.attention.self.value.weight", i);
        const char *qkv[3] = { a, b, c };
        E->wqkv = up_f32_cat(m, qkv, 3, (int64_t)B * B);
        snprintf(a, sizeof a, "text.encoder.layer.%d.attention.self.query.bias", i);
        snprintf(b, sizeof b, "text.encoder.layer.%d.attention.self.key.bias", i);
        snprintf(c, sizeof c, "text.encoder.layer.%d.attention.self.value.bias", i);
        E->bqkv = up_f32_cat(m, qkv, 3, B);
        E->wo   = up_f32(m, BN("attention.output.dense.weight"), (int64_t)B * B);
        E->bo   = up_f32(m, BN("attention.output.dense.bias"), B);
        E->ln1w = up_f32(m, BN("attention.output.LayerNorm.weight"), B);
        E->ln1b = up_f32(m, BN("attention.output.LayerNorm.bias"), B);
        E->wfc1 = up_f32(m, BN("intermediate.dense.weight"), (int64_t)I * B);
        E->bfc1 = up_f32(m, BN("intermediate.dense.bias"), I);
        E->wfc2 = up_f32(m, BN("output.dense.weight"), (int64_t)B * I);
        E->bfc2 = up_f32(m, BN("output.dense.bias"), B);
        E->ln2w = up_f32(m, BN("output.LayerNorm.weight"), B);
        E->ln2b = up_f32(m, BN("output.LayerNorm.bias"), B);
#undef BN
    }
    m->tp_w = up_f32(m, "text_proj.weight", (int64_t)Hd * B);
    m->tp_b = up_f32(m, "text_proj.bias", Hd);

    const int FD = m->fus_dim;
    m->fus = calloc((size_t)m->fus_layers, sizeof(tv_fus));
    m->enh = calloc((size_t)m->fus_layers, sizeof(tv_enc));
    for (int i = 0; i < m->fus_layers; ++i) {
        tv_fus *F = &m->fus[i];
#define FN(s) (snprintf(a, sizeof a, "vl_fusion.%d.%s", i, s), a)
        F->nvw = up_f32(m, FN("norm_v.weight"), Hd);
        F->nvb = up_f32(m, FN("norm_v.bias"), Hd);
        F->nlw = up_f32(m, FN("norm_l.weight"), Hd);
        F->nlb = up_f32(m, FN("norm_l.bias"), Hd);
        snprintf(a, sizeof a, "vl_fusion.%d.v_proj.weight", i);
        snprintf(b, sizeof b, "vl_fusion.%d.values_v.weight", i);
        const char *vw[2] = { a, b };
        F->wv = up_f32_cat(m, vw, 2, (int64_t)FD * Hd);
        snprintf(a, sizeof a, "vl_fusion.%d.v_proj.bias", i);
        snprintf(b, sizeof b, "vl_fusion.%d.values_v.bias", i);
        F->bv = up_f32_cat(m, vw, 2, FD);
        snprintf(a, sizeof a, "vl_fusion.%d.l_proj.weight", i);
        snprintf(b, sizeof b, "vl_fusion.%d.values_l.weight", i);
        F->wl = up_f32_cat(m, vw, 2, (int64_t)FD * Hd);
        snprintf(a, sizeof a, "vl_fusion.%d.l_proj.bias", i);
        snprintf(b, sizeof b, "vl_fusion.%d.values_l.bias", i);
        F->bl = up_f32_cat(m, vw, 2, FD);
        F->wov = up_f32(m, FN("out_v.weight"), (int64_t)Hd * FD);
        F->bov = up_f32(m, FN("out_v.bias"), Hd);
        F->wol = up_f32(m, FN("out_l.weight"), (int64_t)Hd * FD);
        F->bol = up_f32(m, FN("out_l.bias"), Hd);
        F->gv  = up_f32(m, FN("gamma_v"), Hd);
        F->gl  = up_f32(m, FN("gamma_l"), Hd);
#undef FN
        tv_enc *E = &m->enh[i];
#define TN(s) (snprintf(a, sizeof a, "vl_text.%d.%s", i, s), a)
        E->wqkv = up_f32(m, TN("attn_qkv.weight"), (int64_t)3 * Hd * Hd);
        E->bqkv = up_f32(m, TN("attn_qkv.bias"), 3 * Hd);
        E->wo   = up_f32(m, TN("attn_o.weight"), (int64_t)Hd * Hd);
        E->bo   = up_f32(m, TN("attn_o.bias"), Hd);
        E->ln1w = up_f32(m, TN("ln1.weight"), Hd);
        E->ln1b = up_f32(m, TN("ln1.bias"), Hd);
        E->wfc1 = up_f32(m, TN("fc1.weight"), (int64_t)m->enh_inter * Hd);
        E->bfc1 = up_f32(m, TN("fc1.bias"), m->enh_inter);
        E->wfc2 = up_f32(m, TN("fc2.weight"), (int64_t)Hd * m->enh_inter);
        E->bfc2 = up_f32(m, TN("fc2.bias"), Hd);
        E->ln2w = up_f32(m, TN("ln2.weight"), Hd);
        E->ln2b = up_f32(m, TN("ln2.bias"), Hd);
#undef TN
    }

    m->h_st_lnw  = host_f32(m, "state.proj.0.weight", m->state_dim);
    m->h_st_lnb  = host_f32(m, "state.proj.0.bias", m->state_dim);
    m->h_st_fc1w = host_f32(m, "state.proj.1.weight", (int64_t)Hd * m->state_dim);
    m->h_st_fc1b = host_f32(m, "state.proj.1.bias", Hd);
    m->h_st_fc2w = host_f32(m, "state.proj.4.weight", (int64_t)m->n_state_tok * Hd * Hd);
    m->h_st_fc2b = host_f32(m, "state.proj.4.bias", (int64_t)m->n_state_tok * Hd);
    m->h_st_pos  = host_f32(m, "state.proj.position", (int64_t)m->n_state_tok * Hd);
    m->h_st_outw = host_f32(m, "state.proj.output_norm.weight", Hd);
    m->h_st_outb = host_f32(m, "state.proj.output_norm.bias", Hd);

    m->act_q = up_f32(m, "act.q.weight", (int64_t)m->horizon * Hd);
    m->dec = calloc((size_t)m->dec_layers, sizeof(tv_dec));
    for (int i = 0; i < m->dec_layers; ++i) {
        tv_dec *D = &m->dec[i];
#define DN(s) (snprintf(a, sizeof a, "act.dec.%d.%s", i, s), a)
        D->ln1w  = up_f32(m, DN("ln1.weight"), Hd);
        D->ln1b  = up_f32(m, DN("ln1.bias"), Hd);
        D->wsqkv = up_f32(m, DN("self_qkv.weight"), (int64_t)3 * Hd * Hd);
        D->bsqkv = up_f32(m, DN("self_qkv.bias"), 3 * Hd);
        D->wso   = up_f32(m, DN("self_out.weight"), (int64_t)Hd * Hd);
        D->bso   = up_f32(m, DN("self_out.bias"), Hd);
        D->ln2w  = up_f32(m, DN("ln2.weight"), Hd);
        D->ln2b  = up_f32(m, DN("ln2.bias"), Hd);
        D->wcqkv = up_f32(m, DN("cross_qkv.weight"), (int64_t)3 * Hd * Hd);
        D->bcqkv = up_f32(m, DN("cross_qkv.bias"), 3 * Hd);
        D->wco   = up_f32(m, DN("cross_out.weight"), (int64_t)Hd * Hd);
        D->bco   = up_f32(m, DN("cross_out.bias"), Hd);
        D->ln3w  = up_f32(m, DN("ln3.weight"), Hd);
        D->ln3b  = up_f32(m, DN("ln3.bias"), Hd);
        D->wfc1  = up_f32(m, DN("fc1.weight"), (int64_t)m->dec_inter * Hd);
        D->bfc1  = up_f32(m, DN("fc1.bias"), m->dec_inter);
        D->wfc2  = up_f32(m, DN("fc2.weight"), (int64_t)Hd * m->dec_inter);
        D->bfc2  = up_f32(m, DN("fc2.bias"), Hd);
#undef DN
    }
    m->ap0w = up_f32(m, "act.proj.0.weight", (int64_t)m->head_mid * Hd);
    m->ap0b = up_f32(m, "act.proj.0.bias", m->head_mid);
    m->ap1w = up_f32(m, "act.proj.1.weight", (int64_t)m->head_mid * m->head_mid);
    m->ap1b = up_f32(m, "act.proj.1.bias", m->head_mid);
    m->ap2w = up_f32(m, "act.proj.2.weight", (int64_t)m->action_dim * m->head_mid);
    m->ap2b = up_f32(m, "act.proj.2.bias", m->action_dim);

    /*
     * DINOv3 axial RoPE (as vla.cpp's upload_rope_tables): patch centres in
     * [-1, 1] per axis, hd / 4 periods theta^(4 i / hd), angles [h, w, h, w]
     * across the head; identity rows for the CLS and register tokens. One copy
     * per view, so the tables line up with the views' stacked rows.
     */
    const int hd = 64, q4 = hd / 4, T = m->seq;
    float *cs = malloc((size_t)m->views * T * hd * 4), *sn = malloc((size_t)m->views * T * hd * 4);
    for (int t = 0; t < T; ++t) {
        float *cr = cs + (size_t)t * hd, *sr = sn + (size_t)t * hd;
        for (int j = 0; j < hd; ++j) {
            cr[j] = 1.f;
            sr[j] = 0.f;
        }
        if (t < N_PRE)
            continue;
        const int p = t - N_PRE;
        const float h = 2.0f * ((float)(p / m->grid) + 0.5f) / (float)m->grid - 1.0f;
        const float w = 2.0f * ((float)(p % m->grid) + 0.5f) / (float)m->grid - 1.0f;
        for (int i = 0; i < q4; ++i) {
            const float period = powf(m->rope_theta, 4.0f * (float)i / (float)hd);
            const float ah = 6.28318530717958647692f * h / period;
            const float aw = 6.28318530717958647692f * w / period;
            for (int blk = 0; blk < 4; ++blk) {
                const float an = (blk % 2 == 0) ? ah : aw;
                cr[blk * q4 + i] = cosf(an);
                sr[blk * q4 + i] = sinf(an);
            }
        }
    }
    for (int v = 1; v < m->views; ++v) {
        memcpy(cs + (size_t)v * T * hd, cs, (size_t)T * hd * 4);
        memcpy(sn + (size_t)v * T * hd, sn, (size_t)T * hd * 4);
    }
    m->d_cs = up(cs, (int64_t)m->views * T * hd);
    m->d_sn = up(sn, (int64_t)m->views * T * hd);
    free(cs);
    free(sn);
}

static void alloc_activations(tv_model *m) {
    const int V = m->views, D = m->vit_dim, Hd = m->hidden, FD = m->fus_dim;
    const int rows = V * m->seq, vs = V * m->np, lt = m->lt;
    const int M = vs + lt + m->n_state_tok;
    const size_t img = (size_t)m->side * m->side * 3;
    m->d_rgb   = dmalloc((size_t)V * img);
    m->d_rgbf  = dmalloc((size_t)V * img * 4);
    m->d_pxf32 = dmalloc(VLA_MAX_VIEWS * sizeof(int));
    m->d_chw   = dmalloc((size_t)V * img * 4);
    m->d_cols  = dmalloc((size_t)vs * 3 * m->patch * m->patch * 4);
    m->d_x     = dmalloc((size_t)rows * D * 4);
    m->d_qkv   = dmalloc((size_t)rows * 3 * D * 4);
    m->d_big   = dmalloc((size_t)rows * m->vit_inter * 4);
    m->d_xb    = dmalloc((size_t)rows * m->vit_inter * 2);
    m->d_attnb = dmalloc((size_t)rows * D * 2);
    m->d_vf    = dmalloc((size_t)vs * D * 4);
    m->d_v768  = dmalloc((size_t)vs * D * 4);
    m->d_vp1   = dmalloc((size_t)vs * (size_t)need_t(m, "vit_proj.mlp.0.weight")->ne[1] * 4);
    m->d_mem   = dmalloc((size_t)M * Hd * 4);
    m->d_vn    = dmalloc((size_t)vs * Hd * 4);
    m->d_lnm   = dmalloc((size_t)lt * Hd * 4);
    m->d_vproj = dmalloc((size_t)vs * 2 * FD * 4);
    m->d_lproj = dmalloc((size_t)lt * 2 * FD * 4);
    m->d_dv    = dmalloc((size_t)vs * FD * 4);
    m->d_dl    = dmalloc((size_t)lt * FD * 4);
    m->d_tv    = dmalloc((size_t)vs * Hd * 4);
    m->d_tl    = dmalloc((size_t)lt * Hd * 4);
    m->d_eqkv  = dmalloc((size_t)lt * 3 * Hd * 4);
    m->d_eatt  = dmalloc((size_t)lt * Hd * 4);
    m->d_eh    = dmalloc((size_t)lt * m->enh_inter * 4);
    m->d_et    = dmalloc((size_t)lt * Hd * 4);
    m->d_lang0 = dmalloc((size_t)lt * Hd * 4);
    m->d_fus_mask = dmalloc((size_t)lt * 4);
    m->d_enh_mask = dmalloc((size_t)lt * lt * 4);
    const int H = m->horizon;
    m->d_a    = dmalloc((size_t)H * Hd * 4);
    m->d_an   = dmalloc((size_t)H * Hd * 4);
    m->d_dqkv = dmalloc((size_t)H * 3 * Hd * 4);
    m->d_datt = dmalloc((size_t)H * Hd * 4);
    m->d_dq   = dmalloc((size_t)H * Hd * 4);
    m->d_dkv  = dmalloc((size_t)M * 2 * Hd * 4);
    m->d_dh   = dmalloc((size_t)H * m->dec_inter * 4);
    m->d_t    = dmalloc((size_t)H * Hd * 4);
    m->d_p0   = dmalloc((size_t)H * m->head_mid * 4);
    m->d_p1   = dmalloc((size_t)H * m->head_mid * 4);
    m->d_act  = dmalloc((size_t)H * m->action_dim * 4);
    const int B = m->bert_dim;
    m->d_bt    = dmalloc((size_t)lt * B * 4);
    m->d_bqkv  = dmalloc((size_t)lt * 3 * B * 4);
    m->d_batt  = dmalloc((size_t)lt * B * 4);
    m->d_bh    = dmalloc((size_t)lt * m->bert_inter * 4);
    m->d_btmp  = dmalloc((size_t)lt * B * 4);
    m->d_bmask = dmalloc((size_t)lt * lt * 4);
    size_t ws = (size_t)m->fus_heads * vs * lt;
    const size_t cand[4] = { (size_t)m->dec_heads * H * M, (size_t)m->dec_heads * H * H,
                             (size_t)m->bert_heads * lt * lt, (size_t)m->enh_heads * lt * lt };
    for (int i = 0; i < 4; ++i)
        ws = cand[i] > ws ? cand[i] : ws;
    m->ws_floats = ws;
    m->d_ws = dmalloc(ws * 4);
}

tv_model *tv_model_load(const char *path, int max_views, const vla_hip_opts *opts) {
    tv_model *m = calloc(1, sizeof(*m));
    if (opts)
        m->opts = *opts;
    if (gguf_open(&m->g, path)) {
        free(m);
        return NULL;
    }
    if (!vk_have_wmma()) {
        fprintf(stderr, "vla-hip: TurboVLA needs the WMMA GEMMs (gfx11 / gfx12)\n");
        exit(2);
    }
    CHECK_HIP(hipStreamCreateWithFlags(&m->stream, hipStreamNonBlocking));
    for (int i = 0; i < 4; ++i)
        CHECK_HIP(hipEventCreate(&m->ev[i]));
    load_config(m);
    if (max_views != m->views)
        fprintf(stderr, "vla-hip: TurboVLA takes %d views (agentview, wrist)\n", m->views);
    load_weights(m);
    alloc_activations(m);
    CHECK_HIP(hipDeviceSynchronize());
    return m;
}

void tv_model_get_dims(const tv_model *m, vla_hip_dims *d) {
    d->chunk           = m->horizon;
    d->max_action_dim  = m->action_dim;
    d->real_action_dim = m->action_dim;
    d->max_state_dim   = m->state_dim;
    d->image_side      = m->side;
    d->num_steps       = 1;
}

/* ---------------------------------------------------------------------------- */

static void run_vision(tv_model *m) {
    hipStream_t s = m->stream;
    const int V = m->views, D = m->vit_dim, T = m->seq, P = m->np, rows = V * T;
    const int pd = 3 * m->patch * m->patch, inter = m->vit_inter;
    const size_t img = (size_t)m->side * m->side * 3;
    static const float mean[3] = { 0.485f, 0.456f, 0.406f }, sd[3] = { 0.229f, 0.224f, 0.225f };

    for (int v = 0; v < V; ++v) {
        vk_px_to_chw_norm(m->d_rgb + v * img, m->d_rgbf + v * img, m->d_pxf32 + v,
                          m->d_chw + v * img, m->side, mean, sd, s);
        vk_im2col_patch(m->d_chw + v * img, m->d_cols + (size_t)v * P * pd, m->side, m->patch, s);
        float *xv = m->d_x + (size_t)v * T * D;
        vk_copy2d(m->prefix, D, xv, D, N_PRE, D, s);
        gf(m, m->patch_w, m->d_cols + (size_t)v * P * pd, pd, xv + (size_t)N_PRE * D, D, D, pd, P,
           m->patch_b, VK_F32_BIAS);
    }
    const int64_t zq = (int64_t)T * 3 * D, zo = (int64_t)T * D;
    for (int l = 0; l < m->vit_layers; ++l) {
        const tv_vit *L = &m->vit[l];
        vk_layernorm(m->d_x, L->ln1w, L->ln1b, NULL, m->d_xb, rows, D, LN_EPS, s);
        if (vk_gemm_packed_wide_rope2d(L->wqkv, m->d_xb, D, m->d_qkv, 3 * D, 3 * D, D, rows,
                                       L->bqkv, m->d_cs, m->d_sn, 2 * D, s)) {
            vit_gemm(m, L->wqkv, m->d_xb, D, m->d_qkv, 3 * D, 3 * D, D, rows, 0.f, L->bqkv);
            vk_rope2d_qk(m->d_qkv, 3 * D, m->d_cs, m->d_sn, rows, D, 64, s);
        }
        if (vk_attn_f32(m->d_qkv, 3 * D, m->d_qkv + D, 3 * D, m->d_qkv + 2 * D, 3 * D, m->d_attnb,
                        D, T, T, m->vit_heads, m->vit_heads, 64, 0.125f, 0, V, zq, zq, zo, s)) {
            fprintf(stderr, "vla-hip: ViT attention (T=%d) unsupported\n", T);
            exit(3);
        }
        vit_gemm(m, L->wo, m->d_attnb, D, m->d_x, D, D, D, rows, 1.f, L->bo);
        vk_layernorm(m->d_x, L->ln2w, L->ln2b, NULL, m->d_xb, rows, D, LN_EPS, s);
        vit_gemm(m, L->wfc1, m->d_xb, D, m->d_big, inter, inter, D, rows, 0.f, NULL);
        vk_bias_gelu_erf_bf16(m->d_big, L->bfc1, m->d_xb, rows, inter, s);
        vit_gemm(m, L->wfc2, m->d_xb, inter, m->d_x, D, D, inter, rows, 1.f, L->bfc2);
    }
    /* hidden_states[-1] after DINOv3's final norm, without the CLS and registers */
    for (int v = 0; v < V; ++v)
        vk_layernorm(m->d_x + ((size_t)v * T + N_PRE) * D, m->vnw, m->vnb,
                     m->d_vf + (size_t)v * P * D, NULL, P, D, LN_EPS, s);

    /* VisionProjection, then one learned embedding per camera, into mem's first rows */
    const int Hd = m->hidden, vs = V * P;
    const int vpm = (int)need_t(m, "vit_proj.mlp.0.weight")->ne[1];
    vk_layernorm(m->d_vf, m->vp_inw, m->vp_inb, m->d_v768, NULL, vs, D, LN_EPS, s);
    gf(m, m->vp_fc1w, m->d_v768, D, m->d_vp1, vpm, vpm, D, vs, m->vp_fc1b, VK_F32_BIAS);
    vk_gelu_erf_f32(m->d_vp1, vs, vpm, vpm, s);
    gf(m, m->vp_skip, m->d_vf, D, m->d_mem, Hd, Hd, D, vs, NULL, VK_F32_STORE);
    gf_res(m, m->vp_fc2w, m->d_vp1, vpm, m->d_mem, Hd, vpm, vs, m->vp_fc2b, m->d_tv);
    vk_layernorm(m->d_mem, m->vp_outw, m->vp_outb, m->d_mem, NULL, vs, Hd, LN_EPS, s);
    for (int v = 0; v < V; ++v)
        vk_bias(m->d_mem + (size_t)v * P * Hd, m->view_emb + (size_t)v * Hd, P, Hd, Hd, s);
}

static void run_fusion(tv_model *m) {
    hipStream_t s = m->stream;
    const int Hd = m->hidden, FD = m->fus_dim, fh = m->fus_heads, fhd = FD / fh;
    const int vs = m->views * m->np, lt = m->lt, eh = Hd / m->enh_heads;
    float *v = m->d_mem, *lang = m->d_mem + (size_t)vs * Hd;
    vk_copy2d(m->d_lang0, Hd, lang, Hd, lt, Hd, s);
    for (int i = 0; i < m->fus_layers; ++i) {
        const tv_fus *F = &m->fus[i];
        vk_layernorm(v, F->nvw, F->nvb, m->d_vn, NULL, vs, Hd, LN_EPS, s);
        vk_layernorm(lang, F->nlw, F->nlb, m->d_lnm, NULL, lt, Hd, LN_EPS, s);
        gf(m, F->wv, m->d_vn, Hd, m->d_vproj, 2 * FD, 2 * FD, Hd, vs, F->bv, VK_F32_BIAS);
        gf(m, F->wl, m->d_lnm, Hd, m->d_lproj, 2 * FD, 2 * FD, Hd, lt, F->bl, VK_F32_BIAS);
        /* only vision queries mask padded language keys */
        attn(m, m->d_vproj, 2 * FD, m->d_lproj, 2 * FD, m->d_lproj + FD, 2 * FD, m->d_fus_mask, 0,
             m->d_dv, FD, vs, lt, fh, fhd);
        attn(m, m->d_lproj, 2 * FD, m->d_vproj, 2 * FD, m->d_vproj + FD, 2 * FD, NULL, 0, m->d_dl,
             FD, lt, vs, fh, fhd);
        /* residual_style "normalized": the gated deltas land on the normed tokens */
        gf(m, F->wov, m->d_dv, FD, m->d_tv, Hd, Hd, FD, vs, NULL, VK_F32_STORE);
        vk_bias_gate_res(v, m->d_vn, m->d_tv, F->bov, F->gv, vs, Hd, s);
        gf(m, F->wol, m->d_dl, FD, m->d_tl, Hd, Hd, FD, lt, NULL, VK_F32_STORE);
        vk_bias_gate_res(lang, m->d_lnm, m->d_tl, F->bol, F->gl, lt, Hd, s);

        /* text enhancer: post-norm, ReLU, the sub-sentence mask */
        const tv_enc *E = &m->enh[i];
        gf(m, E->wqkv, lang, Hd, m->d_eqkv, 3 * Hd, 3 * Hd, Hd, lt, E->bqkv, VK_F32_BIAS);
        attn(m, m->d_eqkv, 3 * Hd, m->d_eqkv + Hd, 3 * Hd, m->d_eqkv + 2 * Hd, 3 * Hd,
             m->d_enh_mask, lt, m->d_eatt, Hd, lt, lt, m->enh_heads, eh);
        gf_res(m, E->wo, m->d_eatt, Hd, lang, Hd, Hd, lt, E->bo, m->d_et);
        vk_layernorm(lang, E->ln1w, E->ln1b, lang, NULL, lt, Hd, LN_EPS, s);
        gf(m, E->wfc1, lang, Hd, m->d_eh, m->enh_inter, m->enh_inter, Hd, lt, E->bfc1,
           VK_F32_BIAS_RELU);
        gf_res(m, E->wfc2, m->d_eh, m->enh_inter, lang, Hd, m->enh_inter, lt, E->bfc2, m->d_et);
        vk_layernorm(lang, E->ln2w, E->ln2b, lang, NULL, lt, Hd, LN_EPS, s);
    }
}

static void run_decoder(tv_model *m) {
    hipStream_t s = m->stream;
    const int Hd = m->hidden, H = m->horizon, nh = m->dec_heads, dhd = Hd / nh;
    const int M = m->views * m->np + m->lt + m->n_state_tok;
    vk_copy2d(m->act_q, Hd, m->d_a, Hd, H, Hd, s);
    for (int l = 0; l < m->dec_layers; ++l) {
        const tv_dec *L = &m->dec[l];
        vk_layernorm(m->d_a, L->ln1w, L->ln1b, m->d_an, NULL, H, Hd, LN_EPS, s);
        gf(m, L->wsqkv, m->d_an, Hd, m->d_dqkv, 3 * Hd, 3 * Hd, Hd, H, L->bsqkv, VK_F32_BIAS);
        attn(m, m->d_dqkv, 3 * Hd, m->d_dqkv + Hd, 3 * Hd, m->d_dqkv + 2 * Hd, 3 * Hd, NULL, 0,
             m->d_datt, Hd, H, H, nh, dhd);
        gf_res(m, L->wso, m->d_datt, Hd, m->d_a, Hd, Hd, H, L->bso, m->d_t);

        /* in_proj is [W_q; W_k; W_v]: Q rows for the queries, K and V rows for the memory */
        vk_layernorm(m->d_a, L->ln2w, L->ln2b, m->d_an, NULL, H, Hd, LN_EPS, s);
        gf(m, L->wcqkv, m->d_an, Hd, m->d_dq, Hd, Hd, Hd, H, L->bcqkv, VK_F32_BIAS);
        gf(m, L->wcqkv + (size_t)Hd * Hd, m->d_mem, Hd, m->d_dkv, 2 * Hd, 2 * Hd, Hd, M,
           L->bcqkv + Hd, VK_F32_BIAS);
        attn(m, m->d_dq, Hd, m->d_dkv, 2 * Hd, m->d_dkv + Hd, 2 * Hd, NULL, 0, m->d_datt, Hd, H, M,
             nh, dhd);
        gf_res(m, L->wco, m->d_datt, Hd, m->d_a, Hd, Hd, H, L->bco, m->d_t);

        vk_layernorm(m->d_a, L->ln3w, L->ln3b, m->d_an, NULL, H, Hd, LN_EPS, s);
        gf(m, L->wfc1, m->d_an, Hd, m->d_dh, m->dec_inter, m->dec_inter, Hd, H, L->bfc1,
           VK_F32_BIAS_RELU);
        gf_res(m, L->wfc2, m->d_dh, m->dec_inter, m->d_a, Hd, m->dec_inter, H, L->bfc2, m->d_t);
    }
    gf(m, m->ap0w, m->d_a, Hd, m->d_p0, m->head_mid, m->head_mid, Hd, H, m->ap0b,
       VK_F32_BIAS_RELU);
    gf(m, m->ap1w, m->d_p0, m->head_mid, m->d_p1, m->head_mid, m->head_mid, m->head_mid, H,
       m->ap1b, VK_F32_BIAS_RELU);
    gf(m, m->ap2w, m->d_p1, m->head_mid, m->d_act, m->action_dim, m->action_dim, m->head_mid, H,
       m->ap2b, VK_F32_BIAS);
    vk_tanh_f32(m->d_act, (int64_t)H * m->action_dim, s);
}

static void run_forward(tv_model *m, int timed) {
    if (timed) CHECK_HIP(hipEventRecord(m->ev[0], m->stream));
    run_vision(m);
    if (timed) CHECK_HIP(hipEventRecord(m->ev[1], m->stream));
    run_fusion(m);
    if (timed) CHECK_HIP(hipEventRecord(m->ev[2], m->stream));
    run_decoder(m);
    if (timed) CHECK_HIP(hipEventRecord(m->ev[3], m->stream));
}

/* ---------------------------------------------------------------------------- */

/*
 * The ACT decoder attends every text row, padding included, so the padded
 * length is part of the output: the checkpoint's own length for a training
 * instruction, max_text_length for others, the caller's when it sends
 * trailing [PAD] tokens (vla.cpp's text_len).
 */
static int text_len(const tv_model *m, const int32_t *ids, int n) {
    int core = n;
    while (core > 0 && ids[core - 1] == m->pad_id)
        --core;
    if (core < n)
        return n;
    for (int i = 0; i < m->n_groups; ++i)
        if (m->groups[i].n == n && !memcmp(m->groups[i].ids, ids, (size_t)n * 4))
            return m->groups[i].pad_to;
    return m->lt;
}

static int is_split(const tv_model *m, int32_t id) {
    return id == m->cls_id || id == m->sep_id || id == m->period_id || id == m->question_id;
}

/*
 * BERT over the padded instruction (vla.cpp's build_text), the masks the
 * fusion and the enhancers read, and the text projection into d_lang0.
 * Runs eagerly, outside the graph, whenever the tokens change.
 */
static void run_text(tv_model *m, const int32_t *tokens, int n_tokens) {
    hipStream_t s = m->stream;
    const int L = text_len(m, tokens, n_tokens), lt = m->lt, B = m->bert_dim, Hd = m->hidden;
    int32_t *ids = malloc((size_t)L * 4), *pos = calloc((size_t)L, 4);
    for (int i = 0; i < L; ++i)
        ids[i] = i < n_tokens ? tokens[i] : m->pad_id;

    /*
     * The released BERT wrapper splits at [CLS], [SEP], '.' and '?': a token
     * attends only inside its sub-sentence and its position restarts there;
     * tokens outside any span see only themselves at position 0.
     */
    uint8_t *allowed = calloc((size_t)L * L, 1);
    for (int i = 0; i < L; ++i)
        allowed[(size_t)i * L + i] = 1;
    int prev = 0;
    for (int col = 0; col < L; ++col) {
        if (!is_split(m, ids[col]))
            continue;
        if (col != 0 && col != L - 1)
            for (int q = prev + 1; q <= col; ++q) {
                pos[q] = q - prev - 1;
                for (int k = prev + 1; k <= col; ++k)
                    allowed[(size_t)q * L + k] = 1;
            }
        prev = col;
    }
    float *bmask = malloc((size_t)L * L * 4), *emask = malloc((size_t)lt * lt * 4);
    float *fmask = malloc((size_t)lt * 4), *emb = malloc((size_t)L * B * 4);
    for (int i = 0; i < lt * lt; ++i)
        emask[i] = -INFINITY;
    for (int q = 0; q < L; ++q)
        for (int k = 0; k < L; ++k) {
            bmask[(size_t)q * L + k] = allowed[(size_t)q * L + k] ? 0.f : -INFINITY;
            emask[(size_t)q * lt + k] = bmask[(size_t)q * L + k];
        }
    for (int q = L; q < lt; ++q)
        emask[(size_t)q * lt + q] = 0.f;
    for (int k = 0; k < lt; ++k)
        fmask[k] = (k < L && ids[k] != m->pad_id) ? 0.f : -INFINITY;
    for (int t = 0; t < L; ++t) {
        const float *w = m->word_emb + (size_t)ids[t] * B, *p = m->pos_emb + (size_t)pos[t] * B;
        for (int c = 0; c < B; ++c)
            emb[(size_t)t * B + c] = (w[c] + p[c]) + m->type_emb[c];
    }
    CHECK_HIP(hipMemcpyAsync(m->d_bt, emb, (size_t)L * B * 4, hipMemcpyHostToDevice, s));
    CHECK_HIP(hipMemcpyAsync(m->d_bmask, bmask, (size_t)L * L * 4, hipMemcpyHostToDevice, s));
    CHECK_HIP(hipMemcpyAsync(m->d_enh_mask, emask, (size_t)lt * lt * 4, hipMemcpyHostToDevice, s));
    CHECK_HIP(hipMemcpyAsync(m->d_fus_mask, fmask, (size_t)lt * 4, hipMemcpyHostToDevice, s));

    vk_layernorm(m->d_bt, m->emb_lnw, m->emb_lnb, m->d_bt, NULL, L, B, BERT_EPS, s);
    const int hd = B / m->bert_heads;
    for (int l = 0; l < m->bert_layers; ++l) {
        const tv_enc *E = &m->bert[l];
        gf(m, E->wqkv, m->d_bt, B, m->d_bqkv, 3 * B, 3 * B, B, L, E->bqkv, VK_F32_BIAS);
        attn(m, m->d_bqkv, 3 * B, m->d_bqkv + B, 3 * B, m->d_bqkv + 2 * B, 3 * B, m->d_bmask, L,
             m->d_batt, B, L, L, m->bert_heads, hd);
        gf_res(m, E->wo, m->d_batt, B, m->d_bt, B, B, L, E->bo, m->d_btmp);
        vk_layernorm(m->d_bt, E->ln1w, E->ln1b, m->d_bt, NULL, L, B, BERT_EPS, s);
        gf(m, E->wfc1, m->d_bt, B, m->d_bh, m->bert_inter, m->bert_inter, B, L, E->bfc1,
           VK_F32_BIAS);
        vk_gelu_erf_f32(m->d_bh, L, m->bert_inter, m->bert_inter, s);
        gf_res(m, E->wfc2, m->d_bh, m->bert_inter, m->d_bt, B, m->bert_inter, L, E->bfc2,
               m->d_btmp);
        vk_layernorm(m->d_bt, E->ln2w, E->ln2b, m->d_bt, NULL, L, B, BERT_EPS, s);
    }
    gf(m, m->tp_w, m->d_bt, B, m->d_lang0, Hd, Hd, B, L, m->tp_b, VK_F32_BIAS);
    if (L < lt) {
        /* rows past the padded length are zeros the projection turns into its bias */
        CHECK_HIP(hipMemsetAsync(m->d_lang0 + (size_t)L * Hd, 0, (size_t)(lt - L) * Hd * 4, s));
        vk_bias(m->d_lang0 + (size_t)L * Hd, m->tp_b, lt - L, Hd, Hd, s);
    }
    CHECK_HIP(hipStreamSynchronize(s));
    free(ids); free(pos); free(allowed); free(bmask); free(emask); free(fmask); free(emb);
}

static void layernorm_host(const float *x, const float *w, const float *b, float *y, int n) {
    float sum = 0.f, var = 0.f;
    for (int i = 0; i < n; ++i)
        sum += x[i];
    const float mean = sum / (float)n;
    for (int i = 0; i < n; ++i)
        var += (x[i] - mean) * (x[i] - mean);
    const float sc = 1.0f / sqrtf(var / (float)n + LN_EPS);
    for (int i = 0; i < n; ++i)
        y[i] = ((x[i] - mean) * sc) * w[i] + b[i];
}

/* State tokens: LayerNorm, MLP to num_state_tokens * hidden, + position, norm. */
static void state_tokens(const tv_model *m, const float *state, float *out) {
    const int S = m->state_dim, Hd = m->hidden, NT = m->n_state_tok;
    float sn[64], h1[1024], h2[4096], t[1024];
    layernorm_host(state, m->h_st_lnw, m->h_st_lnb, sn, S);
    for (int o = 0; o < Hd; ++o) {
        float acc = 0.f;
        for (int i = 0; i < S; ++i)
            acc += m->h_st_fc1w[(size_t)o * S + i] * sn[i];
        const float x = acc + m->h_st_fc1b[o];
        h1[o] = 0.5f * x * (1.0f + erff(x * 0.70710678118654752440084436210484f));
    }
    for (int o = 0; o < NT * Hd; ++o) {
        float acc = 0.f;
        for (int i = 0; i < Hd; ++i)
            acc += m->h_st_fc2w[(size_t)o * Hd + i] * h1[i];
        h2[o] = acc + m->h_st_fc2b[o];
    }
    for (int k = 0; k < NT; ++k) {
        for (int c = 0; c < Hd; ++c)
            t[c] = h2[k * Hd + c] + m->h_st_pos[k * Hd + c];
        layernorm_host(t, m->h_st_outw, m->h_st_outb, out + (size_t)k * Hd, Hd);
    }
}

static int upload_inputs(tv_model *m, const vla_inputs_host *in) {
    hipStream_t s = m->stream;
    const size_t img = (size_t)m->side * m->side * 3;
    for (int v = 0; v < m->views; ++v) {
        m->h_pxf32[v] = in->images_f32[v] != NULL;
        if (m->h_pxf32[v])
            CHECK_HIP(hipMemcpyAsync(m->d_rgbf + v * img, in->images_f32[v], img * 4,
                                     hipMemcpyHostToDevice, s));
        else if (in->images[v])
            CHECK_HIP(hipMemcpyAsync(m->d_rgb + v * img, in->images[v], img,
                                     hipMemcpyHostToDevice, s));
        else {
            fprintf(stderr, "vla-hip: view %d has no pixels\n", v);
            return -1;
        }
    }
    CHECK_HIP(hipMemcpyAsync(m->d_pxf32, m->h_pxf32, (size_t)m->views * sizeof(int),
                             hipMemcpyHostToDevice, s));
    float state[64] = { 0 }, tok[2 * 1024];
    for (int i = 0; i < in->n_state && i < m->state_dim; ++i)
        state[i] = in->state[i];
    state_tokens(m, state, tok);
    const size_t off = (size_t)(m->views * m->np + m->lt) * m->hidden;
    CHECK_HIP(hipMemcpyAsync(m->d_mem + off, tok, (size_t)m->n_state_tok * m->hidden * 4,
                             hipMemcpyHostToDevice, s));
    CHECK_HIP(hipStreamSynchronize(s));
    return 0;
}

static hipGraphExec_t capture_graph(tv_model *m) {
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

int tv_model_predict(tv_model *m, const vla_inputs_host *in, float *actions, vla_hip_stats *st) {
    const double t0 = vla_now_ms();
    if (in->n_views != m->views || in->side != m->side) {
        fprintf(stderr, "vla-hip: %d views of %d px; TurboVLA takes %d views of %d px\n",
                in->n_views, in->side, m->views, m->side);
        return -1;
    }
    if (in->n_tokens < 1 || in->n_tokens > m->lt) {
        fprintf(stderr, "vla-hip: %d tokens; TurboVLA takes 1..%d\n", in->n_tokens, m->lt);
        return -1;
    }
    for (int i = 0; i < in->n_tokens; ++i)
        if (in->tokens[i] < 0 || in->tokens[i] >= m->vocab) {
            fprintf(stderr, "vla-hip: token %d out of vocab\n", in->tokens[i]);
            return -1;
        }
    memset(st, 0, sizeof(*st));
    if (!m->cur_ids || m->cur_n != in->n_tokens ||
        memcmp(m->cur_ids, in->tokens, (size_t)in->n_tokens * 4)) {
        const double tt = vla_now_ms();
        run_text(m, in->tokens, in->n_tokens);
        free(m->cur_ids);
        m->cur_ids = malloc((size_t)in->n_tokens * 4);
        memcpy(m->cur_ids, in->tokens, (size_t)in->n_tokens * 4);
        m->cur_n = in->n_tokens;
        st->ms_prefix += vla_now_ms() - tt;
    }
    if (upload_inputs(m, in))
        return -1;

    if (m->opts.use_graph && !m->opts.phase_timing && !m->graph) {
        run_forward(m, 0);
        CHECK_HIP(hipStreamSynchronize(m->stream));
        m->graph = capture_graph(m);
        if (!m->graph) {
            fprintf(stderr, "vla-hip: graph capture failed; running eagerly\n");
            (void)hipGetLastError();
            m->opts.use_graph = 0;
        }
    }
    if (m->opts.use_graph && !m->opts.phase_timing && m->graph) {
        CHECK_HIP(hipGraphLaunch(m->graph, m->stream));
        st->used_graph = 1;
    } else {
        run_forward(m, m->opts.phase_timing);
    }
    const size_t n = (size_t)m->horizon * m->action_dim;
    CHECK_HIP(hipMemcpyAsync(actions, m->d_act, n * 4, hipMemcpyDeviceToHost, m->stream));
    CHECK_HIP(hipStreamSynchronize(m->stream));
    if (m->opts.phase_timing && !st->used_graph) {
        float a, b, c;
        hipEventElapsedTime(&a, m->ev[0], m->ev[1]);
        hipEventElapsedTime(&b, m->ev[1], m->ev[2]);
        hipEventElapsedTime(&c, m->ev[2], m->ev[3]);
        st->ms_vision = a;
        st->ms_prefix += b;
        st->ms_denoise = c;
    }
    st->ms_total = vla_now_ms() - t0;
    return 0;
}

void tv_model_free(tv_model *m) {
    if (!m)
        return;
    if (m->graph)
        hipGraphExecDestroy(m->graph);
    hipStreamDestroy(m->stream);
    gguf_close(&m->g);
    for (int i = 0; i < m->n_groups; ++i)
        free(m->groups[i].ids);
    free(m->groups);
    free(m->vit); free(m->bert); free(m->enh); free(m->fus); free(m->dec);
    free(m->h_st_lnw); free(m->h_st_lnb); free(m->h_st_fc1w); free(m->h_st_fc1b);
    free(m->h_st_fc2w); free(m->h_st_fc2b); free(m->h_st_pos); free(m->h_st_outw);
    free(m->h_st_outb); free(m->cur_ids);
    free(m);
}
