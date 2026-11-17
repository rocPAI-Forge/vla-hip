/*
 * VLA-Adapter on HIP, as vla.cpp runs it (src/models/vla_adapter.cpp and
 * src/modules/dual_tower.h): DINOv2 (CLS + 4 registers, LayerScale) and
 * SigLIP-SO400M over each 224 px view, a three-layer projector into
 * Qwen2.5-0.5B, whose 24 layers run over [BOS, vision, prompt, 64 action
 * queries, stop]; then 24 Bridge-Attention blocks, block i reading LM layer
 * i's output (the last block its final norm), over an 8-step action chunk.
 * One forward pass, no denoising.
 *
 * Numeric contract as vla.cpp's CPU path on this BF16 GGUF: BF16 weights
 * times BF16 activations (rounded to nearest even) with f32 accumulation;
 * norms, RoPE, softmax, attention and the residual streams in f32. Where a
 * tower's head dim is 72 (SigLIP) its attention runs on fp16 WMMA, as pi0.5's.
 */
#include "vla_adapter_internal.h"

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

#define N_PRE 5 /* DINOv2's CLS + 4 registers */
#define N_GRAPHS 8

typedef struct {
    uint16_t *wqkv, *wo, *wfc1, *wfc2; /* packed bf16; fc1 rows / fc2 columns padded to n1 */
    float *bqkv, *bo, *bfc1, *bfc2, *ln1w, *ln1b, *ln2w, *ln2b, *ls1, *ls2;
} va_vit;

typedef struct {
    int hidden, layers, heads, hd, inter, n1; /* n1: inter rounded up to 128 */
    va_vit *blk;
    float *patch_w, *patch_b, *pos, *prefix; /* prefix: DINOv2's CLS + registers */
} va_tower;

typedef struct {
    uint16_t *wqkv, *wo, *wgu, *wdown;
    float *bqkv, *ln_in, *ln_post;
} va_lm;

typedef struct {
    uint16_t *whx, *wad, *wt, *wo, *wfl; /* [q; k_self; v_self], [k_ad; v_ad], [k_task; v_task] */
    float *bhx, *bad, *bt, *bo, *bfl, *flnw, *flnb;
    float rg;                             /* tanh(gating) */
} va_head;

typedef struct {
    int views, nprompt;
    hipGraphExec_t ge;
} va_graph;

struct va_model {
    vla_hip_opts opts;
    gguf_file g;
    hipStream_t stream;
    hipEvent_t ev[4];

    /* config */
    int side, patch, np, max_views;
    float ln_eps, rms_eps, rope_base, head_rope_base, head_ln_eps;
    int vdim, proj_mid;
    int H, L, nq, nkv, hd, inter, vocab;
    int chunk, action_dim, proprio, ntok, nblk, hheads, hhd, stop_id;
    int max_seq;

    /* weights */
    va_tower dino, sig;
    uint16_t *pj1, *pj2, *pj3;
    float *pj1b, *pj2b, *pj3b;
    va_lm *lm;
    float *lm_out_norm;
    const uint16_t *tok_emb; /* host mmap, [vocab][H] bf16 */
    float *aq;               /* action queries [ntok][H] f32 */
    float *pp1w, *pp1b, *pp2b, *h_fc2b;
    uint16_t *pp2w, *h_fc2w; /* h_fc2w: [16][H], rows past action_dim zero */
    va_head *head;
    float *h_ln2w, *h_ln2b;
    float *hx0;          /* the head's first hidden state, the same for every call */
    float *rope_cs, *rope_sn; /* the head's table, by position */
    float q01[16], q99[16];
    uint8_t qmask[16];
    int have_stats;

    /* activations */
    uint8_t *d_rgb;
    float *d_rgbf;
    int *d_pxf32, h_pxf32[VLA_MAX_VIEWS];
    float *d_chw, *d_cols, *d_tx, *d_tbig, *d_ttmp;
    uint16_t *d_tb;
    float *d_allp, *d_pj;
    uint16_t *d_allpb, *d_pjb;
    float *d_x0, *d_cond, *d_fn, *d_qkv, *d_q, *d_k, *d_gu;
    uint16_t *d_xb, *d_attnb, *d_mid;
    float *d_state, *d_pp1;
    uint16_t *d_pp1b;
    float *d_hx, *d_hxp, *d_adp, *d_tp, *d_hq, *d_kc, *d_vc, *d_hatt, *d_hres, *d_act;
    uint16_t *d_hxb, *d_adb, *d_htb, *d_hattb;
    float *d_ws;
    size_t ws_floats;
    int32_t *d_pos; /* 0 .. max_seq - 1 */

    va_graph graphs[N_GRAPHS];
    int n_graphs, next_graph;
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

static const gguf_tensor *need_t(va_model *m, const char *name) {
    const gguf_tensor *t = gguf_find(&m->g, name);
    if (!t) {
        fprintf(stderr, "vla-hip: missing tensor %s\n", name);
        exit(2);
    }
    return t;
}

static float *host_f32(va_model *m, const char *name, int64_t expect) {
    const gguf_tensor *t = need_t(m, name);
    if (expect && gguf_nelem(t) != expect) {
        fprintf(stderr, "vla-hip: %s has %lld elements, expected %lld\n", name,
                (long long)gguf_nelem(t), (long long)expect);
        exit(2);
    }
    float *h = malloc((size_t)gguf_nelem(t) * 4);
    if (gguf_read_f32(t, h))
        exit(2);
    return h;
}

static float *up(const float *h, int64_t n) {
    float *d = dmalloc((size_t)n * 4);
    CHECK_HIP(hipMemcpy(d, h, (size_t)n * 4, hipMemcpyHostToDevice));
    return d;
}

static float *up_f32(va_model *m, const char *name, int64_t expect) {
    float *h = host_f32(m, name, expect);
    float *d = up(h, expect);
    free(h);
    return d;
}

/* f32 vectors concatenated, each padded with zeros to its pad_to (0: no pad). */
static float *up_f32_cat(va_model *m, const char **names, int n, int64_t each, int64_t pad_to) {
    const int64_t w = pad_to > each ? pad_to : each;
    float *h = calloc((size_t)(n * w), 4);
    for (int i = 0; i < n; ++i) {
        float *p = host_f32(m, names[i], each);
        memcpy(h + (size_t)i * w, p, (size_t)each * 4);
        free(p);
    }
    float *d = up(h, n * w);
    free(h);
    return d;
}

/*
 * bf16 weights [rows][K] concatenated over names, rows zero-padded to rows_to
 * and columns to k_to (0: as they are), packed for the WMMA GEMMs.
 */
static uint16_t *up_packed(va_model *m, const char **names, int n, int rows_to, int k_to) {
    const int K = (int)need_t(m, names[0])->ne[0];
    const int ld = k_to > K ? k_to : K;
    int rows = 0;
    for (int i = 0; i < n; ++i) {
        const gguf_tensor *t = need_t(m, names[i]);
        if (t->type != GGUF_T_BF16 || t->ne[0] != K) {
            fprintf(stderr, "vla-hip: %s: expected bf16 with %d inputs\n", names[i], K);
            exit(2);
        }
        rows += (int)t->ne[1];
    }
    const int R = rows_to > rows ? rows_to : rows;
    uint16_t *h = calloc((size_t)R * ld, 2);
    int r0 = 0;
    for (int i = 0; i < n; ++i) {
        const gguf_tensor *t = need_t(m, names[i]);
        const uint16_t *src = t->data;
        for (int r = 0; r < (int)t->ne[1]; ++r)
            memcpy(h + (size_t)(r0 + r) * ld, src + (size_t)r * K, (size_t)K * 2);
        r0 += (int)t->ne[1];
    }
    uint16_t *w = dmalloc((size_t)R * ld * 2), *pk = dmalloc((size_t)R * ld * 2);
    CHECK_HIP(hipMemcpy(w, h, (size_t)R * ld * 2, hipMemcpyHostToDevice));
    free(h);
    if (vk_pack_bf16(w, pk, R, ld, m->stream)) {
        fprintf(stderr, "vla-hip: cannot pack %dx%d weight %s\n", R, ld, names[0]);
        exit(2);
    }
    CHECK_HIP(hipStreamSynchronize(m->stream));
    CHECK_HIP(hipFree(w));
    return pk;
}

static uint16_t *up_packed1(va_model *m, const char *name) {
    const char *names[1] = { name };
    return up_packed(m, names, 1, 0, 0);
}

/* bf16 weight [rows][K] unpacked, rows zero-padded to rows_to (vk_gemm_bf16). */
static uint16_t *up_bf16_rows(va_model *m, const char *name, int rows_to) {
    const gguf_tensor *t = need_t(m, name);
    const int K = (int)t->ne[0], rows = (int)t->ne[1];
    const int R = rows_to > rows ? rows_to : rows;
    uint16_t *d = dmalloc((size_t)R * K * 2);
    CHECK_HIP(hipMemcpy(d, t->data, t->nbytes, hipMemcpyHostToDevice));
    return d;
}

static uint16_t f32_to_bf16(float f) {
    uint32_t u;
    memcpy(&u, &f, 4);
    if ((u & 0x7fffffffu) > 0x7f800000u)
        return (uint16_t)((u >> 16) | 0x40);
    return (uint16_t)((u + 0x7fffu + ((u >> 16) & 1u)) >> 16);
}

static float bf16_to_f32(uint16_t b) {
    const uint32_t u = (uint32_t)b << 16;
    float f;
    memcpy(&f, &u, 4);
    return f;
}

/* ---------------------------------------------------------------------------- */

/* Y[T][N] (+)= X . W^T (+ bias) on packed bf16 weights, any T. */
static void gemm(va_model *m, const uint16_t *P, const uint16_t *X, int ldx, float *Y, int ldy,
                 int N, int K, int T, float beta, const float *bias) {
    if (T > 64 && !vk_gemm_packed_wide(P, X, ldx, Y, ldy, N, K, T, beta, bias, VK_EPI_F32, 0,
                                       m->stream))
        return;
    for (int r = 0; r < T; r += 192) {
        const int t = T - r < 192 ? T - r : 192;
        if (vk_gemm_packed_ex(P, NULL, X + (size_t)r * ldx, ldx, Y + (size_t)r * ldy, ldy, N, K, t,
                              beta, bias, VK_EPI_F32, m->stream)) {
            fprintf(stderr, "vla-hip: GEMM %dx%d (T=%d) unsupported\n", N, K, t);
            exit(3);
        }
    }
}

/* ---------------------------------------------------------------------------- */

static int u(va_model *m, const char *k, int def) {
    char key[96];
    snprintf(key, sizeof key, "vla_adapter.%s", k);
    return (int)gguf_u(&m->g, key, def);
}

static float f(va_model *m, const char *k, float def) {
    char key[96];
    snprintf(key, sizeof key, "vla_adapter.%s", k);
    return (float)gguf_f(&m->g, key, def);
}

/* q01 / q99 / mask of the stats' first suite (or VLA_ADAPTER_UNNORM_KEY's), as Q99Stats::parse. */
static int parse_stats(va_model *m, const char *js) {
    char pat[160];
    const char *env = getenv("VLA_ADAPTER_UNNORM_KEY");
    const char *suite;
    if (env) {
        snprintf(pat, sizeof pat, "\"%s\"", env);
        suite = strstr(js, pat);
    } else {
        suite = strchr(strchr(js, '{'), '"');
    }
    if (!suite)
        return -1;
    const char *act = strstr(suite, "\"action\"");
    if (!act)
        return -1;
    const char *keys[3] = { "\"q01\"", "\"q99\"", "\"mask\"" };
    float *dst[2] = { m->q01, m->q99 };
    for (int k = 0; k < 3; ++k) {
        const char *p = strstr(act, keys[k]);
        if (!p) {
            if (k == 2) {
                memset(m->qmask, 1, sizeof m->qmask);
                break;
            }
            return -1;
        }
        p = strchr(p, '[') + 1;
        const char *end = strchr(p, ']');
        int n = 0;
        while (p < end && n < m->action_dim) {
            while (p < end && (*p == ',' || *p == ' ' || *p == '\n' || *p == '\t' || *p == '\r'))
                ++p;
            if (p >= end)
                break;
            if (k == 2) {
                m->qmask[n++] = strncmp(p, "false", 5) != 0 && strncmp(p, "0", 1) != 0;
                while (p < end && *p != ',')
                    ++p;
            } else {
                char *e;
                dst[k][n++] = strtof(p, &e);
                p = e;
            }
        }
        if (k < 2 && n != m->action_dim)
            return -1;
    }
    return 0;
}

static void load_config(va_model *m) {
    m->dino.hidden = u(m, "vit.dino.hidden", 1024);
    m->dino.layers = u(m, "vit.dino.layers", 23);
    m->dino.heads  = u(m, "vit.dino.heads", 16);
    m->dino.hd     = u(m, "vit.dino.head_dim", 64);
    m->sig.hidden  = u(m, "vit.sig.hidden", 1152);
    m->sig.layers  = u(m, "vit.sig.layers", 26);
    m->sig.heads   = u(m, "vit.sig.heads", 16);
    m->sig.hd      = u(m, "vit.sig.head_dim", 72);
    m->side        = u(m, "vit.image_size", 224);
    m->patch       = u(m, "vit.patch_size", 14);
    m->np          = u(m, "vit.n_patches", 256);
    m->ln_eps      = f(m, "vit.ln_eps", 1e-6f);
    m->H     = u(m, "lm.hidden", 896);
    m->L     = u(m, "lm.layers", 24);
    m->nq    = u(m, "lm.q_heads", 14);
    m->nkv   = u(m, "lm.kv_heads", 2);
    m->hd    = u(m, "lm.head_dim", 64);
    m->vocab = u(m, "lm.vocab", 151936);
    m->rope_base = f(m, "lm.rope_theta", 1e6f);
    m->rms_eps   = f(m, "lm.rms_eps", 1e-6f);
    m->chunk      = u(m, "action.chunk", 8);
    m->action_dim = u(m, "action.action_dim", 7);
    m->proprio    = u(m, "action.proprio_dim", 8);
    m->ntok       = u(m, "action.num_tokens", 64);
    m->nblk       = u(m, "action.head_blocks", 24);
    m->hheads     = u(m, "action.head_heads", 8);
    m->hhd        = u(m, "action.head_dim", 112);
    m->head_rope_base = f(m, "action.head_rope_base", 1e4f);
    m->head_ln_eps    = f(m, "action.ln_eps", 1e-5f);
    m->stop_id        = u(m, "tokens.stop_id", 2);
    m->dino.inter = (int)need_t(m, "vis.d.blk.0.fc1.weight")->ne[1];
    m->sig.inter  = (int)need_t(m, "vis.s.blk.0.fc1.weight")->ne[1];
    m->proj_mid   = (int)need_t(m, "vis.proj.fc1.weight")->ne[1];
    m->vdim       = (int)need_t(m, "vis.proj.fc1.weight")->ne[0];
    m->inter      = (int)need_t(m, "lm.blk.0.ffn_gate.weight")->ne[1];
    m->dino.n1 = (m->dino.inter + 127) / 128 * 128;
    m->sig.n1  = (m->sig.inter + 127) / 128 * 128;
    const int g = m->side / m->patch;
    if (g * g != m->np || m->dino.hd != 64 || m->dino.hidden + m->sig.hidden != m->vdim ||
        m->hd != 64 || m->nq * m->hd != m->H || m->hheads * m->hhd != m->H || m->nblk > m->L ||
        m->nblk < 1 || m->action_dim > 16 || m->H % 128 || m->dino.hidden % 128 ||
        m->sig.hidden % 128 || m->proj_mid % 128 || m->vdim % 64 || m->inter % 128 ||
        m->proprio > 64) {
        fprintf(stderr, "vla-hip: unsupported VLA-Adapter geometry\n");
        exit(2);
    }
    const gguf_kv *sj = gguf_find_kv(&m->g, "vla_adapter.statistics_json");
    m->have_stats = sj && sj->s && !parse_stats(m, sj->s);
    if (sj && sj->s && !m->have_stats) {
        fprintf(stderr, "vla-hip: cannot parse vla_adapter.statistics_json\n");
        exit(2);
    }
}

static void load_tower(va_model *m, va_tower *T, const char *pre, int dino) {
    char a[160], b[160], c[160];
    const int D = T->hidden;
    T->blk = calloc((size_t)T->layers, sizeof(va_vit));
    for (int i = 0; i < T->layers; ++i) {
        va_vit *B = &T->blk[i];
#define TN(s) (snprintf(a, sizeof a, "%s.blk.%d.%s", pre, i, s), a)
        B->wqkv = up_packed1(m, TN("qkv.weight"));
        B->bqkv = up_f32(m, TN("qkv.bias"), 3 * D);
        B->wo   = up_packed1(m, TN("proj.weight"));
        B->bo   = up_f32(m, TN("proj.bias"), D);
        snprintf(b, sizeof b, "%s.blk.%d.fc1.weight", pre, i);
        const char *f1[1] = { b };
        B->wfc1 = up_packed(m, f1, 1, T->n1, 0);
        snprintf(c, sizeof c, "%s.blk.%d.fc1.bias", pre, i);
        const char *b1[1] = { c };
        B->bfc1 = up_f32_cat(m, b1, 1, T->inter, T->n1);
        snprintf(b, sizeof b, "%s.blk.%d.fc2.weight", pre, i);
        B->wfc2 = up_packed(m, f1, 1, 0, T->n1);
        B->bfc2 = up_f32(m, TN("fc2.bias"), D);
        B->ln1w = up_f32(m, TN("ln1.weight"), D);
        B->ln1b = up_f32(m, TN("ln1.bias"), D);
        B->ln2w = up_f32(m, TN("ln2.weight"), D);
        B->ln2b = up_f32(m, TN("ln2.bias"), D);
        if (dino) {
            B->ls1 = up_f32(m, TN("ls1"), D);
            B->ls2 = up_f32(m, TN("ls2"), D);
        }
#undef TN
    }
    const int pd = 3 * m->patch * m->patch;
    snprintf(a, sizeof a, "%s.patch.weight", pre); T->patch_w = up_f32(m, a, (int64_t)D * pd);
    snprintf(a, sizeof a, "%s.patch.bias", pre);   T->patch_b = up_f32(m, a, D);
    snprintf(a, sizeof a, "%s.pos", pre);          T->pos = up_f32(m, a, (int64_t)D * m->np);
    if (dino) {
        float *pre5 = malloc((size_t)N_PRE * D * 4);
        float *cls = host_f32(m, "vis.d.cls", D), *reg = host_f32(m, "vis.d.reg", 4 * D);
        memcpy(pre5, cls, (size_t)D * 4);
        memcpy(pre5 + D, reg, (size_t)4 * D * 4);
        T->prefix = up(pre5, (int64_t)N_PRE * D);
        free(pre5); free(cls); free(reg);
    }
}

static void load_weights(va_model *m) {
    char a[160], b[160], c[160];
    const int H = m->H, kv = m->nkv * m->hd;
    load_tower(m, &m->dino, "vis.d", 1);
    load_tower(m, &m->sig, "vis.s", 0);
    m->pj1 = up_packed1(m, "vis.proj.fc1.weight");
    m->pj2 = up_packed1(m, "vis.proj.fc2.weight");
    m->pj3 = up_packed1(m, "vis.proj.fc3.weight");
    m->pj1b = up_f32(m, "vis.proj.fc1.bias", m->proj_mid);
    m->pj2b = up_f32(m, "vis.proj.fc2.bias", H);
    m->pj3b = up_f32(m, "vis.proj.fc3.bias", H);

    m->lm = calloc((size_t)m->L, sizeof(va_lm));
    for (int i = 0; i < m->L; ++i) {
        va_lm *Y = &m->lm[i];
        snprintf(a, sizeof a, "lm.blk.%d.attn_q.weight", i);
        snprintf(b, sizeof b, "lm.blk.%d.attn_k.weight", i);
        snprintf(c, sizeof c, "lm.blk.%d.attn_v.weight", i);
        const char *qkv[3] = { a, b, c };
        Y->wqkv = up_packed(m, qkv, 3, 0, 0);
        snprintf(a, sizeof a, "lm.blk.%d.attn_q.bias", i);
        snprintf(b, sizeof b, "lm.blk.%d.attn_k.bias", i);
        snprintf(c, sizeof c, "lm.blk.%d.attn_v.bias", i);
        float *bq = host_f32(m, a, H), *bk = host_f32(m, b, kv), *bv = host_f32(m, c, kv);
        float *bh = malloc((size_t)(H + 2 * kv) * 4);
        memcpy(bh, bq, (size_t)H * 4);
        memcpy(bh + H, bk, (size_t)kv * 4);
        memcpy(bh + H + kv, bv, (size_t)kv * 4);
        Y->bqkv = up(bh, H + 2 * kv);
        free(bq); free(bk); free(bv); free(bh);
        snprintf(a, sizeof a, "lm.blk.%d.attn_o.weight", i); Y->wo = up_packed1(m, a);
        snprintf(a, sizeof a, "lm.blk.%d.ffn_gate.weight", i);
        snprintf(b, sizeof b, "lm.blk.%d.ffn_up.weight", i);
        const char *gu[2] = { a, b };
        Y->wgu = up_packed(m, gu, 2, 0, 0);
        snprintf(a, sizeof a, "lm.blk.%d.ffn_down.weight", i); Y->wdown = up_packed1(m, a);
        snprintf(a, sizeof a, "lm.blk.%d.attn_norm.weight", i); Y->ln_in = up_f32(m, a, H);
        snprintf(a, sizeof a, "lm.blk.%d.ffn_norm.weight", i);  Y->ln_post = up_f32(m, a, H);
    }
    m->lm_out_norm = up_f32(m, "lm.output_norm.weight", H);
    const gguf_tensor *te = need_t(m, "token_embd.weight");
    if (te->type != GGUF_T_BF16 || te->ne[0] != H) {
        fprintf(stderr, "vla-hip: token_embd.weight must be bf16 [hidden, vocab]\n");
        exit(2);
    }
    m->vocab = (int)te->ne[1];
    m->tok_emb = te->data;
    m->aq = up_f32(m, "action_queries.weight", (int64_t)m->ntok * H);

    m->pp1w = up_f32(m, "aex.proprio.fc1.weight", (int64_t)H * m->proprio);
    m->pp1b = up_f32(m, "aex.proprio.fc1.bias", H);
    m->pp2w = up_packed1(m, "aex.proprio.fc2.weight");
    m->pp2b = up_f32(m, "aex.proprio.fc2.bias", H);

    m->head = calloc((size_t)m->nblk, sizeof(va_head));
    for (int i = 0; i < m->nblk; ++i) {
        va_head *E = &m->head[i];
        char n[6][160];
        const char *nm[6] = { "q_proj", "k_self", "v_self", "k_adapter", "v_adapter", "k_task" };
        for (int j = 0; j < 6; ++j)
            snprintf(n[j], sizeof n[j], "aex.head.blk.%d.%s.weight", i, nm[j]);
        const char *hx[3] = { n[0], n[1], n[2] }, *ad[2] = { n[3], n[4] };
        E->whx = up_packed(m, hx, 3, 0, 0);
        E->wad = up_packed(m, ad, 2, 0, 0);
        snprintf(a, sizeof a, "aex.head.blk.%d.v_task.weight", i);
        const char *tk[2] = { n[5], a };
        E->wt = up_packed(m, tk, 2, 0, 0);
        for (int j = 0; j < 6; ++j)
            snprintf(n[j], sizeof n[j], "aex.head.blk.%d.%s.bias", i, nm[j]);
        E->bhx = up_f32_cat(m, hx, 3, H, 0);
        E->bad = up_f32_cat(m, ad, 2, H, 0);
        snprintf(a, sizeof a, "aex.head.blk.%d.v_task.bias", i);
        E->bt = up_f32_cat(m, tk, 2, H, 0);
#define HN(s) (snprintf(b, sizeof b, "aex.head.blk.%d.%s", i, s), b)
        E->wo   = up_packed1(m, HN("o_proj.weight"));
        E->bo   = up_f32(m, HN("o_proj.bias"), H);
        E->wfl  = up_packed1(m, HN("ffn_lin.weight"));
        E->bfl  = up_f32(m, HN("ffn_lin.bias"), H);
        E->flnw = up_f32(m, HN("ffn_ln.weight"), H);
        E->flnb = up_f32(m, HN("ffn_ln.bias"), H);
        float *gv = host_f32(m, HN("gating"), 1);
        E->rg = tanhf(gv[0]);
        free(gv);
#undef HN
    }
    m->h_ln2w = up_f32(m, "aex.head.ln2.weight", H);
    m->h_ln2b = up_f32(m, "aex.head.ln2.bias", H);
    m->h_fc2w = up_bf16_rows(m, "aex.head.fc2.weight", 16);
    m->h_fc2b = up_f32(m, "aex.head.fc2.bias", m->action_dim);

    /*
     * The head starts from relu(fc1(layernorm(0))) for every chunk row:
     * layernorm of zeros is ln1's bias, so the first state is a constant.
     */
    {
        const int K = (int)need_t(m, "aex.head.ln1.bias")->ne[0];
        float *lb = host_f32(m, "aex.head.ln1.bias", K);
        float *fb = host_f32(m, "aex.head.fc1.bias", H);
        const gguf_tensor *w = need_t(m, "aex.head.fc1.weight");
        if (w->type != GGUF_T_BF16 || w->ne[0] != K || w->ne[1] != H) {
            fprintf(stderr, "vla-hip: aex.head.fc1.weight must be bf16 [%d, hidden]\n", K);
            exit(2);
        }
        uint16_t *xb = calloc((size_t)16 * K, 2);
        for (int k = 0; k < K; ++k)
            xb[k] = f32_to_bf16(lb[k]);
        uint16_t *dw = dmalloc(w->nbytes), *dx = dmalloc((size_t)16 * K * 2);
        float *dy = dmalloc((size_t)16 * H * 4);
        CHECK_HIP(hipMemcpy(dw, w->data, w->nbytes, hipMemcpyHostToDevice));
        CHECK_HIP(hipMemcpy(dx, xb, (size_t)16 * K * 2, hipMemcpyHostToDevice));
        if (vk_gemm_bf16(dw, dx, K, dy, H, H, K, 1, 0.f, m->stream)) {
            fprintf(stderr, "vla-hip: head fc1 GEMM unsupported\n");
            exit(3);
        }
        float *y = malloc((size_t)H * 4), *h0 = malloc((size_t)m->chunk * H * 4);
        CHECK_HIP(hipStreamSynchronize(m->stream));
        CHECK_HIP(hipMemcpy(y, dy, (size_t)H * 4, hipMemcpyDeviceToHost));
        for (int r = 0; r < m->chunk; ++r)
            for (int c2 = 0; c2 < H; ++c2) {
                const float v = y[c2] + fb[c2];
                h0[(size_t)r * H + c2] = v > 0.f ? v : 0.f;
            }
        m->hx0 = up(h0, (int64_t)m->chunk * H);
        CHECK_HIP(hipFree(dw)); CHECK_HIP(hipFree(dx)); CHECK_HIP(hipFree(dy));
        free(lb); free(fb); free(xb); free(y); free(h0);
    }

    /* the head's RoPE table by position (vla.cpp's rope_pairwise_table) */
    const int HD = m->hhd, half = HD / 2;
    const int T = m->max_views * m->np > m->ntok + 1 ? m->max_views * m->np : m->ntok + 1;
    float *cs = malloc((size_t)T * HD * 4), *sn = malloc((size_t)T * HD * 4);
    for (int t = 0; t < T; ++t)
        for (int mi = 0; mi < HD; ++mi) {
            const int j = mi % half;
            const double inv = 1.0 / pow((double)m->head_rope_base, (2.0 * j) / (double)HD);
            cs[(size_t)t * HD + mi] = (float)cos((double)t * inv);
            sn[(size_t)t * HD + mi] = (float)sin((double)t * inv);
        }
    m->rope_cs = up(cs, (int64_t)T * HD);
    m->rope_sn = up(sn, (int64_t)T * HD);
    free(cs);
    free(sn);
}

static void alloc_activations(va_model *m) {
    const int V = m->max_views, H = m->H, np = m->np;
    const int D = m->sig.hidden > m->dino.hidden ? m->sig.hidden : m->dino.hidden;
    const int N1 = m->sig.n1 > m->dino.n1 ? m->sig.n1 : m->dino.n1;
    const size_t trows = (size_t)V * (np + N_PRE), img = (size_t)m->side * m->side * 3;
    const int kv = m->nkv * m->hd, vs = V * np;
    m->max_seq = 1 + vs + 512 + m->ntok + 1;
    const size_t S = (size_t)m->max_seq;
    m->d_rgb   = dmalloc((size_t)V * img);
    m->d_rgbf  = dmalloc((size_t)V * img * 4);
    m->d_pxf32 = dmalloc(VLA_MAX_VIEWS * sizeof(int));
    m->d_chw   = dmalloc((size_t)V * img * 4);
    m->d_cols  = dmalloc((size_t)V * np * 3 * m->patch * m->patch * 4);
    m->d_tx    = dmalloc(trows * D * 4);
    m->d_tbig  = dmalloc(trows * (size_t)(N1 > 3 * D ? N1 : 3 * D) * 4);
    m->d_ttmp  = dmalloc(trows * D * 4);
    m->d_tb    = dmalloc(trows * (size_t)N1 * 2);
    m->d_allp  = dmalloc((size_t)vs * m->vdim * 4);
    m->d_allpb = dmalloc((size_t)vs * m->vdim * 2);
    m->d_pj    = dmalloc((size_t)vs * m->proj_mid * 4);
    m->d_pjb   = dmalloc((size_t)vs * m->proj_mid * 2);
    m->d_x0    = dmalloc(S * H * 4);
    m->d_cond  = dmalloc((size_t)m->L * S * H * 4);
    m->d_fn    = dmalloc(S * H * 4);
    m->d_qkv   = dmalloc(S * (H + 2 * kv) * 4);
    m->d_q     = dmalloc(S * H * 4);
    m->d_k     = dmalloc(S * kv * 4);
    m->d_gu    = dmalloc(S * 2 * m->inter * 4);
    m->d_xb    = dmalloc(S * m->inter * 2);
    m->d_attnb = dmalloc(S * H * 2);
    m->d_mid   = dmalloc(S * m->inter * 2);
    m->d_state = dmalloc(64 * 4);
    m->d_pp1   = dmalloc((size_t)H * 4);
    m->d_pp1b  = dmalloc((size_t)16 * H * 2);
    const int ch = m->chunk, na = m->ntok + 1, nk = ch + na + vs;
    m->d_hx    = dmalloc((size_t)ch * H * 4);
    m->d_hxb   = dmalloc((size_t)ch * H * 2);
    m->d_hxp   = dmalloc((size_t)ch * 3 * H * 4);
    m->d_adb   = dmalloc((size_t)na * H * 2);
    m->d_adp   = dmalloc((size_t)na * 2 * H * 4);
    m->d_htb   = dmalloc((size_t)vs * H * 2);
    m->d_tp    = dmalloc((size_t)vs * 2 * H * 4);
    m->d_hq    = dmalloc((size_t)ch * H * 4);
    m->d_kc    = dmalloc((size_t)nk * H * 4);
    m->d_vc    = dmalloc((size_t)nk * H * 4);
    m->d_hatt  = dmalloc((size_t)ch * H * 4);
    m->d_hattb = dmalloc((size_t)ch * H * 2);
    m->d_hres  = dmalloc((size_t)ch * H * 4);
    m->d_act   = dmalloc((size_t)ch * 16 * 4);
    m->ws_floats = (size_t)m->hheads * ch * nk;
    m->d_ws = dmalloc(m->ws_floats * 4);
    int32_t *pos = malloc(S * 4);
    for (size_t i = 0; i < S; ++i)
        pos[i] = (int32_t)i;
    m->d_pos = dmalloc(S * 4);
    CHECK_HIP(hipMemcpy(m->d_pos, pos, S * 4, hipMemcpyHostToDevice));
    free(pos);
}

va_model *va_model_load(const char *path, int max_views, const vla_hip_opts *opts) {
    va_model *m = calloc(1, sizeof(*m));
    if (opts)
        m->opts = *opts;
    m->max_views = max_views < 1 ? 1 : (max_views > VLA_MAX_VIEWS ? VLA_MAX_VIEWS : max_views);
    if (gguf_open(&m->g, path)) {
        free(m);
        return NULL;
    }
    if (!vk_have_wmma()) {
        fprintf(stderr, "vla-hip: VLA-Adapter needs the WMMA GEMMs (gfx11 / gfx12)\n");
        exit(2);
    }
    CHECK_HIP(hipStreamCreateWithFlags(&m->stream, hipStreamNonBlocking));
    for (int i = 0; i < 4; ++i)
        CHECK_HIP(hipEventCreate(&m->ev[i]));
    load_config(m);
    load_weights(m);
    alloc_activations(m);
    CHECK_HIP(hipDeviceSynchronize());
    return m;
}

void va_model_get_dims(const va_model *m, vla_hip_dims *d) {
    d->chunk           = m->chunk;
    d->max_action_dim  = m->action_dim;
    d->real_action_dim = m->action_dim;
    d->max_state_dim   = m->proprio;
    d->image_side      = m->side;
    d->num_steps       = 1;
}

/* ---------------------------------------------------------------------------- */

/*
 * One tower over every view: patch embedding (+ bias + positions, after
 * DINOv2's CLS and registers), its blocks, the patch rows into out (row
 * stride out_ld) per view.
 */
static void run_tower(va_model *m, const va_tower *T, int V, const float mean[3], const float sd[3],
                      int dino, float *out, int out_ld) {
    hipStream_t s = m->stream;
    const int D = T->hidden, np = m->np, pre = dino ? N_PRE : 0, S = np + pre, rows = V * S;
    const int pd = 3 * m->patch * m->patch;
    const size_t img = (size_t)m->side * m->side * 3;
    for (int v = 0; v < V; ++v) {
        vk_px_to_chw_norm(m->d_rgb + v * img, m->d_rgbf + v * img, m->d_pxf32 + v,
                          m->d_chw + v * img, m->side, mean, sd, s);
        vk_im2col_patch(m->d_chw + v * img, m->d_cols + (size_t)v * np * pd, m->side, m->patch, s);
        float *xv = m->d_tx + (size_t)v * S * D;
        if (pre)
            vk_copy2d(T->prefix, D, xv, D, pre, D, s);
        if (vk_gemm_f32(T->patch_w, m->d_cols + (size_t)v * np * pd, pd, xv + (size_t)pre * D, D, D,
                        pd, np, 0.f, s)) {
            fprintf(stderr, "vla-hip: patch embedding failed\n");
            exit(3);
        }
        vk_bias_pos(xv + (size_t)pre * D, T->patch_b, T->pos, np, D, s);
    }
    const int64_t zq = (int64_t)S * 3 * D, zo = (int64_t)S * D;
    const float scale = 1.0f / sqrtf((float)T->hd);
    for (int l = 0; l < T->layers; ++l) {
        const va_vit *B = &T->blk[l];
        vk_layernorm(m->d_tx, B->ln1w, B->ln1b, NULL, m->d_tb, rows, D, m->ln_eps, s);
        gemm(m, B->wqkv, m->d_tb, D, m->d_tbig, 3 * D, 3 * D, D, rows, 0.f, B->bqkv);
        int rc;
        if (T->hd == 64 || T->hd == 48 || T->hd == 128)
            rc = vk_attn_f32(m->d_tbig, 3 * D, m->d_tbig + D, 3 * D, m->d_tbig + 2 * D, 3 * D,
                             m->d_tb, D, S, S, T->heads, T->heads, T->hd, scale, 0, V, zq, zq, zo,
                             s);
        else
            rc = vk_flash_attn_wide(m->d_tbig, 3 * D, m->d_tbig + D, 3 * D, m->d_tbig + 2 * D,
                                    3 * D, m->d_tb, D, S, S, T->heads, T->heads, T->hd, scale, V,
                                    zq, zq, zo, 1, NULL, 0, s);
        if (rc) {
            fprintf(stderr, "vla-hip: tower attention (hd %d, S %d) unsupported\n", T->hd, S);
            exit(3);
        }
        if (dino) {
            /* x + (proj(a) + b) * ls1 */
            gemm(m, B->wo, m->d_tb, D, m->d_ttmp, D, D, D, rows, 0.f, NULL);
            vk_bias_gate_res(m->d_tx, m->d_tx, m->d_ttmp, B->bo, B->ls1, rows, D, s);
        } else {
            gemm(m, B->wo, m->d_tb, D, m->d_tx, D, D, D, rows, 1.f, B->bo);
        }
        vk_layernorm(m->d_tx, B->ln2w, B->ln2b, NULL, m->d_tb, rows, D, m->ln_eps, s);
        /* rows inter.. of fc1 and its bias are zero: GELU(0) = 0 keeps fc2's pad columns */
        gemm(m, B->wfc1, m->d_tb, D, m->d_tbig, T->n1, T->n1, D, rows, 0.f, NULL);
        vk_bias_gelu_erf_bf16(m->d_tbig, B->bfc1, m->d_tb, rows, T->n1, s);
        if (dino) {
            gemm(m, B->wfc2, m->d_tb, T->n1, m->d_ttmp, D, D, T->n1, rows, 0.f, NULL);
            vk_bias_gate_res(m->d_tx, m->d_tx, m->d_ttmp, B->bfc2, B->ls2, rows, D, s);
        } else {
            gemm(m, B->wfc2, m->d_tb, T->n1, m->d_tx, D, D, T->n1, rows, 1.f, B->bfc2);
        }
    }
    for (int v = 0; v < V; ++v)
        vk_copy2d(m->d_tx + ((size_t)v * S + pre) * D, D, out + (size_t)v * np * out_ld, out_ld, np,
                  D, s);
}

static void run_vision(va_model *m, int V) {
    hipStream_t s = m->stream;
    /* ImageNet statistics as bf16 rounds them: the reference preprocesses in bf16 */
    static const float dmean[3] = { 0.484375f, 0.455078125f, 0.40625f };
    static const float dsd[3] = { 0.228515625f, 0.2236328125f, 0.224609375f };
    static const float half[3] = { 0.5f, 0.5f, 0.5f };
    const int vs = V * m->np, H = m->H;
    run_tower(m, &m->dino, V, dmean, dsd, 1, m->d_allp, m->vdim);
    run_tower(m, &m->sig, V, half, half, 0, m->d_allp + m->dino.hidden, m->vdim);
    vk_f32_to_bf16(m->d_allp, m->d_allpb, (int64_t)vs * m->vdim, s);
    gemm(m, m->pj1, m->d_allpb, m->vdim, m->d_pj, m->proj_mid, m->proj_mid, m->vdim, vs, 0.f, NULL);
    vk_bias_gelu_erf_bf16(m->d_pj, m->pj1b, m->d_pjb, vs, m->proj_mid, s);
    gemm(m, m->pj2, m->d_pjb, m->proj_mid, m->d_pj, H, H, m->proj_mid, vs, 0.f, NULL);
    vk_bias_gelu_erf_bf16(m->d_pj, m->pj2b, m->d_pjb, vs, H, s);
    /* into the LM's sequence after the first prompt token */
    gemm(m, m->pj3, m->d_pjb, H, m->d_x0 + H, H, H, H, vs, 0.f, m->pj3b);
}

static float *cond_of(va_model *m, int layer, int seq) {
    return m->d_cond + (size_t)layer * seq * m->H;
}

static void run_lm(va_model *m, int seq) {
    hipStream_t s = m->stream;
    const int H = m->H, kv = m->nkv * m->hd, qkv_w = H + 2 * kv;
    for (int l = 0; l < m->L; ++l) {
        const va_lm *Y = &m->lm[l];
        float *x = cond_of(m, l, seq);
        CHECK_HIP(hipMemcpyAsync(x, l ? cond_of(m, l - 1, seq) : m->d_x0, (size_t)seq * H * 4,
                                 hipMemcpyDeviceToDevice, s));
        vk_rmsnorm(x, Y->ln_in, NULL, m->d_xb, seq, H, m->rms_eps, s);
        gemm(m, Y->wqkv, m->d_xb, H, m->d_qkv, qkv_w, qkv_w, H, seq, 0.f, Y->bqkv);
        vk_rope_neox(m->d_qkv, qkv_w, m->d_q, H, m->d_pos, seq, m->nq,
                     m->rope_base, s);
        vk_rope_neox(m->d_qkv + H, qkv_w, m->d_k, kv, m->d_pos, seq, m->nkv,
                     m->rope_base, s);
        if (vk_attn_f32(m->d_q, H, m->d_k, kv, m->d_qkv + H + kv, qkv_w, m->d_attnb, H, seq, seq,
                        m->nq, m->nkv, m->hd, 1.0f / sqrtf((float)m->hd), 1, 1, 0, 0, 0, s)) {
            fprintf(stderr, "vla-hip: LM attention (T=%d) unsupported\n", seq);
            exit(3);
        }
        gemm(m, Y->wo, m->d_attnb, H, x, H, H, H, seq, 1.f, NULL);
        vk_rmsnorm(x, Y->ln_post, NULL, m->d_xb, seq, H, m->rms_eps, s);
        gemm(m, Y->wgu, m->d_xb, H, m->d_gu, 2 * m->inter, 2 * m->inter, H, seq, 0.f, NULL);
        vk_silu_mul_bf16(m->d_gu, m->d_mid, seq, m->inter, s);
        gemm(m, Y->wdown, m->d_mid, m->inter, x, H, H, m->inter, seq, 1.f, NULL);
    }
    vk_rmsnorm(cond_of(m, m->L - 1, seq), m->lm_out_norm, m->d_fn, NULL, seq, H, m->rms_eps, s);
}

static void run_head(va_model *m, int V, int nprompt, int seq) {
    hipStream_t s = m->stream;
    const int H = m->H, ch = m->chunk, na = m->ntok + 1, np = V * m->np, nh = m->hheads;
    const int HD = m->hhd, nk = ch + na + np;
    const float hsc = 1.0f / sqrtf((float)HD);
    /* proprio: fc1 (8 inputs, f32 weights of the bf16 values, bf16-rounded state) + GELU, fc2 */
    if (vk_gemm_f32(m->pp1w, m->d_state, m->proprio, m->d_pp1, H, H, m->proprio, 1, 0.f, s)) {
        fprintf(stderr, "vla-hip: proprio GEMM failed\n");
        exit(3);
    }
    vk_bias_gelu_erf_bf16(m->d_pp1, m->pp1b, m->d_pp1b, 1, H, s);
    float *pvec = m->d_hatt; /* scratch until the first block */
    gemm(m, m->pp2w, m->d_pp1b, H, pvec, H, H, H, 1, 0.f, m->pp2b);
    vk_f32_to_bf16(pvec, m->d_adb + (size_t)m->ntok * H, H, s);

    vk_copy2d(m->hx0, H, m->d_hx, H, ch, H, s);
    for (int i = 0; i < m->nblk; ++i) {
        const va_head *E = &m->head[i];
        const float *cond = i + 1 == m->L ? m->d_fn : cond_of(m, i, seq);
        /* the task rows are the layer's first np rows, the adapter rows the 64 before the stop token */
        vk_f32_to_bf16(cond, m->d_htb, (int64_t)np * H, s);
        vk_f32_to_bf16(cond + (size_t)(np + nprompt - 1) * H, m->d_adb, (int64_t)m->ntok * H, s);
        vk_f32_to_bf16(m->d_hx, m->d_hxb, (int64_t)ch * H, s);
        gemm(m, E->whx, m->d_hxb, H, m->d_hxp, 3 * H, 3 * H, H, ch, 0.f, E->bhx);
        gemm(m, E->wad, m->d_adb, H, m->d_adp, 2 * H, 2 * H, H, na, 0.f, E->bad);
        gemm(m, E->wt, m->d_htb, H, m->d_tp, 2 * H, 2 * H, H, np, 0.f, E->bt);
        /* keys [self; adapter; task (scaled by tanh(gating))] and their values */
        vk_rope_pairwise(m->d_hxp, 3 * H, m->d_hq, H, m->rope_cs, m->rope_sn, ch, nh, HD, 1.f, s);
        vk_rope_pairwise(m->d_hxp + H, 3 * H, m->d_kc, H, m->rope_cs, m->rope_sn, ch, nh, HD, 1.f,
                         s);
        vk_rope_pairwise(m->d_adp, 2 * H, m->d_kc + (size_t)ch * H, H, m->rope_cs, m->rope_sn, na,
                         nh, HD, 1.f, s);
        vk_rope_pairwise(m->d_tp, 2 * H, m->d_kc + (size_t)(ch + na) * H, H, m->rope_cs,
                         m->rope_sn, np, nh, HD, E->rg, s);
        vk_copy2d(m->d_hxp + 2 * H, 3 * H, m->d_vc, H, ch, H, s);
        vk_copy2d(m->d_adp + H, 2 * H, m->d_vc + (size_t)ch * H, H, na, H, s);
        vk_copy2d(m->d_tp + H, 2 * H, m->d_vc + (size_t)(ch + na) * H, H, np, H, s);
        if (vk_attn_small_f32(m->d_hq, H, m->d_kc, H, m->d_vc, H, NULL, 0, m->d_hatt, H, ch, nk, nh,
                              HD, hsc, m->d_ws, m->ws_floats, s)) {
            fprintf(stderr, "vla-hip: head attention (S=%d) unsupported\n", nk);
            exit(3);
        }
        vk_f32_to_bf16(m->d_hatt, m->d_hattb, (int64_t)ch * H, s);
        /* res = (o(attn) + b) + hx; hx = relu(ffn(layernorm(res)) + b) */
        gemm(m, E->wo, m->d_hattb, H, m->d_hres, H, H, H, ch, 0.f, E->bo);
        vk_residual_add(m->d_hres, H, m->d_hx, H, NULL, ch, H, s);
        vk_layernorm(m->d_hres, E->flnw, E->flnb, NULL, m->d_hxb, ch, H, m->head_ln_eps, s);
        gemm(m, E->wfl, m->d_hxb, H, m->d_hx, H, H, H, ch, 0.f, E->bfl);
        vk_relu_f32(m->d_hx, ch, H, H, s);
    }
    vk_layernorm(m->d_hx, m->h_ln2w, m->h_ln2b, NULL, m->d_hxb, ch, H, m->head_ln_eps, s);
    if (vk_gemm_bf16(m->h_fc2w, m->d_hxb, H, m->d_act, 16, 16, H, ch, 0.f, s)) {
        fprintf(stderr, "vla-hip: head fc2 GEMM unsupported\n");
        exit(3);
    }
    vk_bias(m->d_act, m->h_fc2b, ch, m->action_dim, 16, s);
}

static void run_forward(va_model *m, int V, int nprompt, int timed) {
    const int seq = 1 + V * m->np + (nprompt - 1) + m->ntok + 1;
    if (timed) CHECK_HIP(hipEventRecord(m->ev[0], m->stream));
    run_vision(m, V);
    if (timed) CHECK_HIP(hipEventRecord(m->ev[1], m->stream));
    run_lm(m, seq);
    if (timed) CHECK_HIP(hipEventRecord(m->ev[2], m->stream));
    run_head(m, V, nprompt, seq);
    if (timed) CHECK_HIP(hipEventRecord(m->ev[3], m->stream));
}

/* ---------------------------------------------------------------------------- */

/*
 * The token rows of the LM's sequence ([BOS], prompt[1..], 64 action queries,
 * stop), the pixels and the bf16-rounded state. The projector fills rows
 * 1 .. V * np in the graph.
 */
static int upload_inputs(va_model *m, const vla_inputs_host *in, int seq) {
    hipStream_t s = m->stream;
    const int H = m->H, V = in->n_views, np = V * m->np, n = in->n_tokens;
    const size_t img = (size_t)m->side * m->side * 3;
    for (int v = 0; v < V; ++v) {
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
    CHECK_HIP(hipMemcpyAsync(m->d_pxf32, m->h_pxf32, (size_t)V * sizeof(int),
                             hipMemcpyHostToDevice, s));
    float *row0 = malloc((size_t)H * 4), *rest = malloc((size_t)n * H * 4);
    for (int i = 0; i < n; ++i) {
        const uint16_t *e = m->tok_emb + (size_t)in->tokens[i] * H;
        float *dst = i ? rest + (size_t)(i - 1) * H : row0;
        for (int c = 0; c < H; ++c)
            dst[c] = bf16_to_f32(e[c]);
    }
    {
        const uint16_t *e = m->tok_emb + (size_t)m->stop_id * H;
        float *dst = rest + (size_t)(n - 1) * H;
        for (int c = 0; c < H; ++c)
            dst[c] = bf16_to_f32(e[c]);
    }
    CHECK_HIP(hipMemcpyAsync(m->d_x0, row0, (size_t)H * 4, hipMemcpyHostToDevice, s));
    CHECK_HIP(hipMemcpyAsync(m->d_x0 + (size_t)(1 + np) * H, rest, (size_t)(n - 1) * H * 4,
                             hipMemcpyHostToDevice, s));
    CHECK_HIP(hipMemcpyAsync(m->d_x0 + (size_t)(np + n) * H, m->aq, (size_t)m->ntok * H * 4,
                             hipMemcpyDeviceToDevice, s));
    CHECK_HIP(hipMemcpyAsync(m->d_x0 + (size_t)(seq - 1) * H, rest + (size_t)(n - 1) * H,
                             (size_t)H * 4, hipMemcpyHostToDevice, s));
    float st[64] = { 0 };
    for (int i = 0; i < m->proprio && i < in->n_state; ++i)
        st[i] = bf16_to_f32(f32_to_bf16(in->state[i]));
    CHECK_HIP(hipMemcpyAsync(m->d_state, st, (size_t)m->proprio * 4, hipMemcpyHostToDevice, s));
    CHECK_HIP(hipStreamSynchronize(s));
    free(row0);
    free(rest);
    return 0;
}

static hipGraphExec_t capture_graph(va_model *m, int V, int nprompt) {
    hipGraph_t g;
    hipGraphExec_t ge = NULL;
    if (hipStreamBeginCapture(m->stream, hipStreamCaptureModeThreadLocal) != hipSuccess)
        return NULL;
    run_forward(m, V, nprompt, 0);
    if (hipStreamEndCapture(m->stream, &g) != hipSuccess)
        return NULL;
    if (hipGraphInstantiate(&ge, g, NULL, NULL, 0) != hipSuccess)
        ge = NULL;
    hipGraphDestroy(g);
    return ge;
}

/* The graph for this sequence layout: cached, the oldest replaced past N_GRAPHS. */
static hipGraphExec_t graph_for(va_model *m, int V, int nprompt) {
    for (int i = 0; i < m->n_graphs; ++i)
        if (m->graphs[i].views == V && m->graphs[i].nprompt == nprompt)
            return m->graphs[i].ge;
    run_forward(m, V, nprompt, 0);
    CHECK_HIP(hipStreamSynchronize(m->stream));
    hipGraphExec_t ge = capture_graph(m, V, nprompt);
    if (!ge) {
        (void)hipGetLastError();
        return NULL;
    }
    va_graph *slot;
    if (m->n_graphs < N_GRAPHS) {
        slot = &m->graphs[m->n_graphs++];
    } else {
        slot = &m->graphs[m->next_graph];
        m->next_graph = (m->next_graph + 1) % N_GRAPHS;
        hipGraphExecDestroy(slot->ge);
    }
    slot->views = V;
    slot->nprompt = nprompt;
    slot->ge = ge;
    return ge;
}

int va_model_predict(va_model *m, const vla_inputs_host *in, float *actions, vla_hip_stats *st) {
    const double t0 = vla_now_ms();
    const int V = in->n_views, n = in->n_tokens;
    if (V < 1 || V > m->max_views || in->side != m->side) {
        fprintf(stderr, "vla-hip: %d views of %d px; this model takes 1..%d views of %d px\n", V,
                in->side, m->max_views, m->side);
        return -1;
    }
    const int seq = 1 + V * m->np + (n - 1) + m->ntok + 1;
    if (n < 1 || seq > m->max_seq) {
        fprintf(stderr, "vla-hip: %d prompt tokens; VLA-Adapter takes 1..%d\n", n,
                m->max_seq - (1 + V * m->np + m->ntok));
        return -1;
    }
    for (int i = 0; i < n; ++i)
        if (in->tokens[i] < 0 || in->tokens[i] >= m->vocab) {
            fprintf(stderr, "vla-hip: token %d out of vocab\n", in->tokens[i]);
            return -1;
        }
    if (upload_inputs(m, in, seq))
        return -1;
    memset(st, 0, sizeof(*st));
    hipGraphExec_t ge = NULL;
    if (m->opts.use_graph && !m->opts.phase_timing) {
        ge = graph_for(m, V, n);
        if (!ge) {
            fprintf(stderr, "vla-hip: graph capture failed; running eagerly\n");
            m->opts.use_graph = 0;
        }
    }
    if (ge) {
        CHECK_HIP(hipGraphLaunch(ge, m->stream));
        st->used_graph = 1;
    } else {
        run_forward(m, V, n, m->opts.phase_timing);
    }
    float na[8 * 16];
    if (m->chunk > 8)
        return -1;
    CHECK_HIP(hipMemcpyAsync(na, m->d_act, (size_t)m->chunk * 16 * 4, hipMemcpyDeviceToHost,
                             m->stream));
    CHECK_HIP(hipStreamSynchronize(m->stream));
    if (m->opts.phase_timing && !st->used_graph) {
        float a, b, c;
        hipEventElapsedTime(&a, m->ev[0], m->ev[1]);
        hipEventElapsedTime(&b, m->ev[1], m->ev[2]);
        hipEventElapsedTime(&c, m->ev[2], m->ev[3]);
        st->ms_vision = a;
        st->ms_prefix = b;
        st->ms_denoise = c;
    }
    /* q01 / q99 unnormalization, as vla.cpp's Q99Stats::unnorm */
    for (int r = 0; r < m->chunk; ++r)
        for (int d = 0; d < m->action_dim; ++d) {
            const float v = na[r * 16 + d];
            actions[r * m->action_dim + d] =
                m->have_stats && m->qmask[d]
                    ? 0.5f * (v + 1.0f) * (m->q99[d] - m->q01[d] + 1e-8f) + m->q01[d]
                    : v;
        }
    st->ms_total = vla_now_ms() - t0;
    return 0;
}

void va_model_free(va_model *m) {
    if (!m)
        return;
    for (int i = 0; i < m->n_graphs; ++i)
        hipGraphExecDestroy(m->graphs[i].ge);
    hipStreamDestroy(m->stream);
    gguf_close(&m->g);
    free(m->dino.blk); free(m->sig.blk); free(m->lm); free(m->head);
    free(m);
}
