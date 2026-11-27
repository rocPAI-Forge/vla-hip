/* LingBot-VA transformer on the GPU: the host side of kernels/wam.hip.
 *
 * Mirrors robbyant/lingbot-va's wan_va (VA_Server._infer, _compute_kv_cache,
 * WanTransformer3DModel.forward, WanAttention's KV cache) at the bf16 rounding
 * points of the upstream PyTorch model. See docs/lingbot-va.md. */
#include "lingbot.h"

#include "gguf.h"
#include "wam.h"

#include <hip/hip_runtime_api.h>
#include <hipblas/hipblas.h>
#include <math.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#define LB_D      3072
#define LB_NH     24
#define LB_DH     128
#define LB_HALF   64            /* rotary pairs per head */
#define LB_FFN    14336
#define LB_LDU    (LB_FFN + 64) /* padded row stride of ffn_down and the FFN activations */
#define LB_NL     30
#define LB_TXT    512
#define LB_TDIM   4096
#define LB_FREQ   256
#define LB_CAP    2160          /* 15 video chunks (128) + 15 action chunks (16) */
#define LB_CH     48
#define LB_PX     128           /* latent pixels per frame: 8 x 16 */
#define LB_TPF    32            /* video tokens per latent frame: 4 x 8 */
#define LB_NA     16            /* action tokens per chunk: 4 frames x 4 steps */
#define LB_ACH    30
#define LB_USED   7
#define LB_VSTEP  20
#define LB_ASTEP  50
#define LB_NF     4             /* frames per predict chunk */
#define LB_MAXF   5             /* largest frame count of a cache update (1 + 4) */
#define LB_MAXN   (LB_MAXF * LB_TPF)
#define LB_MAXR   (2 * LB_MAXN)
#define LB_CAPP   WAM_LPAD(LB_CAP)
#define LB_VGS    5.0f          /* video guidance_scale (va_libero_cfg) */
/* action_guidance_scale 1: the conditional action prediction alone (batch 0) */
#define LB_RMS_EPS 1e-6f

/* ---- bf16 on the host (round to nearest even, as the device kernels) ---- */
static inline float bf2f(uint16_t u) {
    uint32_t v = (uint32_t)u << 16;
    float f;
    memcpy(&f, &v, 4);
    return f;
}

static inline uint16_t f2bf(float f) {
    uint32_t u;
    memcpy(&u, &f, 4);
    if ((u & 0x7fffffffu) > 0x7f800000u) return (uint16_t)((u >> 16) | 0x40u);
    u += 0x7fffu + ((u >> 16) & 1u);
    return (uint16_t)(u >> 16);
}

static inline float rbf(float f) { return bf2f(f2bf(f)); }

/* ---- model state ---- */
typedef struct {
    uint16_t *l1w, *l1b, *l2w, *l2b, *pw, *pb; /* time: linear_1, linear_2, time_proj */
    uint16_t *tw1, *tb1, *tw2, *tb2;           /* text projection (video conditioner only) */
} lb_cond;

/* int8 copy of a block weight (W8A16, VLA_HIP_EXPERT_I8=1): Q [N][K], scales S [N][K/128] */
typedef struct {
    int8_t *w;
    float *s;
} lb_q8;

typedef struct {
    uint16_t *sst;                                   /* [6][D] */
    uint16_t *qw, *qb, *kw, *kb, *vw, *vb, *ow, *ob, *qn, *kn;
    uint16_t *n2w, *n2b;
    uint16_t *cqw, *cqb, *ckw, *ckb, *cvw, *cvb, *cow, *cob, *cqn, *ckn;
    uint16_t *uw, *ub, *dw, *db;                     /* ffn_up, ffn_down */
    uint16_t *tk, *tv;                               /* text keys [2][TXT][D], values [2][D][TXT] */
    uint16_t *kp, *vp;                               /* [2][CAP][D] self-attention cache */
    uint16_t *kc, *vc;                               /* its valid rows compacted: keys [2][L][D], values^T [2][D][Lp] */
    lb_q8 q8[8];   /* int8 copies, in order: qw kw vw ow cqw cow uw dw (see lb_quant_block) */
} lb_block;

struct lingbot {
    gguf_file g;
    int i8;                                          /* VLA_HIP_EXPERT_I8=1: int8 GEMMs at M <= 32 */
    lb_cond vc, ac;                                  /* video and action conditioners */
    lb_block blk[LB_NL];
    uint16_t *pw, *pb, *aw, *ab;                     /* patch embed, action embed */
    uint16_t *oss, *ow, *ob, *aow, *aob;             /* head: scale_shift [2][D], proj, action out */
    float q01[LB_ACH], q99[LB_ACH];
    float vts[LB_VSTEP], vds[LB_VSTEP], ats[LB_ASTEP], ads[LB_ASTEP];
    uint8_t mask[LB_CAP], isp[LB_CAP];
    int64_t id[LB_CAP];
    int st, has_init;
    float init[LB_CH * LB_PX];

    hipblasHandle_t blas;
    /* device activations (bf16 bit patterns) */
    uint16_t *din, *h, *n1, *q, *k, *v, *ao, *a, *u, *nout, *tmpo, *tmpT;
    uint16_t *text_in, *th1, *text_h, *tsin, *t1, *temb, *tp, *P;
    float *acc, *S, *O32, *stat, *cosd, *sind;
    int *slots_d, *valid_d, *pos_d;
    int cL;                                          /* length of the valid list the kc / vc rows match, -1: none */
    int cvalid[LB_CAP];                              /* that list */
    /* host scratch */
    float *lat, *pv, *pa, *cbuf, *act, *cos_h, *sin_h;
    uint16_t *hin, *hout;
};

/* ---- scheduler (FlowMatchScheduler with sigma_min 0, extra_one_step) ---- */
static void lb_sched(int steps, double shift, float *ts, float *ds) {
    float sig[LB_ASTEP + 2], sg[LB_ASTEP + 2];
    int n = steps + 1;
    float start = 1.0f, end = 0.0f;
    float step = (end - start) / (float)(n - 1);
    int half = n / 2;
    for (int i = 0; i < n; i++)
        sig[i] = i < half ? start + step * (float)i : end - step * (float)(n - i - 1);
    float sf = (float)shift, s1 = (float)(shift - 1.0);
    for (int i = 0; i < steps; i++) sg[i] = (sf * sig[i]) / (1.0f + s1 * sig[i]);
    sg[steps] = 0.0f;
    for (int i = 0; i < steps; i++) {
        ts[i] = sg[i] * 1000.0f;
        ds[i] = sg[i + 1] - sg[i];
    }
}

/* ---- device helpers ---- */
static int ck_hip(hipError_t e, const char *what) {
    if (e == hipSuccess) return 1;
    fprintf(stderr, "lingbot: %s: %s\n", what, hipGetErrorString(e));
    return 0;
}

#define CKH(x) do { if (!ck_hip((x), #x)) return -1; } while (0)

static int dalloc(void *pp, size_t bytes) {
    void **p = (void **)pp;
    if (hipMalloc(p, bytes) != hipSuccess) {
        fprintf(stderr, "lingbot: hipMalloc of %zu bytes failed\n", bytes);
        *p = NULL;
        return 0;
    }
    return 1;
}

static uint16_t *upw(lingbot *m, const char *name, size_t n) {
    const gguf_tensor *t = gguf_find(&m->g, name);
    if (!t) {
        fprintf(stderr, "lingbot: missing tensor %s\n", name);
        return NULL;
    }
    if (t->type != GGUF_T_BF16 || (size_t)gguf_nelem(t) != n) {
        fprintf(stderr, "lingbot: tensor %s has type %u and %lld elements, expected bf16 with %zu\n",
                name, t->type, (long long)gguf_nelem(t), n);
        return NULL;
    }
    void *d = NULL;
    if (!dalloc(&d, n * 2)) return NULL;
    if (hipMemcpy(d, t->data, n * 2, hipMemcpyHostToDevice) != hipSuccess) {
        fprintf(stderr, "lingbot: upload of %s failed\n", name);
        hipFree(d);
        return NULL;
    }
    return (uint16_t *)d;
}

/* A [rows][cols] weight stored with row stride ld (rows 4 KB apart alias DRAM channels). */
static uint16_t *upw_ld(lingbot *m, const char *name, int rows, int cols, int ld) {
    const gguf_tensor *t = gguf_find(&m->g, name);
    if (!t || t->type != GGUF_T_BF16 || gguf_nelem(t) != (int64_t)rows * cols) {
        fprintf(stderr, "lingbot: tensor %s missing or not bf16 [%d][%d]\n", name, rows, cols);
        return NULL;
    }
    void *d = NULL;
    if (!dalloc(&d, (size_t)rows * ld * 2)) return NULL;
    if (hipMemcpy2D(d, (size_t)ld * 2, t->data, (size_t)cols * 2, (size_t)cols * 2, rows,
                    hipMemcpyHostToDevice) != hipSuccess) {
        fprintf(stderr, "lingbot: upload of %s failed\n", name);
        hipFree(d);
        return NULL;
    }
    return (uint16_t *)d;
}

static uint16_t *upwi(lingbot *m, const char *fmt, int i, size_t n) {
    char nm[256];
    snprintf(nm, sizeof nm, fmt, i);
    return upw(m, nm, n);
}

#define LD(dst, expr) do { if (!((dst) = (expr))) goto fail; } while (0)

/* int8 copies of the block's linear weights used at M <= 32 (see lin_ld_q); the bf16 weights stay. */
static int lb_quant_block(lingbot *m, lb_block *b) {
    const size_t D = LB_D, F = LB_FFN;
    (void)m;
    const struct { const uint16_t *W; int ldw, N, K; } src[8] = {
        {b->qw, D, D, D}, {b->kw, D, D, D}, {b->vw, D, D, D}, {b->ow, D, D, D},
        {b->cqw, D, D, D}, {b->cow, D, D, D}, {b->uw, D, F, D}, {b->dw, LB_LDU, D, F},
    };
    /* VLA_I8_MASK (hex, bit i = weight i of qw kw vw ow cqw cow uw dw). Default c0: the FFN
     * pair only. All eight failed the gate (t5 0.39 > 0.333); the FFN pair passes. */
    const char *mk = getenv("VLA_I8_MASK");
    const unsigned mask = mk ? (unsigned)strtoul(mk, NULL, 16) : 0xc0u;
    for (int i = 0; i < 8; i++) {
        if (!((mask >> i) & 1u)) continue;
        lb_q8 *q = &b->q8[i];
        if (!dalloc(&q->w, (size_t)src[i].N * src[i].K) ||
            !dalloc(&q->s, (size_t)src[i].N * (src[i].K / 128) * 4))
            return -1;
        if (wam_quant_i8(src[i].W, src[i].ldw, q->w, q->s, src[i].N, src[i].K, 0) != 0) return -1;
    }
    return 0;
}

/* Loads the time conditioner (and the text projection when has_text). */
static int load_cond(lingbot *m, lb_cond *c, const char *pre, int has_text) {
    char nm[128];
    const size_t D = LB_D;
#define LDC(field, suffix, n) do { snprintf(nm, sizeof nm, "%s." suffix, pre); \
        LD(c->field, upw(m, nm, (n))); } while (0)
    if (has_text) {
        LDC(tw1, "text_l1.weight", D * LB_TDIM);
        LDC(tb1, "text_l1.bias", D);
        LDC(tw2, "text_l2.weight", D * D);
        LDC(tb2, "text_l2.bias", D);
    }
    LDC(l1w, "time_l1.weight", D * LB_FREQ);
    LDC(l1b, "time_l1.bias", D);
    LDC(l2w, "time_l2.weight", D * D);
    LDC(l2b, "time_l2.bias", D);
    LDC(pw, "time_proj.weight", 6 * D * D);
    LDC(pb, "time_proj.bias", 6 * D);
#undef LDC
    return 0;
fail:
    return -1;
}

static void lb_free_all(lingbot *m) {
    void *ptrs[] = {m->pw, m->pb, m->aw, m->ab, m->oss, m->ow, m->ob, m->aow, m->aob, m->din, m->h,
                    m->n1, m->q, m->k, m->v, m->ao, m->a, m->u, m->nout, m->tmpo, m->tmpT, m->text_in,
                    m->th1, m->text_h, m->tsin, m->t1, m->temb, m->tp, m->P,
                    m->acc, m->S, m->O32, m->stat, m->cosd, m->sind, m->slots_d, m->valid_d, m->pos_d,
                    m->vc.l1w, m->vc.l1b, m->vc.l2w, m->vc.l2b, m->vc.pw, m->vc.pb,
                    m->vc.tw1, m->vc.tb1, m->vc.tw2, m->vc.tb2,
                    m->ac.l1w, m->ac.l1b, m->ac.l2w, m->ac.l2b, m->ac.pw, m->ac.pb};
    for (size_t i = 0; i < sizeof ptrs / sizeof ptrs[0]; i++)
        if (ptrs[i]) hipFree(ptrs[i]);
    for (int l = 0; l < LB_NL; l++) {
        lb_block *b = &m->blk[l];
        void *bp[] = {b->sst, b->qw, b->qb, b->kw, b->kb, b->vw, b->vb, b->ow, b->ob, b->qn, b->kn,
                      b->n2w, b->n2b, b->cqw, b->cqb, b->ckw, b->ckb, b->cvw, b->cvb, b->cow, b->cob,
                      b->cqn, b->ckn, b->uw, b->ub, b->dw, b->db, b->tk, b->tv, b->kp, b->vp, b->kc, b->vc};
        for (size_t i = 0; i < sizeof bp / sizeof bp[0]; i++)
            if (bp[i]) hipFree(bp[i]);
        for (int i = 0; i < 8; i++) {
            if (b->q8[i].w) hipFree(b->q8[i].w);
            if (b->q8[i].s) hipFree(b->q8[i].s);
        }
    }
    if (m->blas) hipblasDestroy(m->blas);
    free(m->lat);
    free(m->pv);
    free(m->pa);
    free(m->cbuf);
    free(m->act);
    free(m->cos_h);
    free(m->sin_h);
    free(m->hin);
    free(m->hout);
    gguf_close(&m->g);
}

void lingbot_close(lingbot *m) {
    if (!m) return;
    lb_free_all(m);
    free(m);
}

lingbot *lingbot_open(const char *gguf, const char *norm, const char **err) {
    static char msg[256];
    if (err) *err = msg;
    lingbot *m = calloc(1, sizeof *m);
    if (m) m->cL = -1;
    if (!m) return NULL;
    if (gguf_open(&m->g, gguf) != 0) {
        snprintf(msg, sizeof msg, "cannot open %s", gguf);
        free(m);
        return NULL;
    }
    const size_t D = LB_D;
    const size_t F = LB_FFN;
    {
        const char *e = getenv("VLA_HIP_EXPERT_I8");
        m->i8 = e && e[0] == '1';
    }
    if (load_cond(m, &m->ac, "wvm.action_cond", 0) != 0) goto fail;
    if (load_cond(m, &m->vc, "wvm.cond", 1) != 0) goto fail;
    LD(m->pw, upw(m, "wvm.patch_embd_mlp.weight", D * 192));
    LD(m->pb, upw(m, "wvm.patch_embd_mlp.bias", D));
    LD(m->aw, upw(m, "wvm.action_embd.weight", D * LB_ACH));
    LD(m->ab, upw(m, "wvm.action_embd.bias", D));
    LD(m->oss, upw(m, "wvm.output_scale_shift", 2 * D));
    LD(m->ow, upw(m, "wvm.output_proj.weight", 192 * D));
    LD(m->ob, upw(m, "wvm.output_proj.bias", 192));
    LD(m->aow, upw(m, "wvm.action_out.weight", LB_ACH * D));
    LD(m->aob, upw(m, "wvm.action_out.bias", LB_ACH));
    for (int l = 0; l < LB_NL; l++) {
        lb_block *b = &m->blk[l];
        LD(b->sst, upwi(m, "wvm.blk.%d.scale_shift", l, 6 * D));
        LD(b->qw, upwi(m, "wvm.blk.%d.self_attn.q.weight", l, D * D));
        LD(b->qb, upwi(m, "wvm.blk.%d.self_attn.q.bias", l, D));
        LD(b->kw, upwi(m, "wvm.blk.%d.self_attn.k.weight", l, D * D));
        LD(b->kb, upwi(m, "wvm.blk.%d.self_attn.k.bias", l, D));
        LD(b->vw, upwi(m, "wvm.blk.%d.self_attn.v.weight", l, D * D));
        LD(b->vb, upwi(m, "wvm.blk.%d.self_attn.v.bias", l, D));
        LD(b->ow, upwi(m, "wvm.blk.%d.self_attn.o.weight", l, D * D));
        LD(b->ob, upwi(m, "wvm.blk.%d.self_attn.o.bias", l, D));
        LD(b->qn, upwi(m, "wvm.blk.%d.self_attn.q_norm.weight", l, D));
        LD(b->kn, upwi(m, "wvm.blk.%d.self_attn.k_norm.weight", l, D));
        LD(b->n2w, upwi(m, "wvm.blk.%d.cross_norm.weight", l, D));
        LD(b->n2b, upwi(m, "wvm.blk.%d.cross_norm.bias", l, D));
        LD(b->cqw, upwi(m, "wvm.blk.%d.cross_attn.q.weight", l, D * D));
        LD(b->cqb, upwi(m, "wvm.blk.%d.cross_attn.q.bias", l, D));
        LD(b->ckw, upwi(m, "wvm.blk.%d.cross_attn.k.weight", l, D * D));
        LD(b->ckb, upwi(m, "wvm.blk.%d.cross_attn.k.bias", l, D));
        LD(b->cvw, upwi(m, "wvm.blk.%d.cross_attn.v.weight", l, D * D));
        LD(b->cvb, upwi(m, "wvm.blk.%d.cross_attn.v.bias", l, D));
        LD(b->cow, upwi(m, "wvm.blk.%d.cross_attn.o.weight", l, D * D));
        LD(b->cob, upwi(m, "wvm.blk.%d.cross_attn.o.bias", l, D));
        LD(b->cqn, upwi(m, "wvm.blk.%d.cross_attn.q_norm.weight", l, D));
        LD(b->ckn, upwi(m, "wvm.blk.%d.cross_attn.k_norm.weight", l, D));
        LD(b->uw, upwi(m, "wvm.blk.%d.ffn_up.weight", l, F * D));
        LD(b->ub, upwi(m, "wvm.blk.%d.ffn_up.bias", l, F));
        {
            char nm[96];
            snprintf(nm, sizeof nm, "wvm.blk.%d.ffn_down.weight", l);
            LD(b->dw, upw_ld(m, nm, LB_D, LB_FFN, LB_LDU));
        }
        LD(b->db, upwi(m, "wvm.blk.%d.ffn_down.bias", l, D));
        if (m->i8 && lb_quant_block(m, b)) goto fail;
        if (!dalloc(&b->tk, (size_t)2 * LB_TXT * D * 2)) goto fail;
        if (!dalloc(&b->tv, (size_t)2 * LB_TXT * D * 2)) goto fail;
        if (!dalloc(&b->kp, (size_t)2 * LB_CAP * D * 2)) goto fail;
        if (!dalloc(&b->vp, (size_t)2 * LB_CAP * D * 2)) goto fail;
        if (!dalloc(&b->kc, (size_t)2 * LB_CAP * D * 2) || !dalloc(&b->vc, (size_t)2 * LB_CAPP * D * 2)) goto fail;
    }
    {
        size_t R = LB_MAXR, T = 2 * LB_TXT;
        if (!dalloc(&m->din, R * D * 2) || !dalloc(&m->h, R * D * 2) || !dalloc(&m->n1, R * D * 2) ||
            !dalloc(&m->q, R * D * 2) || !dalloc(&m->k, R * D * 2) || !dalloc(&m->v, R * D * 2) ||
            !dalloc(&m->ao, R * D * 2) || !dalloc(&m->a, R * D * 2) || !dalloc(&m->u, R * LB_LDU * 2) ||
            !dalloc(&m->nout, R * D * 2) || !dalloc(&m->tmpo, R * D * 2) || !dalloc(&m->tmpT, T * D * 2) ||
            !dalloc(&m->text_in, T * LB_TDIM * 2) || !dalloc(&m->th1, T * D * 2) ||
            !dalloc(&m->text_h, T * D * 2))
            goto fail;
        if (!dalloc(&m->tsin, LB_MAXF * LB_FREQ * 2) || !dalloc(&m->t1, LB_MAXF * D * 2) ||
            !dalloc(&m->temb, LB_MAXF * D * 2) || !dalloc(&m->tp, LB_MAXF * 6 * D * 2))
            goto fail;
        size_t accn = R * F > T * D ? R * F : T * D;
        if (!dalloc(&m->acc, accn * 4) || !dalloc(&m->O32, (size_t)WAM_MAXB * LB_MAXN * D * 4) ||
            !dalloc(&m->stat, (size_t)2 * LB_NH * LB_MAXN * WAM_MAXB * 4))
            goto fail;
        if (!dalloc(&m->S, (size_t)LB_NH * LB_MAXN * LB_CAP * 4)) goto fail;
        if (!dalloc(&m->P, (size_t)LB_NH * LB_MAXN * LB_CAPP * 2)) goto fail;
        if (!dalloc(&m->cosd, (size_t)LB_MAXN * LB_HALF * 4) || !dalloc(&m->sind, (size_t)LB_MAXN * LB_HALF * 4))
            goto fail;
        if (!dalloc(&m->slots_d, (size_t)LB_MAXN * 4) || !dalloc(&m->valid_d, (size_t)LB_CAP * 4) ||
            !dalloc(&m->pos_d, (size_t)LB_MAXN * 4))
            goto fail;
    }
    m->lat = malloc(sizeof(float) * LB_CH * LB_MAXF * LB_PX);
    m->pv = malloc(sizeof(float) * 2 * LB_CH * LB_MAXF * LB_PX);
    m->pa = malloc(sizeof(float) * 2 * LB_ACH * LB_NA);
    m->cbuf = malloc(sizeof(float) * LB_CH * LB_MAXF * LB_PX);
    m->act = malloc(sizeof(float) * LB_ACH * LB_NA);
    m->cos_h = malloc(sizeof(float) * LB_MAXN * LB_HALF);
    m->sin_h = malloc(sizeof(float) * LB_MAXN * LB_HALF);
    m->hin = malloc(2 * LB_MAXR * 192);
    m->hout = malloc(2 * LB_MAXR * 192);
    if (!m->lat || !m->pv || !m->pa || !m->cbuf || !m->act || !m->cos_h || !m->sin_h || !m->hin || !m->hout)
        goto fail;
    if (hipblasCreate(&m->blas) != HIPBLAS_STATUS_SUCCESS) {
        snprintf(msg, sizeof msg, "hipblasCreate failed");
        lingbot_close(m);
        return NULL;
    }
    lb_sched(LB_VSTEP, 5.0, m->vts, m->vds);
    lb_sched(LB_ASTEP, 0.05, m->ats, m->ads);
    if (norm) {
        float buf[2 * LB_ACH];
        FILE *f = fopen(norm, "rb");
        if (!f || fread(buf, sizeof buf[0], 2 * LB_ACH, f) != 2 * LB_ACH) {
            if (f) fclose(f);
            snprintf(msg, sizeof msg, "cannot read norm stats %s (60 f32: q01[30], q99[30])", norm);
            lingbot_close(m);
            return NULL;
        }
        fclose(f);
        memcpy(m->q01, buf, sizeof m->q01);
        memcpy(m->q99, buf + LB_ACH, sizeof m->q99);
    }
    memset(m->id, 0xff, sizeof m->id); /* -1 */
    m->st = 0;
    return m;
fail:
    snprintf(msg, sizeof msg, "weight or buffer allocation failed (see stderr)");
    lingbot_close(m);
    return NULL;
}

int lingbot_frame_st(const lingbot *m) { return m->st; }

/* ---- linear layers: Y = act(X W^T + b), W [out][in] row-major (torch layout), row
 * strides ldw / ldx / ldy; WMMA kernels, hipBLAS only where in is not a multiple of 32 ---- */
/* q: the int8 copy of W (dense [out][in]) or NULL; used for M <= 32 (the action rows). */
static int lin_ld_q(lingbot *m, const uint16_t *W, const lb_q8 *q, int ldw, const uint16_t *b,
                    const uint16_t *X, int ldx, int M, int in, int out, int act, uint16_t *Y, int ldy) {
    if (q && q->w && M <= 32 && wam_gemm_i8_ld(q->w, q->s, X, ldx, b, Y, ldy, M, in, out, act, 0) == 0)
        return 0;
    if (wam_gemm_ld(W, ldw, X, ldx, b, Y, ldy, M, in, out, act, 0) == 0) return 0;
    if (ldy != out) {
        fprintf(stderr, "lingbot: no GEMM for in %d with a strided output\n", in);
        return -1;
    }
    const float alpha = 1.0f, beta = 0.0f;
    if (hipblasGemmEx(m->blas, HIPBLAS_OP_T, HIPBLAS_OP_N, out, M, in, &alpha, W, HIP_R_16BF, ldw, X,
                      HIP_R_16BF, ldx, &beta, m->acc, HIP_R_32F, out, HIPBLAS_COMPUTE_32F,
                      HIPBLAS_GEMM_DEFAULT) != HIPBLAS_STATUS_SUCCESS) {
        fprintf(stderr, "lingbot: hipblasGemmEx failed (M %d in %d out %d)\n", M, in, out);
        return -1;
    }
    wam_bias_act(m->acc, b, Y, M, out, act, 0);
    return 0;
}

static int lin_ld(lingbot *m, const uint16_t *W, int ldw, const uint16_t *b, const uint16_t *X,
                  int ldx, int M, int in, int out, int act, uint16_t *Y, int ldy) {
    return lin_ld_q(m, W, NULL, ldw, b, X, ldx, M, in, out, act, Y, ldy);
}

static int lin(lingbot *m, const uint16_t *W, const uint16_t *b, const uint16_t *X, int M, int in,
               int out, int act, uint16_t *Y) {
    return lin_ld(m, W, in, b, X, in, M, in, out, act, Y, out);
}

static int lin_q(lingbot *m, const uint16_t *W, const lb_q8 *q, const uint16_t *b, const uint16_t *X,
                 int M, int in, int out, int act, uint16_t *Y) {
    return lin_ld_q(m, W, q, in, b, X, in, M, in, out, act, Y, out);
}

/* ---- timestep embedding: temb [F][D] (bf16) and the block modulation tp [F][6][D] ---- */
static int lb_time(lingbot *m, const lb_cond *c, const float *tf, int F) {
    const int D = LB_D;
    uint16_t hs[LB_MAXF * LB_FREQ];
    const float kneg = (float)(-log(10000.0));
    for (int f = 0; f < F; f++) {
        for (int i = 0; i < LB_FREQ / 2; i++) {
            float freq = expf((kneg * (float)i) / 128.0f);
            float arg = tf[f] * freq;
            hs[f * LB_FREQ + i] = f2bf(cosf(arg));
            hs[f * LB_FREQ + LB_FREQ / 2 + i] = f2bf(sinf(arg));
        }
    }
    CKH(hipMemcpy(m->tsin, hs, (size_t)F * LB_FREQ * 2, hipMemcpyHostToDevice));
    if (lin(m, c->l1w, c->l1b, m->tsin, F, LB_FREQ, D, 2, m->t1)) return -1; /* silu */
    if (lin(m, c->l2w, c->l2b, m->t1, F, D, D, 0, m->temb)) return -1;
    wam_silu(m->temb, m->t1, F * D, 0);
    if (lin(m, c->pw, c->pb, m->t1, F, D, 6 * D, 0, m->tp)) return -1;
    return 0;
}

/* ---- rotary tables [N][64]: frame, height, width pairs (22, 21, 21), theta 1e4 ---- */
static int lb_rope(lingbot *m, int mode, int st, int N) {
    double fb[22], hb[21];
    for (int k = 0; k < 22; k++) fb[k] = 1.0 / pow(10000.0, (double)(2 * k) / 44.0);
    for (int k = 0; k < 21; k++) hb[k] = 1.0 / pow(10000.0, (double)(2 * k) / 42.0);
    for (int t = 0; t < N; t++) {
        double pf, ph, pw;
        if (mode == 0) {
            int fl = t / LB_TPF, hh = (t % LB_TPF) / 8, ww = t % 8;
            pf = (double)(st + fl);
            ph = (double)hh;
            pw = (double)ww;
        } else {
            int fl = t / 4, nn = t % 4;
            float pff = (float)(st + fl) + (float)(nn + 1) / 5.0f; /* f32 frame + offset */
            pf = (double)pff;
            ph = -1.0;
            pw = -1.0;
        }
        for (int p = 0; p < LB_HALF; p++) {
            double pos, base;
            if (p < 22) {
                pos = pf;
                base = fb[p];
            } else if (p < 43) {
                pos = ph;
                base = hb[p - 22];
            } else {
                pos = pw;
                base = hb[p - 43];
            }
            float ang = (float)(pos * base);
            m->cos_h[t * LB_HALF + p] = cosf(ang);
            m->sin_h[t * LB_HALF + p] = sinf(ang);
        }
    }
    CKH(hipMemcpy(m->cosd, m->cos_h, (size_t)N * LB_HALF * 4, hipMemcpyHostToDevice));
    CKH(hipMemcpy(m->sind, m->sin_h, (size_t)N * LB_HALF * 4, hipMemcpyHostToDevice));
    return 0;
}

/* ---- KV cache slots (WanAttention.allocate_slots / _next_cache_id / update_cache) ---- */
static const int64_t *g_sort_ids;

static int cmp_slot(const void *a, const void *b) {
    int i = *(const int *)a, j = *(const int *)b;
    if (g_sort_ids[i] != g_sort_ids[j]) return g_sort_ids[i] < g_sort_ids[j] ? -1 : 1;
    return (i > j) - (i < j);
}

/* Takes the first N free slots (evicting the lowest ids when short) and writes their
 * metadata. Returns the new id, or -1 when the cache cannot hold N entries. */
static int lb_alloc(lingbot *m, int N, int *slots, int is_pred) {
    int nfree = 0;
    for (int i = 0; i < LB_CAP; i++)
        if (!m->mask[i]) nfree++;
    if (nfree < N) {
        static int used[LB_CAP];
        int nu = 0;
        for (int i = 0; i < LB_CAP; i++)
            if (m->mask[i]) used[nu++] = i;
        g_sort_ids = m->id;
        qsort(used, nu, sizeof(int), cmp_slot);
        int need = N - nfree;
        for (int j = 0; j < need; j++) {
            m->mask[used[j]] = 0;
            m->id[used[j]] = -1;
        }
    }
    int k = 0;
    for (int i = 0; i < LB_CAP && k < N; i++)
        if (!m->mask[i]) slots[k++] = i;
    if (k < N) {
        fprintf(stderr, "lingbot: cache has no room for %d entries\n", N);
        return -1;
    }
    int64_t mx = -1;
    int any = 0;
    for (int i = 0; i < LB_CAP; i++)
        if (m->mask[i]) {
            any = 1;
            if (m->id[i] > mx) mx = m->id[i];
        }
    int64_t nid = any ? mx + 1 : 0;
    for (int j = 0; j < N; j++) {
        m->mask[slots[j]] = 1;
        m->id[slots[j]] = nid;
        m->isp[slots[j]] = (uint8_t)is_pred;
    }
    return (int)nid;
}

/* ---- debugging: LINGBOT_DUMP=DIR writes the first forward pass's activations as f32 ---- */
static const char *g_dump;

static void dump_bf16(const char *name, const uint16_t *dptr, size_t n) {
    if (!g_dump) return;
    uint16_t *hb = malloc(n * 2);
    float *hf = malloc(n * 4);
    char path[1024];
    if (hb && hf && hipMemcpy(hb, dptr, n * 2, hipMemcpyDeviceToHost) == hipSuccess) {
        for (size_t i = 0; i < n; i++) hf[i] = bf2f(hb[i]);
        snprintf(path, sizeof path, "%s/%s.f32", g_dump, name);
        FILE *f = fopen(path, "wb");
        if (f) {
            fwrite(hf, 4, n, f);
            fclose(f);
        }
    }
    free(hb);
    free(hf);
}

/* ---- one forward pass ----
 * mode 0: video, x [48][F][128] f32 (bf16 values), N = 32 F tokens; out [2][48][F][128].
 * mode 1: action, x [30][4][4] (c, f, n), N = 16; out [2][30][4][4].
 * Batch 0 is the conditional prompt, batch 1 the empty one; both get the same input. */
static int lb_forward(lingbot *m, int mode, const float *x, const float *tf, int F, int update, float *out) {
    const int D = LB_D;
    const int N = mode == 0 ? F * LB_TPF : LB_NA;
    /* An action denoise step uses the conditional prompt's output only (guidance 1, and its
     * slots are freed afterwards), so it skips the empty prompt's batch element; every row
     * is independent, so the rest is bitwise what the two-batch step gives. */
    const int NB = mode == 1 && update == 0 ? 1 : 2;
    const int R = NB * N;
    const int tpf = N / F;
    const int ch = mode == 0 ? 192 : LB_ACH;
    int slots[LB_MAXN];
    static int valid[LB_CAP];
    static int calls;
    g_dump = calls++ == 0 ? getenv("LINGBOT_DUMP") : NULL;

    /* input tokens */
    if (mode == 0) {
        for (int t = 0; t < N; t++) {
            int fl = t / LB_TPF, hh = (t % LB_TPF) / 8, ww = t % 8;
            for (int c = 0; c < LB_CH; c++)
                for (int i = 0; i < 2; i++)
                    for (int j = 0; j < 2; j++) {
                        int y = hh * 2 + i, xx = ww * 2 + j;
                        m->hin[t * 192 + c * 4 + i * 2 + j] = f2bf(x[(c * F + fl) * LB_PX + y * 16 + xx]);
                    }
        }
    } else {
        for (int t = 0; t < N; t++)
            for (int c = 0; c < LB_ACH; c++)
                m->hin[t * ch + c] = c < LB_USED ? f2bf(x[c * LB_NA + t]) : 0;
    }
    if (NB == 2) memcpy(m->hin + (size_t)N * ch, m->hin, (size_t)N * ch * 2);
    CKH(hipMemcpy(m->din, m->hin, (size_t)R * ch * 2, hipMemcpyHostToDevice));
    if (mode == 0) {
        if (lin(m, m->pw, m->pb, m->din, R, 192, D, 0, m->h)) return -1;
    } else {
        if (lin(m, m->aw, m->ab, m->din, R, LB_ACH, D, 0, m->h)) return -1;
    }
    dump_bf16("embed", m->h, (size_t)R * D);

    const lb_cond *c = mode == 0 ? &m->vc : &m->ac;
    if (lb_time(m, c, tf, F)) return -1;
    if (lb_rope(m, mode, m->st, N)) return -1;

    int nid = lb_alloc(m, N, slots, update == 1);
    if (nid < 0) return -1;
    int L = 0;
    for (int i = 0; i < LB_CAP; i++)
        if (m->mask[i]) valid[L++] = i;
    const int Lp = WAM_LPAD(L);
    CKH(hipMemcpy(m->slots_d, slots, (size_t)N * 4, hipMemcpyHostToDevice));
    /* The compacted keys and values (kc / vc of every block) match the valid list of the
     * forward that built them. Within a denoise loop the list is the same, so a step only
     * writes its own N rows into them at their ranks; any other list rebuilds them. */
    const int reuse = m->cL == L && !memcmp(m->cvalid, valid, (size_t)L * sizeof(int));
    if (reuse) {
        int pos[LB_MAXN];
        for (int j = 0; j < N; j++) {
            int lo = 0, hi = L - 1; /* valid is ascending, slots[j] is in it */
            while (lo < hi) {
                int mid = (lo + hi) / 2;
                if (valid[mid] < slots[j]) lo = mid + 1;
                else hi = mid;
            }
            pos[j] = lo;
        }
        CKH(hipMemcpy(m->pos_d, pos, (size_t)N * 4, hipMemcpyHostToDevice));
    } else {
        m->cL = -1;
        CKH(hipMemcpy(m->valid_d, valid, (size_t)L * 4, hipMemcpyHostToDevice));
    }

    for (int l = 0; l < LB_NL; l++) {
        lb_block *b = &m->blk[l];
        /* self-attention */
        wam_ln_adaln(m->h, m->n1, b->sst, m->tp, R, N, tpf, 1, 0, D, 0);
        if (lin_q(m, b->qw, &b->q8[0], b->qb, m->n1, R, D, D, 0, m->q)) return -1;
        if (lin_q(m, b->kw, &b->q8[1], b->kb, m->n1, R, D, D, 0, m->k)) return -1;
        if (lin_q(m, b->vw, &b->q8[2], b->vb, m->n1, R, D, D, 0, m->v)) return -1;
        if (l == 0) {
            dump_bf16("b0_n1", m->n1, (size_t)R * D);
            dump_bf16("b0_q", m->q, (size_t)R * D);
            dump_bf16("b0_k", m->k, (size_t)R * D);
            dump_bf16("b0_v", m->v, (size_t)R * D);
        }
        wam_rmsnorm(m->q, m->q, b->qn, R, D, LB_RMS_EPS, 0);
        wam_rmsnorm(m->k, m->k, b->kn, R, D, LB_RMS_EPS, 0);
        if (l == 0) {
            dump_bf16("b0_qn", m->q, (size_t)R * D);
            dump_bf16("b0_kn", m->k, (size_t)R * D);
        }
        wam_rope(m->q, m->cosd, m->sind, R, N, D, LB_DH, 0);
        wam_rope(m->k, m->cosd, m->sind, R, N, D, LB_DH, 0);
        wam_scatter_rows(m->k, b->kp, m->slots_d, NB, N, LB_CAP, D, 0);
        wam_scatter_rows(m->v, b->vp, m->slots_d, NB, N, LB_CAP, D, 0);
        if (reuse) {
            wam_scatter_rows(m->k, b->kc, m->pos_d, NB, N, L, D, 0);
            wam_scatter_vt(m->v, b->vc, m->pos_d, NB, N, Lp, D, 0);
        } else {
            wam_gather_rows(b->kp, m->valid_d, b->kc, 2, L, LB_CAP, D, 0);
            wam_gather_vt(b->vp, m->valid_d, b->vc, 2, L, Lp, LB_CAP, D, 0);
        }
        for (int bb = 0; bb < NB; bb++)
            if (wam_attention(m->q + (size_t)bb * N * D, b->kc + (size_t)bb * L * D,
                              b->vc + (size_t)bb * D * Lp, m->ao + (size_t)bb * N * D, m->S, m->P,
                              m->O32, m->stat, N, L, D, LB_NH, 0))
                return -1;
        if (l == 0) dump_bf16("b0_ao", m->ao, (size_t)R * D);
        if (lin_q(m, b->ow, &b->q8[3], b->ob, m->ao, R, D, D, 0, m->a)) return -1;
        if (l == 0) dump_bf16("b0_attn1", m->a, (size_t)R * D);
        wam_residual_gate(m->h, m->a, b->sst, m->tp, R, N, tpf, 2, D, 0);
        /* cross-attention to the prompt */
        wam_ln_affine(m->h, m->n1, b->n2w, b->n2b, R, D, 0);
        if (lin_q(m, b->cqw, &b->q8[4], b->cqb, m->n1, R, D, D, 0, m->q)) return -1;
        wam_rmsnorm(m->q, m->q, b->cqn, R, D, LB_RMS_EPS, 0);
        for (int bb = 0; bb < NB; bb++)
            if (wam_attention(m->q + (size_t)bb * N * D, b->tk + (size_t)bb * LB_TXT * D,
                              b->tv + (size_t)bb * D * LB_TXT, m->ao + (size_t)bb * N * D, m->S, m->P,
                              m->O32, m->stat, N, LB_TXT, D, LB_NH, 0))
                return -1;
        if (lin_q(m, b->cow, &b->q8[5], b->cob, m->ao, R, D, D, 0, m->a)) return -1;
        if (l == 0) dump_bf16("b0_attn2", m->a, (size_t)R * D);
        wam_residual_add(m->h, m->a, R * D, 0);
        /* feed-forward */
        wam_ln_adaln(m->h, m->n1, b->sst, m->tp, R, N, tpf, 4, 3, D, 0);
        if (lin_ld_q(m, b->uw, &b->q8[6], D, b->ub, m->n1, D, R, D, LB_FFN, 1, m->u, LB_LDU)) return -1;
        if (lin_ld_q(m, b->dw, &b->q8[7], LB_LDU, b->db, m->u, LB_LDU, R, LB_FFN, D, 0, m->a, D)) return -1;
        if (l == 0) dump_bf16("b0_ffn", m->a, (size_t)R * D);
        wam_residual_gate(m->h, m->a, b->sst, m->tp, R, N, tpf, 5, D, 0);
        if (g_dump) {
            char nm[16];
            snprintf(nm, sizeof nm, "blk%02d", l);
            dump_bf16(nm, m->h, (size_t)R * D);
        }
    }

    if (!reuse) {
        memcpy(m->cvalid, valid, (size_t)L * sizeof(int));
        m->cL = L;
    }

    /* head */
    wam_ln_final(m->h, m->nout, m->oss, m->temb, R, N, tpf, D, 0);
    if (mode == 0) {
        if (lin(m, m->ow, m->ob, m->nout, R, D, 192, 0, m->tmpo)) return -1;
    } else {
        if (lin(m, m->aow, m->aob, m->nout, R, D, LB_ACH, 0, m->tmpo)) return -1;
    }
    CKH(hipMemcpy(m->hout, m->tmpo, (size_t)R * ch * 2, hipMemcpyDeviceToHost));
    dump_bf16("out", m->tmpo, (size_t)R * ch);
    if (mode == 0) {
        for (int bb = 0; bb < NB; bb++)
            for (int t = 0; t < N; t++) {
                int fl = t / LB_TPF, hh = (t % LB_TPF) / 8, ww = t % 8;
                for (int n = 0; n < 4; n++)
                    for (int cc = 0; cc < LB_CH; cc++) {
                        int y = hh * 2 + n / 2, xx = ww * 2 + n % 2;
                        out[((size_t)bb * LB_CH + cc) * F * LB_PX + ((size_t)fl * LB_PX) + y * 16 + xx] =
                            bf2f(m->hout[((size_t)bb * N + t) * 192 + n * LB_CH + cc]);
                    }
            }
    } else {
        for (int bb = 0; bb < NB; bb++)
            for (int t = 0; t < N; t++)
                for (int cc = 0; cc < LB_ACH; cc++)
                    out[((size_t)bb * LB_ACH + cc) * LB_NA + t] =
                        bf2f(m->hout[((size_t)bb * N + t) * LB_ACH + cc]);
    }

    if (update == 0)
        for (int j = 0; j < N; j++) m->mask[slots[j]] = 0;
    return 0;
}

/* ---- text: UMT5 embeddings to the per-block cross-attention keys and values ---- */
int lingbot_reset(lingbot *m, const uint16_t *text_cond, const uint16_t *text_uncond) {
    const int D = LB_D;
    const int T = 2 * LB_TXT;
    const lb_cond *c = &m->vc;
    size_t tb = (size_t)LB_TXT * LB_TDIM * 2;
    CKH(hipMemcpy(m->text_in, text_cond, tb, hipMemcpyHostToDevice));
    CKH(hipMemcpy((uint8_t *)m->text_in + tb, text_uncond, tb, hipMemcpyHostToDevice));
    if (lin(m, c->tw1, c->tb1, m->text_in, T, LB_TDIM, D, 1, m->th1)) return -1; /* gelu-tanh */
    if (lin(m, c->tw2, c->tb2, m->th1, T, D, D, 0, m->text_h)) return -1;
    for (int l = 0; l < LB_NL; l++) {
        lb_block *b = &m->blk[l];
        if (lin(m, b->ckw, b->ckb, m->text_h, T, D, D, 0, m->tmpT)) return -1;
        wam_rmsnorm(m->tmpT, b->tk, b->ckn, T, D, LB_RMS_EPS, 0);
        if (lin(m, b->cvw, b->cvb, m->text_h, T, D, D, 0, m->tmpT)) return -1;
        for (int bb = 0; bb < 2; bb++)
            wam_transpose(m->tmpT + (size_t)bb * LB_TXT * D, b->tv + (size_t)bb * D * LB_TXT, LB_TXT, D, 0);
    }
    CKH(hipDeviceSynchronize());
    /* a new episode: empty cache, no initial frame */
    memset(m->mask, 0, sizeof m->mask);
    memset(m->isp, 0, sizeof m->isp);
    memset(m->id, 0xff, sizeof m->id);
    m->st = 0;
    m->has_init = 0;
    m->cL = -1;
    return 0;
}

/* ---- one chunk: the video denoise (20 steps + the cache-pad step), then the actions
 * (50 steps + pad), with CFG on the video and the checkpoint's schedulers ---- */
int lingbot_predict(lingbot *m, const float *init_latent, const float *noise_lat,
                    const float *noise_act, float *out_act, float *out_lat) {
    const int cond = m->st == 0;
    const int VN = LB_CH * LB_NF * LB_PX;
    if (cond) {
        if (!init_latent) {
            fprintf(stderr, "lingbot: the first chunk needs the initial latent\n");
            return -1;
        }
        for (int i = 0; i < LB_CH * LB_PX; i++) m->init[i] = rbf(init_latent[i]);
        m->has_init = 1;
    }
    float *lat = m->lat;
    for (int i = 0; i < VN; i++) lat[i] = rbf(noise_lat[i]);
    if (cond)
        for (int c = 0; c < LB_CH; c++) memcpy(lat + (size_t)c * LB_NF * LB_PX, m->init + (size_t)c * LB_PX, LB_PX * 4);

    float tf[LB_NF];
    for (int i = 0; i <= LB_VSTEP; i++) {
        int last = i == LB_VSTEP;
        float t = last ? 0.0f : m->vts[i];
        for (int f = 0; f < LB_NF; f++) tf[f] = t;
        if (cond) tf[0] = 0.0f;
        if (lb_forward(m, 0, lat, tf, LB_NF, last ? 1 : 0, m->pv)) return -1;
        if (!last) {
            const float *pc = m->pv, *pu = m->pv + VN;
            for (int e = 0; e < VN; e++) {
                float diff = rbf(pc[e] - pu[e]);
                float scaled = rbf(LB_VGS * diff);
                float p = rbf(pu[e] + scaled);
                lat[e] = rbf(lat[e] + rbf(p * m->vds[i]));
            }
            if (cond)
                for (int c = 0; c < LB_CH; c++)
                    memcpy(lat + (size_t)c * LB_NF * LB_PX, m->init + (size_t)c * LB_PX, LB_PX * 4);
        }
    }

    float *act = m->act;
    for (int i = 0; i < LB_ACH * LB_NA; i++) act[i] = rbf(noise_act[i]);
    for (int i = 0; i <= LB_ASTEP; i++) {
        int last = i == LB_ASTEP;
        float t = last ? 0.0f : m->ats[i];
        for (int f = 0; f < LB_NF; f++) tf[f] = t;
        if (cond) {
            tf[0] = 0.0f;
            for (int c = 0; c < LB_ACH; c++)
                for (int n = 0; n < 4; n++) act[c * LB_NA + n] = 0.0f;
        }
        if (lb_forward(m, 1, act, tf, LB_NF, last ? 1 : 0, m->pa)) return -1;
        if (!last) {
            for (int c = 0; c < LB_USED; c++)
                for (int j = 0; j < LB_NA; j++) {
                    int e = c * LB_NA + j;
                    float pred = m->pa[e]; /* batch 0: conditional (guidance 1: no mix) */
                    act[e] = rbf(act[e] + rbf(pred * m->ads[i]));
                }
            if (cond)
                for (int c = 0; c < LB_ACH; c++)
                    for (int n = 0; n < 4; n++) act[c * LB_NA + n] = 0.0f;
        }
    }

    /* postprocess: (a + 1) / 2 * (q99 - q01 + eps) + q01 on the used channels */
    for (int c = 0; c < LB_USED; c++) {
        float dq = m->q99[c] - m->q01[c];
        float r = dq + 1e-6f;
        for (int j = 0; j < LB_NA; j++) {
            float a1 = rbf(rbf(act[c * LB_NA + j]) + 1.0f);
            float a2 = rbf(a1 / 2.0f);
            out_act[c * LB_NA + j] = a2 * r + m->q01[c];
        }
    }
    memcpy(out_lat, lat, sizeof(float) * VN);
    return 0;
}

/* ---- cache update: the chunk's frames and executed actions enter the KV cache ---- */
int lingbot_cache_update(lingbot *m, const float *latent, int Fp, const float *state) {
    /* drop the prediction-only entries (WanTransformer3DModel.clear_pred_cache) */
    for (int i = 0; i < LB_CAP; i++)
        if (m->isp[i]) m->mask[i] = 0;

    int Ft = Fp;
    float *lf = m->cbuf;
    if (m->st == 0) {
        if (!m->has_init) {
            fprintf(stderr, "lingbot: cache update before the first predict\n");
            return -1;
        }
        Ft = 1 + Fp;
        for (int c = 0; c < LB_CH; c++) {
            memcpy(lf + (size_t)c * Ft * LB_PX, m->init + (size_t)c * LB_PX, LB_PX * 4);
            memcpy(lf + ((size_t)c * Ft + 1) * LB_PX, latent + (size_t)c * Fp * LB_PX, (size_t)Fp * LB_PX * 4);
        }
    } else {
        memcpy(lf, latent, (size_t)LB_CH * Fp * LB_PX * 4);
    }
    if (Ft > LB_MAXF) {
        fprintf(stderr, "lingbot: cache update of %d frames\n", Ft);
        return -1;
    }
    float tf[LB_MAXF] = {0};
    if (lb_forward(m, 0, lf, tf, Ft, 2, m->pv)) return -1;

    /* the executed chunk: (s - q01) / (q99 - q01 + eps) * 2 - 1, unused channels zero */
    float *an = m->act;
    for (int i = 0; i < LB_ACH * LB_NA; i++) an[i] = 0.0f;
    for (int c = 0; c < LB_USED; c++) {
        float dq = m->q99[c] - m->q01[c];
        float den = dq + 1e-6f;
        for (int j = 0; j < LB_NA; j++) {
            double v = ((double)state[c * LB_NA + j] - m->q01[c]) / (double)den * 2.0 - 1.0;
            an[c * LB_NA + j] = rbf((float)v);
        }
    }
    float tfa[LB_NF] = {0};
    if (lb_forward(m, 1, an, tfa, LB_NF, 2, m->pa)) return -1;
    m->st += Ft;
    return 0;
}
