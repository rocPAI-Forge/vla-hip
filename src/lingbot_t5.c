/* UMT5-XXL encoder (google/umt5-xxl as LingBot-VA's text_encoder): 24 blocks, d_model 4096,
 * 64 heads of 64, gated gelu_new FFN of 10240, a relative position bias per block, T5 RMS norms.
 * Follows transformers' UMT5EncoderModel in bf16: every tensor it materialises is rounded to
 * bf16, the attention has no 1/sqrt(d) and the final norm closes the stack. The sequences are
 * run unpadded: the reference pads to 512 and masks the padding, which leaves the real rows as
 * they are, and zeroes the rows past the tokens, which this does as it copies out.
 */
#include "lingbot_t5.h"

#include "gguf.h"
#include "wam.h"

#include <hip/hip_runtime_api.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#define NL    24
#define D     4096
#define FF    10240
#define TMAX  1024              /* rows per call */
#define EPS   1e-6f

struct lb_t5 {
    gguf_file g;
    hipStream_t s;
    const gguf_tensor *emb, *fnorm;
    const gguf_tensor *blk[NL][11];     /* attn_norm q k v o rel ffn_norm wi_0 wi_1 wo */
    uint16_t *wq, *wk, *wv, *wo, *wi0, *wi1, *wwo, *n1, *n2, *rel, *fn, *zero;
    uint16_t *x, *nx, *q, *k, *v, *ao, *fa, *fb;
    int *off, *seq;
    uint16_t *host_x;
};

static const char *BLK[11] = {"attn_norm", "attn.q", "attn.k", "attn.v", "attn.o", "attn.rel_bias",
                              "ffn_norm", "ffn.wi_0", "ffn.wi_1", "ffn.wo", NULL};

static int ck(hipError_t e, const char *what) {
    if (e == hipSuccess) return 1;
    fprintf(stderr, "lingbot_t5: %s: %s\n", what, hipGetErrorString(e));
    return 0;
}
#define CK(x) do { if (!ck((x), #x)) return -1; } while (0)

static int dalloc(void *pp, size_t bytes) {
    return ck(hipMalloc((void **)pp, bytes), "hipMalloc");
}

static const gguf_tensor *need(lb_t5 *m, const char *name, int64_t ne0, int64_t ne1,
                               const char **err) {
    const gguf_tensor *t = gguf_find(&m->g, name);
    static char msg[256];
    if (!t || t->type != GGUF_T_BF16 || t->ne[0] != ne0 || (ne1 && t->ne[1] != ne1)) {
        snprintf(msg, sizeof msg, "text encoder: tensor %s missing or not bf16 [%lld][%lld]", name,
                 (long long)ne1, (long long)ne0);
        *err = msg;
        return NULL;
    }
    return t;
}

lb_t5 *lingbot_t5_open(const char *gguf, const char **err) {
    static const char *dummy;
    if (!err) err = &dummy;
    *err = NULL;
    lb_t5 *m = (lb_t5 *)calloc(1, sizeof *m);
    if (!m) return NULL;
    if (gguf_open(&m->g, gguf) != 0) {
        *err = "text encoder: cannot open the GGUF";
        free(m);
        return NULL;
    }
    char nm[96];
    m->emb = need(m, "text.token_embd.weight", D, 0, err);
    m->fnorm = need(m, "text.final_norm.weight", D, 0, err);
    if (!m->emb || !m->fnorm) goto fail;
    for (int l = 0; l < NL; l++) {
        for (int i = 0; BLK[i]; i++) {
            snprintf(nm, sizeof nm, "text.blk.%d.%s.weight", l, BLK[i]);
            int64_t ne0 = D, ne1 = D;
            if (i == 0 || i == 6) ne1 = 0;
            if (i == 5) { ne0 = 64; ne1 = 32; }
            if (i == 7 || i == 8) ne1 = FF;
            if (i == 9) { ne0 = FF; ne1 = D; }
            if (!(m->blk[l][i] = need(m, nm, ne0, ne1, err))) goto fail;
        }
    }
    if (hipStreamCreate(&m->s) != hipSuccess) goto fail;
    if (!dalloc(&m->wq, (size_t)D * D * 2) || !dalloc(&m->wk, (size_t)D * D * 2) ||
        !dalloc(&m->wv, (size_t)D * D * 2) || !dalloc(&m->wo, (size_t)D * D * 2) ||
        !dalloc(&m->wi0, (size_t)D * FF * 2) || !dalloc(&m->wi1, (size_t)D * FF * 2) ||
        !dalloc(&m->wwo, (size_t)D * FF * 2) || !dalloc(&m->n1, D * 2) || !dalloc(&m->n2, D * 2) ||
        !dalloc(&m->rel, 32 * 64 * 2) || !dalloc(&m->fn, D * 2) || !dalloc(&m->zero, FF * 2) ||
        !dalloc(&m->x, (size_t)TMAX * D * 2) || !dalloc(&m->nx, (size_t)TMAX * D * 2) ||
        !dalloc(&m->q, (size_t)TMAX * D * 2) || !dalloc(&m->k, (size_t)TMAX * D * 2) ||
        !dalloc(&m->v, (size_t)TMAX * D * 2) || !dalloc(&m->ao, (size_t)TMAX * D * 2) ||
        !dalloc(&m->fa, (size_t)TMAX * FF * 2) || !dalloc(&m->fb, (size_t)TMAX * FF * 2) ||
        !dalloc(&m->off, (LB_T5_NSEQ + 1) * 4) || !dalloc(&m->seq, TMAX * 4))
        goto fail;
    if (hipMemset(m->zero, 0, FF * 2) != hipSuccess) goto fail;
    m->host_x = (uint16_t *)malloc((size_t)TMAX * D * 2);
    if (!m->host_x) goto fail;
    return m;
fail:
    if (!*err) *err = "text encoder: allocation failed";
    lingbot_t5_close(m);
    return NULL;
}

void lingbot_t5_close(lb_t5 *m) {
    if (!m) return;
    void *bufs[] = {m->wq, m->wk, m->wv, m->wo, m->wi0, m->wi1, m->wwo, m->n1, m->n2, m->rel,
                    m->fn, m->zero, m->x, m->nx, m->q, m->k, m->v, m->ao, m->fa, m->fb, m->off,
                    m->seq};
    for (size_t i = 0; i < sizeof bufs / sizeof *bufs; i++)
        if (bufs[i]) (void)hipFree(bufs[i]);
    if (m->s) (void)hipStreamDestroy(m->s);
    free(m->host_x);
    gguf_close(&m->g);
    free(m);
}

static int up(void *dst, const gguf_tensor *t) {
    return ck(hipMemcpy(dst, t->data, t->nbytes, hipMemcpyHostToDevice), "weight upload");
}

int lingbot_t5_encode(lb_t5 *m, const int32_t *ids, const int *lens, int nseq, uint16_t *out) {
    if (nseq < 1 || nseq > LB_T5_NSEQ) return -1;
    int off[LB_T5_NSEQ + 1] = {0}, T = 0;
    for (int i = 0; i < nseq; i++) {
        if (lens[i] < 1 || lens[i] > LB_T5_LEN) return -1;
        T += lens[i];
        off[i + 1] = T;
    }
    if (T > TMAX) return -1;
    int *seq = (int *)malloc((size_t)T * 4);
    if (!seq) return -1;
    for (int i = 0; i < nseq; i++)
        for (int r = off[i]; r < off[i + 1]; r++) seq[r] = i;
    for (int r = 0; r < T; r++) {
        int64_t id = ids[r];
        if (id < 0 || id >= m->emb->ne[1]) {
            free(seq);
            return -1;
        }
        memcpy(m->host_x + (size_t)r * D, (const uint16_t *)m->emb->data + (size_t)id * D, D * 2);
    }
    hipStream_t s = m->s;
    int rc = 0;
    if (!ck(hipMemcpy(m->x, m->host_x, (size_t)T * D * 2, hipMemcpyHostToDevice), "embed") ||
        !ck(hipMemcpy(m->off, off, (nseq + 1) * 4, hipMemcpyHostToDevice), "off") ||
        !ck(hipMemcpy(m->seq, seq, (size_t)T * 4, hipMemcpyHostToDevice), "seq")) {
        free(seq);
        return -1;
    }
    free(seq);
    for (int l = 0; l < NL && !rc; l++) {
        const gguf_tensor **b = m->blk[l];
        if (!up(m->n1, b[0]) || !up(m->wq, b[1]) || !up(m->wk, b[2]) || !up(m->wv, b[3]) ||
            !up(m->wo, b[4]) || !up(m->rel, b[5]) || !up(m->n2, b[6]) || !up(m->wi0, b[7]) ||
            !up(m->wi1, b[8]) || !up(m->wwo, b[9]))
            return -1;
        wam_t5_norm(m->x, m->nx, m->n1, T, D, EPS, s);
        rc |= wam_gemm(m->wq, m->nx, m->zero, m->q, T, D, D, 0, s);
        rc |= wam_gemm(m->wk, m->nx, m->zero, m->k, T, D, D, 0, s);
        rc |= wam_gemm(m->wv, m->nx, m->zero, m->v, T, D, D, 0, s);
        wam_t5_attn(m->q, m->k, m->v, m->rel, m->ao, m->off, m->seq, T, s);
        rc |= wam_gemm(m->wo, m->ao, m->zero, m->nx, T, D, D, 0, s);
        wam_residual_add(m->x, m->nx, T * D, s);
        wam_t5_norm(m->x, m->nx, m->n2, T, D, EPS, s);
        rc |= wam_gemm(m->wi0, m->nx, m->zero, m->fa, T, D, FF, 0, s);
        rc |= wam_gemm(m->wi1, m->nx, m->zero, m->fb, T, D, FF, 0, s);
        wam_t5_geglu(m->fa, m->fb, m->fa, (size_t)T * FF, s);
        rc |= wam_gemm(m->wwo, m->fa, m->zero, m->nx, T, FF, D, 0, s);
        wam_residual_add(m->x, m->nx, T * D, s);
        CK(hipStreamSynchronize(s));    /* the weights are reused by the next layer's upload */
    }
    if (rc) return -1;
    if (!up(m->fn, m->fnorm)) return -1;
    wam_t5_norm(m->x, m->nx, m->fn, T, D, EPS, s);
    CK(hipStreamSynchronize(s));
    CK(hipMemcpy(m->host_x, m->nx, (size_t)T * D * 2, hipMemcpyDeviceToHost));
    memset(out, 0, (size_t)nseq * LB_T5_LEN * D * 2);
    for (int i = 0; i < nseq; i++)
        memcpy(out + (size_t)i * LB_T5_LEN * D, m->host_x + (size_t)off[i] * D,
               (size_t)(off[i + 1] - off[i]) * D * 2);
    return 0;
}
