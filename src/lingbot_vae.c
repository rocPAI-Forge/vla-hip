/* LingBot-VA video VAE encoder on the GPU: the host side of kernels/wam.hip's VAE kernels.
 *
 * Mirrors diffusers' AutoencoderKLWan.encoder (WanEncoder3d with is_residual, the Wan 2.2
 * 5B layout: base 160, dim_mult 1 2 4 4, temporal downsampling in blocks 1 and 2) run through
 * WanVAEStreamingWrapper.encode_chunk, then quant_conv and VA_Server._encode_obs. The
 * streaming state per causal conv is the last two input frames (zeros before the first
 * call), and per time-downsample the last frame of its input; the first call of a
 * time-downsample passes its frame through, and AvgDown3D pads the time axis at the front by
 * the parity of its input length, as upstream does. Activations are bf16 (the upstream model
 * runs in bf16), convolutions GEMM on WMMA with f32 accumulation.
 */
#include "lingbot_vae.h"

#include "gguf.h"
#include "wam.h"

#include <hip/hip_runtime_api.h>
#include <math.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#define VB    2                 /* cameras (the batch) */
#define VPX   128               /* input pixels per camera */
#define VMAXT 16                /* frames per call (the largest cache update) */
#define VNBUF 10                /* activation buffers */
#define VNST  32                /* streaming states */
#define VXCAP ((size_t)256 << 20)
#define VACT  ((size_t)VB * VMAXT * 64 * 64 * 160)     /* largest activation, elements */
#define VCAT  ((size_t)VB * (VMAXT + 2) * 64 * 64 * 160)
#define VZ    48                /* latent channels */

typedef struct {
    uint16_t *w, *b;            /* [cout][kp] and [cout] bf16 */
    int cin, cout, kt, kh, kw, kp;
    int st;                     /* streaming state index, -1 when stateless */
} lbv_conv;

typedef struct {
    lbv_conv c1, c2, sc;        /* sc: the 1x1x1 conv_shortcut when has_sc */
    uint16_t *g1, *g2;          /* RMSNorm gammas */
    int has_sc, cin, cout;
} lbv_res;

struct lb_vae {
    gguf_file g;
    hipStream_t s;
    int ncalls;
    uint16_t *bufs[VNBUF];
    uint16_t *stage, *cat, *xchunk;
    uint8_t *fr;
    float *lat, *mean, *inv;
    lbv_conv conv_in, down2[3], tconv[3], qkv, proj, conv_out, quant;
    lbv_res res[5][2];          /* blocks 0-3, then the mid block */
    uint16_t *attn_g, *norm_g;
    uint16_t *st[VNST];
    size_t st_bytes[VNST];
    int nst;
};

/* ---- host helpers ---- */
static uint16_t f2bf(float f) {
    uint32_t u;
    memcpy(&u, &f, 4);
    if ((u & 0x7fffffffu) > 0x7f800000u) return (uint16_t)((u >> 16) | 0x40u);
    u += 0x7fffu + ((u >> 16) & 1u);
    return (uint16_t)(u >> 16);
}

static int ck_hip(hipError_t e, const char *what) {
    if (e == hipSuccess) return 1;
    fprintf(stderr, "lingbot_vae: %s: %s\n", what, hipGetErrorString(e));
    return 0;
}

#define CK(x) do { if (!ck_hip((x), #x)) return -1; } while (0)

static int dalloc(void *pp, size_t bytes) {
    void **p = (void **)pp;
    if (hipMalloc(p, bytes) != hipSuccess) {
        fprintf(stderr, "lingbot_vae: hipMalloc of %zu bytes failed\n", bytes);
        *p = NULL;
        return 0;
    }
    return 1;
}

static int up_bf16(uint16_t **dst, const uint16_t *host, size_t n) {
    if (!dalloc(dst, n * 2)) return 0;
    return ck_hip(hipMemcpy(*dst, host, n * 2, hipMemcpyHostToDevice), "upload");
}

static float *read_f32(lb_vae *v, const char *name, size_t n) {
    const gguf_tensor *t = gguf_find(&v->g, name);
    if (!t || (size_t)gguf_nelem(t) != n) {
        fprintf(stderr, "lingbot_vae: %s missing or not %zu elements\n", name, n);
        return NULL;
    }
    float *f = malloc(n * sizeof(float));
    if (!f) return NULL;
    if (gguf_read_f32(t, f) != 0) {
        free(f);
        return NULL;
    }
    return f;
}

/* A bf16 vector from f32 tensor name. */
static int load_vec(lb_vae *v, const char *name, size_t n, uint16_t **dst) {
    float *f = read_f32(v, name, n);
    if (!f) return 0;
    uint16_t *h = malloc(n * 2);
    for (size_t i = 0; i < n; ++i) h[i] = f2bf(f[i]);
    int ok = up_bf16(dst, h, n);
    free(h);
    free(f);
    return ok;
}

/* A convolution <pre>.weight [cout][cin * kt * kh * kw] and <pre>.bias, the K columns padded
 * with zeros to kp (torch's weight order: channel, then kt, kh, kw). */
static int load_conv(lb_vae *v, lbv_conv *c, const char *pre, int cin, int cout, int kt, int kh,
                     int kw, int kp, int st) {
    char nm[256];
    const int K = cin * kt * kh * kw;
    snprintf(nm, sizeof nm, "%s.weight", pre);
    float *wf = read_f32(v, nm, (size_t)cout * K);
    snprintf(nm, sizeof nm, "%s.bias", pre);
    float *bf = read_f32(v, nm, (size_t)cout);
    if (!wf || !bf) {
        free(wf);
        free(bf);
        return 0;
    }
    uint16_t *wh = calloc((size_t)cout * kp, 2), *bh = malloc((size_t)cout * 2);
    for (int n = 0; n < cout; ++n) {
        for (int k = 0; k < K; ++k) wh[(size_t)n * kp + k] = f2bf(wf[(size_t)n * K + k]);
        bh[n] = f2bf(bf[n]);
    }
    int ok = up_bf16(&c->w, wh, (size_t)cout * kp) && up_bf16(&c->b, bh, cout);
    free(wh);
    free(bh);
    free(wf);
    free(bf);
    c->cin = cin;
    c->cout = cout;
    c->kt = kt;
    c->kh = kh;
    c->kw = kw;
    c->kp = kp;
    c->st = st;
    return ok;
}

static int new_state(lb_vae *v, int frames, int H, int W, int C) {
    if (v->nst >= VNST) return -1;
    const size_t bytes = (size_t)VB * frames * H * W * C * 2;
    const int i = v->nst;
    if (!dalloc(&v->st[i], bytes)) return -1;
    v->st_bytes[i] = bytes;
    if (hipMemset(v->st[i], 0, bytes) != hipSuccess) return -1;
    v->nst++;
    return i;
}

/* ---- streaming convolutions (channel-last) ---- */

/* out[V][cout] = conv over src [VB][Tb][H][W][cin] for To output frames, Ho x Wo, taps at
 * (to * st_t + kt, ho * st_h + kh - ph, wo * st_w + kw - pw). Rows go in chunks through
 * the im2col scratch. */
static int im2col_gemm(lb_vae *v, const uint16_t *src, int Tb, int H, int W, int To, int Ho,
                       int Wo, int st_t, int st_h, int st_w, int ph, int pw, const lbv_conv *c,
                       uint16_t *out) {
    const int C = c->cin, N = c->cout, Kp = c->kp;
    const int V = VB * To * Ho * Wo;
    size_t chunk = VXCAP / ((size_t)2 * Kp);
    if (chunk > (size_t)V) chunk = (size_t)V;
    if (chunk < 1) return -1;
    for (int r0 = 0; r0 < V; r0 += (int)chunk) {
        const int rows = V - r0 < (int)chunk ? V - r0 : (int)chunk;
        CK(hipMemsetAsync(v->xchunk, 0, (size_t)rows * Kp * 2, v->s));
        wam_vae_im2col(src, v->xchunk, r0, rows, Tb, H, W, C, To, Ho, Wo, c->kt, c->kh, c->kw,
                       st_t, st_h, st_w, ph, pw, Kp, v->s);
        if (wam_gemm_ld(c->w, Kp, v->xchunk, Kp, c->b, out + (size_t)r0 * N, N, rows, Kp, N, 0,
                        v->s) != 0)
            return -1;
    }
    return 0;
}

/* A 1x1x1 (or pointwise) conv: the rows are the channel vectors themselves. */
static int pointwise(lb_vae *v, const uint16_t *in, uint16_t *out, const lbv_conv *c, int V) {
    return wam_gemm_ld(c->w, c->kp, in, c->cin, c->b, out, c->cout, V, c->kp, c->cout, 0, v->s);
}

/* WanCausalConv3d with its feature cache: the left context is the stream's last two frames
 * (zeros before the first call), cached again afterwards. */
static int causal(lb_vae *v, const uint16_t *in, uint16_t *out, const lbv_conv *c, int T, int H,
                  int W) {
    const size_t F = (size_t)H * W * c->cin;
    uint16_t *st = v->st[c->st];
    for (int b = 0; b < VB; ++b) {
        CK(hipMemcpyAsync(v->cat + (size_t)b * (T + 2) * F, st + (size_t)b * 2 * F, 2 * F * 2,
                          hipMemcpyDeviceToDevice, v->s));
        CK(hipMemcpyAsync(v->cat + ((size_t)b * (T + 2) + 2) * F, in + (size_t)b * T * F, T * F * 2,
                          hipMemcpyDeviceToDevice, v->s));
    }
    if (im2col_gemm(v, v->cat, T + 2, H, W, T, H, W, 1, 1, 1, 1, 1, c, out) != 0) return -1;
    for (int b = 0; b < VB; ++b)
        CK(hipMemcpyAsync(st + (size_t)b * 2 * F, v->cat + ((size_t)b * (T + 2) + T) * F, 2 * F * 2,
                          hipMemcpyDeviceToDevice, v->s));
    return 0;
}

/* WanResample's downsample3d time half: the first call passes its input through; later calls
 * convolve the previous last frame with the new frames (kernel 3, stride 2). */
static int time_down(lb_vae *v, const uint16_t *s_in, uint16_t *out, const lbv_conv *c, int T,
                     int H, int W, int first) {
    const size_t F = (size_t)H * W * c->cin;
    uint16_t *st = v->st[c->st];
    if (first) {
        CK(hipMemcpyAsync(out, s_in, (size_t)VB * T * F * 2, hipMemcpyDeviceToDevice, v->s));
    } else {
        if (T < 2) return -1;
        for (int b = 0; b < VB; ++b) {
            CK(hipMemcpyAsync(v->cat + (size_t)b * (T + 1) * F, st + (size_t)b * F, F * 2,
                              hipMemcpyDeviceToDevice, v->s));
            CK(hipMemcpyAsync(v->cat + ((size_t)b * (T + 1) + 1) * F, s_in + (size_t)b * T * F,
                              T * F * 2, hipMemcpyDeviceToDevice, v->s));
        }
        const int To = (T + 1 - 3) / 2 + 1;
        if (im2col_gemm(v, v->cat, T + 1, H, W, To, H, W, 2, 1, 1, 0, 0, c, out) != 0) return -1;
    }
    for (int b = 0; b < VB; ++b)
        CK(hipMemcpyAsync(st + (size_t)b * F, s_in + ((size_t)b * T + T - 1) * F, F * 2,
                          hipMemcpyDeviceToDevice, v->s));
    return 0;
}

/* WanRMS_norm over the channels of V rows. */
static void rmsn(lb_vae *v, const uint16_t *x, uint16_t *o, const uint16_t *g, int V, int C) {
    wam_vae_rmsnorm(x, o, g, V, C, v->s);
}

/* WanResidualBlock: in and out are not scratch; uses bufs 6, 7 and 8. */
static int res_fwd(lb_vae *v, const lbv_res *r, const uint16_t *in, uint16_t *out, int T, int H,
                   int W) {
    const int V = VB * T * H * W;
    uint16_t *S0 = v->bufs[6], *S1 = v->bufs[7], *S3 = v->bufs[8];
    const uint16_t *h = in;
    if (r->has_sc) {
        if (pointwise(v, in, S3, &r->sc, V) != 0) return -1;
        h = S3;
    }
    rmsn(v, in, S0, r->g1, V, r->cin);
    wam_silu(S0, S0, V * r->cin, v->s);
    if (causal(v, S0, S1, &r->c1, T, H, W) != 0) return -1;
    rmsn(v, S1, S0, r->g2, V, r->cout);
    wam_silu(S0, S0, V * r->cout, v->s);
    if (causal(v, S0, out, &r->c2, T, H, W) != 0) return -1;
    wam_residual_add(out, h, V * r->cout, v->s);
    return 0;
}

/* WanAttentionBlock (one head over the H * W positions of each frame). */
static int attn_fwd(lb_vae *v, const uint16_t *in, uint16_t *out, int T, int H, int W) {
    const int HW = H * W, V = VB * T * HW, C = 640;
    uint16_t *n = v->bufs[6], *qkv = v->bufs[7], *a = v->bufs[8], *y = v->bufs[9];
    wam_vae_rmsnorm(in, n, v->attn_g, V, C, v->s);
    if (pointwise(v, n, qkv, &v->qkv, V) != 0) return -1;
    wam_vae_attn(qkv, a, V, HW, C, v->s);
    if (pointwise(v, a, y, &v->proj, V) != 0) return -1;
    CK(hipMemcpyAsync(out, in, (size_t)V * C * 2, hipMemcpyDeviceToDevice, v->s));
    wam_residual_add(out, y, V * C, v->s);
    return 0;
}

/* ---- open / close ---- */
static const int kBlockIn[4] = {160, 160, 320, 640};
static const int kBlockOut[4] = {160, 320, 640, 640};
static const int kBlockH[5] = {64, 32, 16, 8, 8};

static const float *kv_f32(lb_vae *v, const char *key, uint64_t n) {
    const gguf_kv *kv = gguf_find_kv(&v->g, key);
    if (!kv || kv->arr_type != 6 || kv->arr_n != n || !kv->arr) {
        fprintf(stderr, "lingbot_vae: %s missing from the GGUF\n", key);
        return NULL;
    }
    return (const float *)kv->arr;
}

static void lb_vae_free(lb_vae *v) {
    if (v->s) hipStreamSynchronize(v->s);
    for (int i = 0; i < VNBUF; ++i) if (v->bufs[i]) hipFree(v->bufs[i]);
    for (int i = 0; i < v->nst; ++i) if (v->st[i]) hipFree(v->st[i]);
    if (v->stage) hipFree(v->stage);
    if (v->cat) hipFree(v->cat);
    if (v->xchunk) hipFree(v->xchunk);
    if (v->fr) hipFree(v->fr);
    if (v->lat) hipFree(v->lat);
    if (v->mean) hipFree(v->mean);
    if (v->inv) hipFree(v->inv);
    gguf_close(&v->g);
    if (v->s) hipStreamDestroy(v->s);
    free(v);
}

lb_vae *lingbot_vae_open(const char *path, const char **err) {
    lb_vae *v = calloc(1, sizeof *v);
    if (!v) {
        if (err) *err = "out of memory";
        return NULL;
    }
    static char lbv_err[320];
    const char *why = NULL;
    if (gguf_open(&v->g, path) != 0) {
        if (err) *err = "cannot open the VAE GGUF";
        free(v);
        return NULL;
    }
    if (hipStreamCreate(&v->s) != hipSuccess) { why = "hipStreamCreate"; goto fail; }
    for (int i = 0; i < VNBUF; ++i)
        if (!dalloc(&v->bufs[i], VACT * 2)) { why = "activation buffers"; goto fail; }
    if (!dalloc(&v->stage, (size_t)VB * VMAXT * 64 * 64 * 12 * 2) ||
        !dalloc(&v->cat, VCAT * 2) || !dalloc(&v->xchunk, VXCAP) ||
        !dalloc(&v->fr, (size_t)VB * VMAXT * VPX * VPX * 3) ||
        !dalloc(&v->lat, (size_t)VZ * VMAXT * 8 * 16 * 4) || !dalloc(&v->mean, VZ * 4) ||
        !dalloc(&v->inv, VZ * 4)) {
        why = "scratch buffers";
        goto fail;
    }
    {
        const float *mean = kv_f32(v, "lingbot_va.vae.latents_mean", VZ);
        const float *std = kv_f32(v, "lingbot_va.vae.latents_std", VZ);
        if (!mean || !std) { why = "latent statistics"; goto fail; }
        float inv[VZ];
        for (int c = 0; c < VZ; ++c) inv[c] = 1.0f / std[c];
        if (hipMemcpy(v->mean, mean, VZ * 4, hipMemcpyHostToDevice) != hipSuccess ||
            hipMemcpy(v->inv, inv, VZ * 4, hipMemcpyHostToDevice) != hipSuccess) {
            why = "latent statistics upload";
            goto fail;
        }
    }

    /* conv_in: 12 patch channels -> 160, K 324 padded to 352 */
    if (!load_conv(v, &v->conv_in, "vae.encoder.conv_in", 12, 160, 3, 3, 3, 352,
                   new_state(v, 2, 64, 64, 12))) { why = "conv_in"; goto fail; }

    for (int i = 0; i < 4; ++i) {
        const int H = kBlockH[i];
        for (int r = 0; r < 2; ++r) {
            lbv_res *R = &v->res[i][r];
            char pre[160];
            snprintf(pre, sizeof pre, "vae.encoder.down_blocks.%d.resnets.%d", i, r);
            R->cin = r == 0 ? kBlockIn[i] : kBlockOut[i];
            R->cout = kBlockOut[i];
            R->has_sc = R->cin != R->cout;
            char nm[256];
            snprintf(nm, sizeof nm, "%s.conv1", pre);
            if (!load_conv(v, &R->c1, nm, R->cin, R->cout, 3, 3, 3, R->cin * 27,
                           new_state(v, 2, H, H, R->cin))) { snprintf(lbv_err, sizeof lbv_err, "%s", nm), why = lbv_err; goto fail; }
            snprintf(nm, sizeof nm, "%s.conv2", pre);
            if (!load_conv(v, &R->c2, nm, R->cout, R->cout, 3, 3, 3, R->cout * 27,
                           new_state(v, 2, H, H, R->cout))) { snprintf(lbv_err, sizeof lbv_err, "%s", nm), why = lbv_err; goto fail; }
            if (R->has_sc) {
                snprintf(nm, sizeof nm, "%s.conv_shortcut", pre);
                if (!load_conv(v, &R->sc, nm, R->cin, R->cout, 1, 1, 1, R->cin, -1)) { snprintf(lbv_err, sizeof lbv_err, "%s", nm), why = lbv_err; goto fail; }
            }
            snprintf(nm, sizeof nm, "%s.norm1.gamma", pre);
            if (!load_vec(v, nm, R->cin, &R->g1)) { snprintf(lbv_err, sizeof lbv_err, "%s", nm), why = lbv_err; goto fail; }
            snprintf(nm, sizeof nm, "%s.norm2.gamma", pre);
            if (!load_vec(v, nm, R->cout, &R->g2)) { snprintf(lbv_err, sizeof lbv_err, "%s", nm), why = lbv_err; goto fail; }
        }
        if (i < 3) {
            const int C = kBlockOut[i];
            char pre[160], nm[256];
            snprintf(pre, sizeof pre, "vae.encoder.down_blocks.%d.downsampler", i);
            snprintf(nm, sizeof nm, "%s.resample.1", pre);
            if (!load_conv(v, &v->down2[i], nm, C, C, 1, 3, 3, C * 9, -1)) { snprintf(lbv_err, sizeof lbv_err, "%s", nm), why = lbv_err; goto fail; }
            if (i > 0) {
                snprintf(nm, sizeof nm, "%s.time_conv", pre);
                const int Hn = kBlockH[i + 1];
                if (!load_conv(v, &v->tconv[i], nm, C, C, 3, 1, 1, C * 3,
                               new_state(v, 1, Hn, Hn, C))) { snprintf(lbv_err, sizeof lbv_err, "%s", nm), why = lbv_err; goto fail; }
            }
        }
    }
    for (int r = 0; r < 2; ++r) {
        lbv_res *R = &v->res[4][r];
        char pre[160], nm[256];
        snprintf(pre, sizeof pre, "vae.encoder.mid_block.resnets.%d", r);
        R->cin = R->cout = 640;
        R->has_sc = 0;
        snprintf(nm, sizeof nm, "%s.conv1", pre);
        if (!load_conv(v, &R->c1, nm, 640, 640, 3, 3, 3, 640 * 27, new_state(v, 2, 8, 8, 640))) { snprintf(lbv_err, sizeof lbv_err, "%s", nm), why = lbv_err; goto fail; }
        snprintf(nm, sizeof nm, "%s.conv2", pre);
        if (!load_conv(v, &R->c2, nm, 640, 640, 3, 3, 3, 640 * 27, new_state(v, 2, 8, 8, 640))) { snprintf(lbv_err, sizeof lbv_err, "%s", nm), why = lbv_err; goto fail; }
        snprintf(nm, sizeof nm, "%s.norm1.gamma", pre);
        if (!load_vec(v, nm, 640, &R->g1)) { snprintf(lbv_err, sizeof lbv_err, "%s", nm), why = lbv_err; goto fail; }
        snprintf(nm, sizeof nm, "%s.norm2.gamma", pre);
        if (!load_vec(v, nm, 640, &R->g2)) { snprintf(lbv_err, sizeof lbv_err, "%s", nm), why = lbv_err; goto fail; }
    }
    if (!load_vec(v, "vae.encoder.mid_block.attentions.0.norm.gamma", 640, &v->attn_g) ||
        !load_conv(v, &v->qkv, "vae.encoder.mid_block.attentions.0.to_qkv", 640, 1920, 1, 1, 1, 640, -1) ||
        !load_conv(v, &v->proj, "vae.encoder.mid_block.attentions.0.proj", 640, 640, 1, 1, 1, 640, -1) ||
        !load_vec(v, "vae.encoder.norm_out.gamma", 640, &v->norm_g) ||
        !load_conv(v, &v->conv_out, "vae.encoder.conv_out", 640, 96, 3, 3, 3, 640 * 27,
                   new_state(v, 2, 8, 8, 640)) ||
        !load_conv(v, &v->quant, "vae.quant_conv", 96, 96, 1, 1, 1, 96, -1)) {
        why = "mid block, head or quant_conv";
        goto fail;
    }
    if (hipDeviceSynchronize() != hipSuccess) { why = "device sync"; goto fail; }
    return v;

fail:
    if (err) *err = why;
    fprintf(stderr, "lingbot_vae_open: failed at %s\n", why ? why : "?");
    lb_vae_free(v);
    return NULL;
}

void lingbot_vae_close(lb_vae *v) {
    if (v) lb_vae_free(v);
}

void lingbot_vae_reset(lb_vae *v) {
    if (!v) return;
    for (int i = 0; i < v->nst; ++i) hipMemsetAsync(v->st[i], 0, v->st_bytes[i], v->s);
    v->ncalls = 0;
    hipStreamSynchronize(v->s);
}

/* ---- encode ---- */
int lingbot_vae_encode(lb_vae *v, const uint8_t *frames, int F, float *latent, int *out_frames) {
    if (!v || !frames || !latent || !out_frames || F < 1 || F > VMAXT) return -1;
    const int first = v->ncalls == 0;
    hipStream_t s = v->s;
    int T = F, H = 64, W = 64;
    CK(hipMemcpy(v->fr, frames, (size_t)VB * T * VPX * VPX * 3, hipMemcpyHostToDevice));
    wam_vae_stage(v->fr, v->stage, VB, T, s);
    if (causal(v, v->stage, v->bufs[0], &v->conv_in, T, H, W) != 0) return -1;

    for (int i = 0; i < 4; ++i) {
        const lbv_res *r0 = &v->res[i][0], *r1 = &v->res[i][1];
        if (res_fwd(v, r0, v->bufs[0], v->bufs[4], T, H, W) != 0) return -1;
        if (res_fwd(v, r1, v->bufs[4], v->bufs[5], T, H, W) != 0) return -1;
        int cur = 5, ft = 1, fs = 1, Ho = H, Wo = W;
        if (i < 3) {
            /* resample.1: per-frame 3x3 stride 2 with zero padding right and below */
            if (im2col_gemm(v, v->bufs[5], T, H, W, T, H / 2, W / 2, 1, 2, 2, 0, 0, &v->down2[i],
                            v->bufs[4]) != 0)
                return -1;
            Ho = H / 2;
            Wo = W / 2;
            fs = 2;
            cur = 4;
            if (i > 0) {
                ft = 2;
                if (time_down(v, v->bufs[4], v->bufs[5], &v->tconv[i], T, Ho, Wo, first) != 0)
                    return -1;
                cur = 5;
            }
        }
        const int cin = r0->cin, cout = r1->cout;
        const int padT = (ft - T % ft) % ft, To = (T + padT) / ft;
        const size_t n = (size_t)VB * To * Ho * Wo * cout;
        wam_vae_avgdown(v->bufs[0], v->bufs[6], VB, T, H, W, cin, cout, ft, fs, padT, To, Ho, Wo, s);
        wam_residual_add(v->bufs[cur], v->bufs[6], (int)n, s);
        CK(hipMemcpyAsync(v->bufs[0], v->bufs[cur], n * 2, hipMemcpyDeviceToDevice, s));
        T = To;
        H = Ho;
        W = Wo;
    }

    /* mid block (8 x 8), head, quant_conv */
    if (res_fwd(v, &v->res[4][0], v->bufs[0], v->bufs[4], T, H, W) != 0) return -1;
    if (attn_fwd(v, v->bufs[4], v->bufs[5], T, H, W) != 0) return -1;
    if (res_fwd(v, &v->res[4][1], v->bufs[5], v->bufs[4], T, H, W) != 0) return -1;
    const int V = VB * T * H * W;
    rmsn(v, v->bufs[4], v->bufs[5], v->norm_g, V, 640);
    wam_silu(v->bufs[5], v->bufs[5], V * 640, s);
    if (causal(v, v->bufs[5], v->bufs[6], &v->conv_out, T, H, W) != 0) return -1;
    if (pointwise(v, v->bufs[6], v->bufs[7], &v->quant, V) != 0) return -1;
    wam_vae_latent(v->bufs[7], v->lat, v->mean, v->inv, T, s);
    CK(hipMemcpyAsync(latent, v->lat, (size_t)VZ * T * 8 * 16 * 4, hipMemcpyDeviceToHost, s));
    CK(hipStreamSynchronize(s));
    *out_frames = T;
    v->ncalls++;
    return 0;
}
