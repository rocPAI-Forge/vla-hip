/*
 * Kernel unit checks against a double-precision host reference:
 * vk_gemm_bf16 / vk_gemm_f32 over the shapes SmolVLA uses, and the two WMMA
 * attention kernels against exact softmax attention on the same fp16 inputs.
 */
#include "vla_kernels.h"

#include <hip/hip_fp16.h>
#include <hip/hip_runtime.h>
#include <math.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <vector>

#define CK(x)                                                                          \
    do {                                                                               \
        hipError_t e_ = (x);                                                           \
        if (e_ != hipSuccess) {                                                        \
            fprintf(stderr, "%s:%d %s\n", __FILE__, __LINE__, hipGetErrorString(e_)); \
            exit(1);                                                                   \
        }                                                                              \
    } while (0)

static uint32_t rng = 12345u;
static float frand() {
    rng = rng * 1664525u + 1013904223u;
    return ((rng >> 8) * (1.0f / 16777216.0f)) * 2.f - 1.f;
}
static uint16_t to_bf16(float f) {
    uint32_t u;
    memcpy(&u, &f, 4);
    return (uint16_t)((u + (0x7fffu + ((u >> 16) & 1u))) >> 16);
}
static float from_bf16(uint16_t b) {
    uint32_t u = (uint32_t)b << 16;
    float f;
    memcpy(&f, &u, 4);
    return f;
}
static float from_half(float f) { return __half2float(__float2half_rn(f)); }

template <class T> static T *dev(const std::vector<T> &h, size_t slack = 1 << 20) {
    T *d;
    CK(hipMalloc(&d, h.size() * sizeof(T) + slack));
    CK(hipMemset(d, 0, h.size() * sizeof(T) + slack));
    CK(hipMemcpy(d, h.data(), h.size() * sizeof(T), hipMemcpyHostToDevice));
    return d;
}

static int fails = 0;

static void report(const char *what, double max_rel, double tol) {
    const int ok = max_rel <= tol;
    fails += !ok;
    printf("%-44s max_rel=%.2e (tol %.0e) %s\n", what, max_rel, tol, ok ? "ok" : "FAIL");
}

/* f32 = 2 selects the packed-weight bf16 path, 3 its mid-T kernel, 4 the wide one. */
static void test_gemm(int T, int N, int K, int ldx, float beta, int f32) {
    std::vector<float> w((size_t)N * K), x((size_t)T * ldx), y0((size_t)T * N);
    for (auto &v : w) v = frand() * 0.05f;
    for (auto &v : x) v = frand();
    for (auto &v : y0) v = frand();
    std::vector<uint16_t> wb(w.size()), xb(x.size());
    for (size_t i = 0; i < w.size(); ++i) { wb[i] = to_bf16(w[i]); if (f32 != 1) w[i] = from_bf16(wb[i]); }
    for (size_t i = 0; i < x.size(); ++i) { xb[i] = to_bf16(x[i]); if (f32 != 1) x[i] = from_bf16(xb[i]); }

    float *dy = dev(y0);
    int rc;
    if (f32 >= 2) {
        uint16_t *dw = dev(wb), *dp = dev(wb), *dx = dev(xb);
        rc = vk_pack_bf16(dw, dp, N, K, 0);
        if (!rc)
            rc = f32 == 4   ? vk_gemm_packed_wide(dp, dx, ldx, dy, N, N, K, T, beta, NULL,
                                                  VK_EPI_F32, 0, 0)
                 : f32 == 3 ? vk_gemm_packed_mid(dp, dx, ldx, dy, N, N, K, T, beta, NULL,
                                                 VK_EPI_F32, 0)
                            : vk_gemm_bf16_packed(dp, dx, ldx, dy, N, N, K, T, beta, 0);
        CK(hipDeviceSynchronize());
        CK(hipFree(dw)); CK(hipFree(dp)); CK(hipFree(dx));
    } else if (f32) {
        float *dw = dev(w), *dx = dev(x);
        rc = vk_gemm_f32(dw, dx, ldx, dy, N, N, K, T, beta, 0);
        CK(hipDeviceSynchronize());
        CK(hipFree(dw)); CK(hipFree(dx));
    } else {
        uint16_t *dw = dev(wb), *dx = dev(xb);
        rc = vk_gemm_bf16(dw, dx, ldx, dy, N, N, K, T, beta, 0);
        CK(hipDeviceSynchronize());
        CK(hipFree(dw)); CK(hipFree(dx));
    }
    std::vector<float> y(y0.size());
    CK(hipMemcpy(y.data(), dy, y.size() * 4, hipMemcpyDeviceToHost));
    CK(hipFree(dy));
    double mr = 0, scale = 0;
    std::vector<double> ref(y.size());
    for (int t = 0; t < T; ++t)
        for (int n = 0; n < N; ++n) {
            double s = 0;
            for (int k = 0; k < K; ++k) s += (double)x[(size_t)t * ldx + k] * w[(size_t)n * K + k];
            ref[(size_t)t * N + n] = s + (beta != 0.f ? y0[(size_t)t * N + n] : 0.0);
            scale = fmax(scale, fabs(ref[(size_t)t * N + n]));
        }
    for (size_t i = 0; i < y.size(); ++i) mr = fmax(mr, fabs(y[i] - ref[i]) / scale);
    char what[96];
    snprintf(what, sizeof what, "gemm_%s T=%d N=%d K=%d ldx=%d beta=%g%s",
             f32 == 4 ? "wide" : f32 == 3 ? "mid" : f32 == 2 ? "packed" : f32 ? "f32" : "bf16",
             T, N, K, ldx, beta, rc ? " (unsupported)" : "");
    /* f32 accumulation error grows like sqrt(K) */
    report(what, rc ? 1.0 : mr, 5e-7 * sqrt((double)K));
}

/* vk_gemm_bf16_ex epilogues: a = X.W^T + bias, then residual / GELU / fp16 out. */
static void test_gemm_epi(int T, int N, int K, int epi, float beta) {
    std::vector<float> w((size_t)N * K), x((size_t)T * K), y0((size_t)T * N), bias(N);
    for (auto &v : w) v = frand() * 0.05f;
    for (auto &v : x) v = frand();
    for (auto &v : y0) v = frand();
    for (auto &v : bias) v = frand();
    std::vector<uint16_t> wb(w.size()), xb(x.size());
    for (size_t i = 0; i < w.size(); ++i) { wb[i] = to_bf16(w[i]); w[i] = from_bf16(wb[i]); }
    for (size_t i = 0; i < x.size(); ++i) { xb[i] = to_bf16(x[i]); x[i] = from_bf16(xb[i]); }
    uint16_t *dw = dev(wb), *dx = dev(xb);
    float *dy = dev(y0), *db = dev(bias);
    const int rc = vk_gemm_bf16_ex(dw, dx, K, dy, N, N, K, T, beta, db, epi, 0);
    CK(hipDeviceSynchronize());
    std::vector<float> y(y0.size());
    std::vector<uint16_t> yh(y0.size());
    if (epi == VK_EPI_F32)
        CK(hipMemcpy(y.data(), dy, y.size() * 4, hipMemcpyDeviceToHost));
    else
        CK(hipMemcpy(yh.data(), dy, yh.size() * 2, hipMemcpyDeviceToHost));
    for (size_t i = 0; i < y.size() && epi != VK_EPI_F32; ++i) {
        if (epi == VK_EPI_F16) {
            __half_raw r;
            r.x = yh[i];
            y[i] = __half2float(__half(r));
        } else {
            y[i] = from_bf16(yh[i]);
        }
    }
    CK(hipFree(dw)); CK(hipFree(dx)); CK(hipFree(dy)); CK(hipFree(db));
    double mr = 0, scale = 0;
    std::vector<double> ref(y.size());
    for (int t = 0; t < T; ++t)
        for (int n = 0; n < N; ++n) {
            double a = bias[n];
            for (int k = 0; k < K; ++k) a += (double)x[(size_t)t * K + k] * w[(size_t)n * K + k];
            if (epi == VK_EPI_F32 && beta != 0.f)
                a += y0[(size_t)t * N + n];
            else if (epi == VK_EPI_GELU_BF16)
                a = 0.5 * a * (1.0 + tanh(0.7978845608028654 * a * (1.0 + 0.044715 * a * a)));
            ref[(size_t)t * N + n] = a;
            scale = fmax(scale, fabs(a));
        }
    for (size_t i = 0; i < y.size(); ++i) mr = fmax(mr, fabs(y[i] - ref[i]) / scale);
    static const char *names[] = { "f32", "gelu_bf16", "gelu_lut", "f16" };
    char what[96];
    snprintf(what, sizeof what, "gemm_ex_%s T=%d N=%d K=%d beta=%g%s", names[epi], T, N, K, beta,
             rc ? " (unsupported)" : "");
    /* output rounding: bf16 2^-9, fp16 2^-11 */
    const double tol = epi == VK_EPI_F32 ? 5e-7 * sqrt((double)K)
                       : epi == VK_EPI_F16 ? 1e-3 : 5e-3;
    report(what, rc ? 1.0 : mr, tol);
}

/* Exact attention on the fp16-rounded q/k/v the kernels see. */
static void test_attn(int T, int S, int Hq, int Hkv, int masked, int kv16) {
    const int D = 64, qld = Hq * D, kld = Hkv * D;
    std::vector<float> q((size_t)T * qld), k((size_t)S * kld), v((size_t)S * kld), mask;
    for (auto &a : q) a = from_half(frand() * 2.f);
    for (auto &a : k) a = from_half(frand() * 2.f);
    for (auto &a : v) a = from_half(frand());
    if (masked) {
        mask.resize((size_t)T * S);
        for (int i = 0; i < T; ++i)
            for (int j = 0; j < S; ++j)
                mask[(size_t)i * S + j] = (j > S - T + i || (j % 7 == 3 && i != j)) ? -INFINITY : 0.f;
    }
    const float scale = 0.125f;
    std::vector<uint16_t> out((size_t)T * qld);
    float *dq = dev(q), *dk = dev(k), *dv = dev(v), *dm = masked ? dev(mask) : nullptr;
    uint16_t *dout = dev(out);
    int rc;
    if (kv16 == 2) {
        std::vector<uint16_t> qh(q.size()), kh(k.size()), vh(v.size());
        uint16_t *dq16 = dev(qh), *dk16 = dev(kh), *dv16 = dev(vh);
        vk_f32_to_f16_2d(dq, qld, dq16, qld, T, qld, 0);
        vk_f32_to_f16_2d(dk, kld, dk16, kld, S, kld, 0);
        vk_f32_to_f16_2d(dv, kld, dv16, kld, S, kld, 0);
        rc = Hq != Hkv || masked ? -1
                                 : vk_flash_attn16(dq16, qld, dk16, kld, dv16, kld, dout, qld, T, S,
                                                   Hq, scale, 1, 0, 0, 0, 0);
        CK(hipDeviceSynchronize());
        CK(hipFree(dq16)); CK(hipFree(dk16)); CK(hipFree(dv16));
    } else if (kv16) {
        std::vector<uint16_t> kh(k.size()), vh(v.size());
        uint16_t *dk16 = dev(kh), *dv16 = dev(vh);
        vk_f32_to_f16_2d(dk, kld, dk16, kld, S, kld, 0);
        vk_f32_to_f16_2d(dv, kld, dv16, kld, S, kld, 0);
        rc = vk_attn_kv16(dq, qld, dk16, dv16, kld, dm, dout, qld, T, S, Hq, Hkv, scale, 0);
        CK(hipDeviceSynchronize());
        CK(hipFree(dk16)); CK(hipFree(dv16));
    } else {
        rc = vk_flash_attn(dq, qld, dk, kld, dv, kld, dm, dout, qld, T, S, Hq, Hkv, scale, 1, 0,
                           0, 0, 0);
        CK(hipDeviceSynchronize());
    }
    CK(hipMemcpy(out.data(), dout, out.size() * 2, hipMemcpyDeviceToHost));
    double mr = 0;
    std::vector<double> sc(S);
    for (int h = 0; h < Hq; ++h) {
        const int hk = h / (Hq / Hkv);
        for (int i = 0; i < T; ++i) {
            double mx = -INFINITY;
            for (int j = 0; j < S; ++j) {
                double s = 0;
                for (int d = 0; d < D; ++d)
                    s += (double)q[(size_t)i * qld + h * D + d] * k[(size_t)j * kld + hk * D + d];
                s = s * scale + (masked ? mask[(size_t)i * S + j] : 0.f);
                sc[j] = s;
                mx = fmax(mx, s);
            }
            double den = 0;
            for (int j = 0; j < S; ++j) { sc[j] = exp(sc[j] - mx); den += sc[j]; }
            for (int d = 0; d < D; ++d) {
                double o = 0;
                for (int j = 0; j < S; ++j) o += sc[j] * v[(size_t)j * kld + hk * D + d];
                o /= den;
                const double got = from_bf16(out[(size_t)i * qld + h * D + d]);
                mr = fmax(mr, fabs(got - o));
            }
        }
    }
    CK(hipFree(dq)); CK(hipFree(dk)); CK(hipFree(dv)); CK(hipFree(dout));
    if (dm) CK(hipFree(dm));
    char what[96];
    snprintf(what, sizeof what, "%s T=%d S=%d Hq=%d Hkv=%d mask=%d%s",
             kv16 == 2 ? "flash_attn16" : kv16 ? "attn_kv16" : "flash_attn", T, S, Hq, Hkv, masked,
             rc ? " (unsupported)" : "");
    /* |v| <= 1; bf16 output rounding is 2^-9 and P is fp16 */
    report(what, rc ? 1.0 : mr, 6e-3);
}

/* Int8 packed GEMM (wide: vk_gemm_i8_wide) against a double reference on the dequantized weights. */
static void test_gemm_i8(int T, int N, int K, float beta, int wide = 0) {
    std::vector<float> w((size_t)N * K), x((size_t)T * K), y0((size_t)T * N);
    for (auto &v : w) v = frand() * 0.05f;
    for (auto &v : x) v = frand();
    for (auto &v : y0) v = frand();
    std::vector<uint16_t> wb(w.size()), xb(x.size());
    for (size_t i = 0; i < w.size(); ++i) wb[i] = to_bf16(w[i]);
    for (size_t i = 0; i < x.size(); ++i) { xb[i] = to_bf16(x[i]); x[i] = from_bf16(xb[i]); }
    uint16_t *dw = dev(wb), *dx = dev(xb);
    uint8_t *dp;
    float *ds, *dy = dev(y0);
    CK(hipMalloc(&dp, wb.size()));
    CK(hipMalloc(&ds, N * 4));
    int rc = vk_quant_pack_i8(dw, dp, ds, N, K, 0);
    if (!rc)
        rc = wide ? vk_gemm_i8_wide(dp, ds, dx, K, dy, N, N, K, T, beta, NULL, VK_EPI_F32, 0)
                  : vk_gemm_i8_packed(dp, ds, dx, K, dy, N, N, K, T, beta, 0);
    CK(hipDeviceSynchronize());
    std::vector<float> y(y0.size()), sc(N);
    std::vector<uint8_t> p(wb.size());
    CK(hipMemcpy(y.data(), dy, y.size() * 4, hipMemcpyDeviceToHost));
    CK(hipMemcpy(sc.data(), ds, N * 4, hipMemcpyDeviceToHost));
    CK(hipMemcpy(p.data(), dp, p.size(), hipMemcpyDeviceToHost));
    CK(hipFree(dw)); CK(hipFree(dx)); CK(hipFree(dp)); CK(hipFree(ds)); CK(hipFree(dy));
    /* unpack and check the quantization itself: |q * s - w| <= s / 2 */
    double mq = 0, mr = 0, scale = 0;
    for (int n = 0; n < N; ++n)
        for (int k = 0; k < K; ++k) {
            const size_t i = ((size_t)(n / 16) * (K / 16) + k / 16) * 256 + (n % 16) * 16 + k % 16;
            const float wq = ((int)p[i] - 128) * sc[n];
            const float wr = from_bf16(wb[(size_t)n * K + k]);
            mq = fmax(mq, fabs(wq - wr) / sc[n]);
            w[(size_t)n * K + k] = wq;
        }
    for (int t = 0; t < T; ++t)
        for (int n = 0; n < N; ++n) {
            double s = 0;
            for (int k = 0; k < K; ++k) s += (double)x[(size_t)t * K + k] * w[(size_t)n * K + k];
            s += beta != 0.f ? y0[(size_t)t * N + n] : 0.0;
            scale = fmax(scale, fabs(s));
            mr = fmax(mr, fabs(y[(size_t)t * N + n] - s));
        }
    char what[96];
    snprintf(what, sizeof what, "gemm_i8%s T=%d N=%d K=%d beta=%g quant_err=%.3f%s",
             wide ? "_wide" : "", T, N, K, beta, mq, rc || mq > 0.5001 ? " (bad quant)" : "");
    report(what, rc || mq > 0.5001 ? 1.0 : mr / scale, 5e-7 * sqrt((double)K));
}

static void report_bitwise(const char *what, size_t ndiff, int rc) {
    const int ok = !rc && !ndiff;
    fails += !ok;
    printf("%-44s %zu differ%s %s\n", what, ndiff, rc ? " (unsupported)" : "", ok ? "ok" : "FAIL");
}

/* Elements of two device arrays whose bits differ. */
template <class T> static size_t ndiff_dev(const T *a, const T *b, size_t n) {
    std::vector<T> ha(n), hb(n);
    CK(hipMemcpy(ha.data(), a, n * sizeof(T), hipMemcpyDeviceToHost));
    CK(hipMemcpy(hb.data(), b, n * sizeof(T), hipMemcpyDeviceToHost));
    size_t d = 0;
    for (size_t i = 0; i < n; ++i)
        d += memcmp(&ha[i], &hb[i], sizeof(T)) != 0;
    return d;
}

/* Device packing of a host bf16 [N][K] matrix: bf16 fragments, or int8 + *scale. */
static void *pack_dev(const std::vector<uint16_t> &wb, int N, int K, int i8, float **scale) {
    uint16_t *dw = dev(wb);
    void *p;
    *scale = nullptr;
    if (i8) {
        uint8_t *q;
        CK(hipMalloc(&q, (size_t)N * K + (1 << 20)));
        CK(hipMalloc(scale, N * 4));
        vk_quant_pack_i8(dw, q, *scale, N, K, 0);
        p = q;
    } else {
        uint16_t *q = dev(wb);
        vk_pack_bf16(dw, q, N, K, 0);
        p = q;
    }
    CK(hipDeviceSynchronize());
    CK(hipFree(dw));
    return p;
}

static int gemm_pk_dev(const void *P, const float *scale, const uint16_t *X, int ldx, float *Y, int N,
                       int K, int T) {
    return scale ? vk_gemm_i8_packed((const uint8_t *)P, scale, X, ldx, Y, N, N, K, T, 0.f, 0)
                 : vk_gemm_bf16_packed((const uint16_t *)P, X, ldx, Y, N, N, K, T, 0.f, 0);
}

/* vk_gemm_packed_swiglu == packed GEMM on [gate; up] + vk_silu_mul_bf16, bitwise. */
static void test_swiglu(int T, int inter, int K, int i8) {
    std::vector<uint16_t> cat((size_t)2 * inter * K), il(cat.size()), xb((size_t)T * K);
    for (auto &v : cat) v = to_bf16(frand() * 0.05f);
    for (auto &v : xb) v = to_bf16(frand());
    for (int t = 0; t < inter / 8; ++t)
        for (int j = 0; j < 16; ++j) {
            const int src = j < 8 ? 8 * t + j : inter + 8 * t + j - 8;
            memcpy(&il[(size_t)(16 * t + j) * K], &cat[(size_t)src * K], (size_t)K * 2);
        }
    float *s1, *s2;
    void *p1 = pack_dev(cat, 2 * inter, K, i8, &s1), *p2 = pack_dev(il, 2 * inter, K, i8, &s2);
    std::vector<float> y((size_t)T * 2 * inter);
    std::vector<uint16_t> o((size_t)T * inter);
    uint16_t *dx = dev(xb), *o1 = dev(o), *o2 = dev(o);
    float *dy = dev(y);
    int rc = gemm_pk_dev(p1, s1, dx, K, dy, 2 * inter, K, T);
    vk_silu_mul_bf16(dy, o1, T, inter, 0);
    rc |= vk_gemm_packed_swiglu(p2, s2, dx, K, o2, inter, 2 * inter, K, T, 0);
    CK(hipDeviceSynchronize());
    char what[96];
    snprintf(what, sizeof what, "swiglu_%s T=%d inter=%d K=%d", i8 ? "i8" : "bf16", T, inter, K);
    report_bitwise(what, ndiff_dev(o1, o2, o.size()), rc);
    CK(hipFree(p1)); CK(hipFree(p2)); CK(hipFree(dx)); CK(hipFree(o1)); CK(hipFree(o2));
    CK(hipFree(dy));
    if (s1) { CK(hipFree(s1)); CK(hipFree(s2)); }
}

/*
 * vk_gemm_packed_ex == packed GEMM + vk_residual_add (bias, beta 1) and +
 * vk_bias_gelu_bf16 (bias, GELU epilogue), bitwise.
 */
static void test_packed_ex(int T, int N, int K, int i8) {
    std::vector<uint16_t> w((size_t)N * K), xb((size_t)T * K), g((size_t)T * N);
    for (auto &v : w) v = to_bf16(frand() * 0.05f);
    for (auto &v : xb) v = to_bf16(frand());
    std::vector<float> y0((size_t)T * N), b(N);
    for (auto &v : y0) v = frand();
    for (auto &v : b) v = frand() * 0.5f;
    float *sc;
    void *p = pack_dev(w, N, K, i8, &sc);
    uint16_t *dx = dev(xb), *g1 = dev(g), *g2 = dev(g);
    float *db = dev(b), *tmp = dev(y0), *y1 = dev(y0), *y2 = dev(y0);
    int rc = gemm_pk_dev(p, sc, dx, K, tmp, N, K, T);
    vk_residual_add(y2, N, tmp, N, db, T, N, 0);
    vk_bias_gelu_bf16(tmp, db, g2, T, N, 0, 0);
    rc |= vk_gemm_packed_ex(p, sc, dx, K, y1, N, N, K, T, 1.f, db, VK_EPI_F32, 0);
    rc |= vk_gemm_packed_ex(p, sc, dx, K, g1, N, N, K, T, 0.f, db, VK_EPI_GELU_BF16, 0);
    CK(hipDeviceSynchronize());
    char what[96];
    snprintf(what, sizeof what, "packed_ex_%s T=%d N=%d K=%d", i8 ? "i8" : "bf16", T, N, K);
    report_bitwise(what, ndiff_dev(y1, y2, y0.size()) + ndiff_dev(g1, g2, g.size()), rc);
    CK(hipFree(p)); CK(hipFree(dx)); CK(hipFree(g1)); CK(hipFree(g2)); CK(hipFree(db));
    CK(hipFree(tmp)); CK(hipFree(y1)); CK(hipFree(y2));
    if (sc) CK(hipFree(sc));
}

/*
 * vk_gemm_packed_mid's bias epilogues == its plain sum + vk_residual_add (bias,
 * beta 1) and + vk_bias_gelu_bf16 (GELU), bitwise.
 */
static void test_mid_ex(int T, int N, int K) {
    std::vector<uint16_t> w((size_t)N * K), xb((size_t)T * K), g((size_t)T * N);
    for (auto &v : w) v = to_bf16(frand() * 0.05f);
    for (auto &v : xb) v = to_bf16(frand());
    std::vector<float> y0((size_t)T * N), b(N);
    for (auto &v : y0) v = frand();
    for (auto &v : b) v = frand() * 0.5f;
    float *sc;
    uint16_t *p = (uint16_t *)pack_dev(w, N, K, 0, &sc), *dx = dev(xb), *g1 = dev(g), *g2 = dev(g);
    float *db = dev(b), *tmp = dev(y0), *y1 = dev(y0), *y2 = dev(y0);
    int rc = vk_gemm_packed_mid(p, dx, K, tmp, N, N, K, T, 0.f, NULL, VK_EPI_F32, 0);
    vk_residual_add(y2, N, tmp, N, db, T, N, 0);
    vk_bias_gelu_bf16(tmp, db, g2, T, N, 0, 0);
    rc |= vk_gemm_packed_mid(p, dx, K, y1, N, N, K, T, 1.f, db, VK_EPI_F32, 0);
    rc |= vk_gemm_packed_mid(p, dx, K, g1, N, N, K, T, 0.f, db, VK_EPI_GELU_BF16, 0);
    CK(hipDeviceSynchronize());
    char what[96];
    snprintf(what, sizeof what, "mid_ex T=%d N=%d K=%d", T, N, K);
    report_bitwise(what, ndiff_dev(y1, y2, y0.size()) + ndiff_dev(g1, g2, g.size()), rc);
    CK(hipFree(p)); CK(hipFree(dx)); CK(hipFree(g1)); CK(hipFree(g2)); CK(hipFree(db));
    CK(hipFree(tmp)); CK(hipFree(y1)); CK(hipFree(y2));
}

/*
 * vk_gemm_packed_mid on T > 192 rows (two row blocks per column group in one
 * grid) == the same GEMM on rows [0, 128) and [128, T) apart, bitwise: a row's
 * sums do not depend on its block. Shapes whose 128-row path also takes 32-k
 * chunks (N < 12288, K < 8192).
 */
static void test_mid_rows(int T, int N, int K) {
    std::vector<uint16_t> w((size_t)N * K), xb((size_t)T * K);
    for (auto &v : w) v = to_bf16(frand() * 0.05f);
    for (auto &v : xb) v = to_bf16(frand());
    std::vector<float> y0((size_t)T * N, 0.f);
    float *sc;
    uint16_t *p = (uint16_t *)pack_dev(w, N, K, 0, &sc), *dx = dev(xb);
    float *y1 = dev(y0), *y2 = dev(y0);
    int rc = vk_gemm_packed_mid(p, dx, K, y1, N, N, K, T, 0.f, NULL, VK_EPI_F32, 0);
    rc |= vk_gemm_packed_mid(p, dx, K, y2, N, N, K, 128, 0.f, NULL, VK_EPI_F32, 0);
    rc |= vk_gemm_packed_mid(p, dx + (size_t)128 * K, K, y2 + (size_t)128 * N, N, N, K, T - 128,
                             0.f, NULL, VK_EPI_F32, 0);
    CK(hipDeviceSynchronize());
    char what[96];
    snprintf(what, sizeof what, "mid_rows T=%d N=%d K=%d", T, N, K);
    report_bitwise(what, ndiff_dev(y1, y2, y0.size()), rc);
    CK(hipFree(p)); CK(hipFree(dx)); CK(hipFree(y1)); CK(hipFree(y2));
}

/*
 * vk_gemm_packed_mid_grp on 4096 columns at T > 192 rows (two calls, 2560 and
 * 1536 columns) == the first 4096 columns of the same GEMM on 4224 columns (one
 * call), bitwise: every column group keeps its place in the K rotation. Grouped
 * packing as GR00T N1.7's and VLA-JEPA's weights, accumulate with bias and the
 * GELU epilogue.
 */
static void test_mid_cols(int T, int K) {
    const int N = 4096, NW = 4224;
    std::vector<uint16_t> w((size_t)NW * K), xb((size_t)T * K), g((size_t)T * NW);
    for (auto &v : w) v = to_bf16(frand() * 0.05f);
    for (auto &v : xb) v = to_bf16(frand());
    std::vector<float> y0((size_t)T * NW), b(NW);
    for (auto &v : y0) v = frand();
    for (auto &v : b) v = frand() * 0.5f;
    uint16_t *dw = dev(w), *dx = dev(xb), *pw, *pn, *gw = dev(g), *gn = dev(g);
    CK(hipMalloc(&pw, w.size() * 2));
    CK(hipMalloc(&pn, (size_t)N * K * 2));
    int rc = vk_pack_bf16_grp(dw, pw, NW, K, 0);
    rc |= vk_pack_bf16_grp(dw, pn, N, K, 0); /* W's first 4096 rows */
    float *db = dev(b), *yw = dev(y0), *yn = dev(y0);
    rc |= vk_gemm_packed_mid_grp(pw, dx, K, yw, NW, NW, K, T, 1.f, db, VK_EPI_F32, 1, 0);
    rc |= vk_gemm_packed_mid_grp(pn, dx, K, yn, NW, N, K, T, 1.f, db, VK_EPI_F32, 1, 0);
    rc |= vk_gemm_packed_mid_grp(pw, dx, K, gw, NW, NW, K, T, 0.f, db, VK_EPI_GELU_BF16, 1, 0);
    rc |= vk_gemm_packed_mid_grp(pn, dx, K, gn, NW, N, K, T, 0.f, db, VK_EPI_GELU_BF16, 1, 0);
    CK(hipDeviceSynchronize());
    size_t d = 0;
    for (int r = 0; r < T; ++r)
        d += ndiff_dev(yw + (size_t)r * NW, yn + (size_t)r * NW, N) +
             ndiff_dev(gw + (size_t)r * NW, gn + (size_t)r * NW, N);
    char what[96];
    snprintf(what, sizeof what, "mid_cols T=%d N=%d K=%d", T, N, K);
    report_bitwise(what, d, rc);
    CK(hipFree(dw)); CK(hipFree(dx)); CK(hipFree(pw)); CK(hipFree(pn)); CK(hipFree(gw));
    CK(hipFree(gn)); CK(hipFree(db)); CK(hipFree(yw)); CK(hipFree(yn));
}

/* vk_gemm_bf16_packed_mid == vk_gemm_bf16_packed, bitwise: the same summation order. */
static void test_packed_mid_eq(int T, int N, int K, float beta) {
    std::vector<uint16_t> w((size_t)N * K), xb((size_t)T * K);
    for (auto &v : w) v = to_bf16(frand() * 0.05f);
    for (auto &v : xb) v = to_bf16(frand());
    std::vector<float> y0((size_t)T * N);
    for (auto &v : y0) v = frand();
    float *sc;
    uint16_t *p = (uint16_t *)pack_dev(w, N, K, 0, &sc), *dx = dev(xb);
    float *y1 = dev(y0), *y2 = dev(y0);
    int rc = vk_gemm_bf16_packed(p, dx, K, y1, N, N, K, T, beta, 0);
    rc |= vk_gemm_bf16_packed_mid(p, dx, K, y2, N, N, K, T, beta, 0);
    CK(hipDeviceSynchronize());
    char what[96];
    snprintf(what, sizeof what, "packed_mid T=%d N=%d K=%d beta=%g", T, N, K, beta);
    report_bitwise(what, ndiff_dev(y1, y2, y0.size()), rc);
    CK(hipFree(p)); CK(hipFree(dx)); CK(hipFree(y1)); CK(hipFree(y2));
}

/*
 * vk_gemm_f32q_epi on vk_f32_pack_quad weights == vk_gemm_f32_epi_wide on the
 * plain ones, bitwise, for every epilogue (Euler and the store read Y first),
 * strided X / Y and K that is not a multiple of 128.
 */
static void test_f32q(int T, int N, int K, int ldx, int ldy) {
    std::vector<float> w((size_t)N * K), x((size_t)T * ldx), b(N), y0((size_t)T * ldy);
    for (auto &v : w) v = frand() * 0.05f;
    for (auto &v : x) v = frand();
    for (auto &v : b) v = frand();
    for (auto &v : y0) v = frand();
    float *dw = dev(w), *dx = dev(x), *db = dev(b), *ya = dev(y0), *yb = dev(y0), *dq;
    CK(hipMalloc(&dq, vk_f32_quad_elems(N, K) * 4));
    int rc = vk_f32_pack_quad(dw, dq, N, K, 0);
    size_t nd = 0;
    for (int epi : {VK_F32_STORE, VK_F32_BIAS, VK_F32_BIAS_SILU, VK_F32_EULER, VK_F32_BIAS_RELU}) {
        CK(hipMemcpy(ya, y0.data(), y0.size() * 4, hipMemcpyHostToDevice));
        CK(hipMemcpy(yb, y0.data(), y0.size() * 4, hipMemcpyHostToDevice));
        rc |= vk_gemm_f32_epi_wide(dw, dx, ldx, ya, ldy, N, K, T, db, epi, 0.1f, 0);
        rc |= vk_gemm_f32q_epi(dq, dx, ldx, yb, ldy, N, K, T, db, epi, 0.1f, 0);
        CK(hipDeviceSynchronize());
        nd += ndiff_dev(ya, yb, y0.size());
    }
    char what[96];
    snprintf(what, sizeof what, "f32q T=%d N=%d K=%d, 5 epilogues", T, N, K);
    report_bitwise(what, nd, rc);
    CK(hipFree(dw)); CK(hipFree(dx)); CK(hipFree(db)); CK(hipFree(ya)); CK(hipFree(yb));
    CK(hipFree(dq));
}

/* vk_gemm_packed_wide_rope2d == vk_gemm_packed_wide then vk_rope2d_qk, bitwise (the ViT's qkv). */
static void test_wide_rope(int T, int N, int K) {
    const int H = N / 3;
    std::vector<uint16_t> wb((size_t)N * K), xb((size_t)T * K);
    for (auto &v : wb) v = to_bf16(frand() * 0.05f);
    for (auto &v : xb) v = to_bf16(frand());
    std::vector<float> b(N), cs((size_t)T * 64), sn((size_t)T * 64), y((size_t)T * N);
    for (auto &v : b) v = frand();
    for (size_t i = 0; i < cs.size(); ++i) {
        cs[i] = cosf(0.01f * i);
        sn[i] = sinf(0.01f * i);
    }
    float *scale = NULL;
    void *P = pack_dev(wb, N, K, 0, &scale);
    uint16_t *dx = dev(xb);
    float *db = dev(b), *dc = dev(cs), *ds = dev(sn), *ya = dev(y), *yb = dev(y);
    int rc = vk_gemm_packed_wide((const uint16_t *)P, dx, K, ya, N, N, K, T, 0.f, db, VK_EPI_F32, 0,
                                 0);
    vk_rope2d_qk(ya, N, dc, ds, T, H, 64, 0);
    rc |= vk_gemm_packed_wide_rope2d((const uint16_t *)P, dx, K, yb, N, N, K, T, db, dc, ds, 2 * H,
                                     0);
    CK(hipDeviceSynchronize());
    char what[96];
    snprintf(what, sizeof what, "wide_rope2d T=%d N=%d K=%d", T, N, K);
    report_bitwise(what, ndiff_dev(ya, yb, y.size()), rc);
    CK(hipFree(P)); CK(hipFree(dx)); CK(hipFree(db)); CK(hipFree(dc)); CK(hipFree(ds));
    CK(hipFree(ya)); CK(hipFree(yb));
}

/*
 * The _grp GEMMs on vk_pack_bf16_grp weights == vk_gemm_packed_mid (T > 64)
 * or vk_gemm_packed_ex (T <= 64, or force_packed) on vk_pack_bf16 weights,
 * bitwise, with the residual-add and GELU epilogues; the mid-T one also with
 * stream (non-temporal weight loads).
 */
static void test_grp(int T, int N, int K, int force_packed) {
    std::vector<uint16_t> w((size_t)N * K), xb((size_t)T * K), g((size_t)T * N);
    for (auto &v : w) v = to_bf16(frand() * 0.05f);
    for (auto &v : xb) v = to_bf16(frand());
    std::vector<float> y0((size_t)T * N), b(N);
    for (auto &v : y0) v = frand();
    for (auto &v : b) v = frand() * 0.5f;
    uint16_t *dw = dev(w), *dx = dev(xb), *g0 = dev(g), *g1 = dev(g), *g2 = dev(g), *p0, *p1;
    CK(hipMalloc(&p0, w.size() * 2));
    CK(hipMalloc(&p1, w.size() * 2));
    int rc = vk_pack_bf16(dw, p0, N, K, 0) | vk_pack_bf16_grp(dw, p1, N, K, 0);
    float *db = dev(b), *y1 = dev(y0), *y2 = dev(y0), *y3 = dev(y0);
    const int mid = T > 64 && !force_packed;
    /* grp: 0 vk_pack_bf16 weights, 1 the grouped ones, 2 grouped with stream */
    auto run = [&](const uint16_t *p, int grp, void *Y, float beta, int epi) {
        if (mid)
            return grp ? vk_gemm_packed_mid_grp(p, dx, K, Y, N, N, K, T, beta, db, epi, grp == 2, 0)
                       : vk_gemm_packed_mid(p, dx, K, Y, N, N, K, T, beta, db, epi, 0);
        return grp ? vk_gemm_packed_ex_grp(p, dx, K, Y, N, N, K, T, beta, db, epi, 0)
                   : vk_gemm_packed_ex(p, NULL, dx, K, Y, N, N, K, T, beta, db, epi, 0);
    };
    rc |= run(p0, 0, y1, 1.f, VK_EPI_F32) | run(p1, 1, y2, 1.f, VK_EPI_F32);
    rc |= run(p0, 0, g0, 0.f, VK_EPI_GELU_BF16) | run(p1, 1, g1, 0.f, VK_EPI_GELU_BF16);
    rc |= run(p1, 2, y3, 1.f, VK_EPI_F32) | run(p1, 2, g2, 0.f, VK_EPI_GELU_BF16);
    CK(hipDeviceSynchronize());
    char what[96];
    snprintf(what, sizeof what, "%s_grp T=%d N=%d K=%d", mid ? "mid" : "packed_ex", T, N, K);
    report_bitwise(what,
                   ndiff_dev(y1, y2, y0.size()) + ndiff_dev(g0, g1, g.size()) +
                       ndiff_dev(y1, y3, y0.size()) + ndiff_dev(g0, g2, g.size()),
                   rc);
    CK(hipFree(dw)); CK(hipFree(dx)); CK(hipFree(g0)); CK(hipFree(g1)); CK(hipFree(g2));
    CK(hipFree(p0)); CK(hipFree(p1)); CK(hipFree(db)); CK(hipFree(y1)); CK(hipFree(y2));
    CK(hipFree(y3));
}

/*
 * vk_gemm_packed_wide's bias epilogues == its plain sum + vk_residual_add (bias,
 * beta 1), + vk_bias_gelu_bf16 (GELU, and with the fp16 table) and + vk_bias
 * (f32, and rounded to fp16), bitwise. With xo every output also equals
 * vk_gemm_bf16_ex's on the unpacked weights (K must not be a power of two
 * >= 2048, where the tiled kernel rotates its K start).
 */
static void test_wide_ex(int T, int N, int K, int xo) {
    std::vector<uint16_t> w((size_t)N * K), xb((size_t)T * K), g((size_t)T * N);
    for (auto &v : w) v = to_bf16(frand() * 0.05f);
    for (auto &v : xb) v = to_bf16(frand());
    std::vector<float> y0((size_t)T * N), b(N);
    for (auto &v : y0) v = frand();
    for (auto &v : b) v = frand() * 0.5f;
    float *sc;
    uint16_t *p = (uint16_t *)pack_dev(w, N, K, 0, &sc), *dx = dev(xb);
    uint16_t *g1 = dev(g), *g2 = dev(g), *l1 = dev(g), *l2 = dev(g), *h1 = dev(g);
    float *db = dev(b), *tmp = dev(y0), *y1 = dev(y0), *y2 = dev(y0), *z1 = dev(y0);
    int rc = vk_gemm_packed_wide(p, dx, K, tmp, N, N, K, T, 0.f, NULL, VK_EPI_F32, xo, 0);
    vk_residual_add(y2, N, tmp, N, db, T, N, 0);
    vk_bias_gelu_bf16(tmp, db, g2, T, N, 0, 0);
    vk_bias_gelu_bf16(tmp, db, l2, T, N, 1, 0);
    vk_bias(tmp, db, T, N, N, 0);
    rc |= vk_gemm_packed_wide(p, dx, K, y1, N, N, K, T, 1.f, db, VK_EPI_F32, xo, 0);
    rc |= vk_gemm_packed_wide(p, dx, K, z1, N, N, K, T, 0.f, db, VK_EPI_F32, xo, 0);
    rc |= vk_gemm_packed_wide(p, dx, K, g1, N, N, K, T, 0.f, db, VK_EPI_GELU_BF16, xo, 0);
    rc |= vk_gemm_packed_wide(p, dx, K, l1, N, N, K, T, 0.f, db, VK_EPI_GELU_BF16_LUT, xo, 0);
    rc |= vk_gemm_packed_wide(p, dx, K, h1, N, N, K, T, 0.f, db, VK_EPI_F16, xo, 0);
    CK(hipDeviceSynchronize());
    std::vector<float> z(y0.size());
    CK(hipMemcpy(z.data(), tmp, z.size() * 4, hipMemcpyDeviceToHost));
    CK(hipMemcpy(g.data(), h1, g.size() * 2, hipMemcpyDeviceToHost));
    size_t nh = 0;
    for (size_t i = 0; i < z.size(); ++i) {
        const __half h = __float2half_rn(z[i]);
        nh += *reinterpret_cast<const uint16_t *>(&h) != g[i];
    }
    size_t n = ndiff_dev(y1, y2, y0.size()) + ndiff_dev(z1, tmp, y0.size()) +
               ndiff_dev(g1, g2, g.size()) + ndiff_dev(l1, l2, g.size()) + nh;
    if (xo) {
        uint16_t *dw = dev(w), *t16 = dev(g);
        float *t1 = dev(y0), *t0 = dev(y0);
        const int epis[3] = { VK_EPI_GELU_BF16, VK_EPI_GELU_BF16_LUT, VK_EPI_F16 };
        const uint16_t *wide16[3] = { g1, l1, h1 };
        rc |= vk_gemm_bf16_ex(dw, dx, K, t1, N, N, K, T, 1.f, db, VK_EPI_F32, 0);
        rc |= vk_gemm_bf16_ex(dw, dx, K, t0, N, N, K, T, 0.f, db, VK_EPI_F32, 0);
        n += ndiff_dev(t1, y1, y0.size()) + ndiff_dev(t0, z1, y0.size());
        for (int e = 0; e < 3; ++e) {
            rc |= vk_gemm_bf16_ex(dw, dx, K, t16, N, N, K, T, 0.f, db, epis[e], 0);
            n += ndiff_dev(t16, wide16[e], g.size());
        }
        CK(hipFree(dw)); CK(hipFree(t16)); CK(hipFree(t1)); CK(hipFree(t0));
    }
    char what[96];
    snprintf(what, sizeof what, "wide_ex%s T=%d N=%d K=%d", xo ? " (= tiled)" : "", T, N, K);
    report_bitwise(what, n, rc);
    CK(hipFree(p)); CK(hipFree(dx)); CK(hipFree(g1)); CK(hipFree(g2)); CK(hipFree(l1));
    CK(hipFree(l2)); CK(hipFree(h1)); CK(hipFree(db)); CK(hipFree(tmp)); CK(hipFree(y1));
    CK(hipFree(y2)); CK(hipFree(z1));
}

/* vk_attn_f32 (bf16 out) vs vk_gqa_attn_f32 (+ causal) in f32, per batch copy. */
static void test_attn_f32(int T, int S, int Hq, int Hkv, int hd, int causal, int batch) {
    const int qw = Hq * hd, kw = Hkv * hd;
    std::vector<float> q((size_t)batch * T * qw), k((size_t)batch * S * kw), v(k.size());
    for (auto &x : q) x = frand();
    for (auto &x : k) x = frand();
    for (auto &x : v) x = frand();
    std::vector<float> ref((size_t)batch * T * qw);
    std::vector<uint16_t> o(ref.size());
    float *dq = dev(q), *dk = dev(k), *dv = dev(v), *dr = dev(ref), *dsc;
    uint16_t *dout = dev(o);
    CK(hipMalloc(&dsc, (size_t)Hq * T * S * 4));
    const float scale = 1.0f / sqrtf((float)hd);
    for (int b = 0; b < batch; ++b) {
        const float *qb = dq + (size_t)b * T * qw, *kb = dk + (size_t)b * S * kw;
        const float *vb = dv + (size_t)b * S * kw;
        float *rb = dr + (size_t)b * T * qw;
        if (causal)
            vk_gqa_attn_f32_causal(qb, qw, kb, kw, vb, kw, rb, qw, dsc, T, Hq, Hkv, hd, scale, 0);
        else
            vk_gqa_attn_f32(qb, qw, kb, kw, vb, kw, rb, qw, dsc, T, S, Hq, Hkv, hd, scale, 0);
    }
    const int rc = vk_attn_f32(dq, qw, dk, kw, dv, kw, dout, qw, T, S, Hq, Hkv, hd, scale, causal,
                               batch, (int64_t)T * qw, (int64_t)S * kw, (int64_t)T * qw, 0);
    CK(hipDeviceSynchronize());
    CK(hipMemcpy(ref.data(), dr, ref.size() * 4, hipMemcpyDeviceToHost));
    CK(hipMemcpy(o.data(), dout, o.size() * 2, hipMemcpyDeviceToHost));
    double mr = 0, scl = 0;
    for (size_t i = 0; i < ref.size(); ++i) {
        uint32_t u = (uint32_t)o[i] << 16;
        float f;
        memcpy(&f, &u, 4);
        scl = fmax(scl, fabs(ref[i]));
        mr = fmax(mr, fabs(f - ref[i]));
    }
    char what[96];
    snprintf(what, sizeof what, "attn_f32 T=%d S=%d H=%d/%d hd=%d%s x%d", T, S, Hq, Hkv, hd,
             causal ? " causal" : "", batch);
    report(what, rc ? 1.0 : mr / scl, 4e-3);
    CK(hipFree(dq)); CK(hipFree(dk)); CK(hipFree(dv)); CK(hipFree(dr)); CK(hipFree(dsc));
    CK(hipFree(dout));
}

/* vk_attn_f32's two score mappings (vk_attn_f32_map 0 / 1) give the same bits. */
static void test_attn_map(int T, int S, int Hq, int Hkv, int hd, int causal, int batch) {
    const int qw = Hq * hd, kw = Hkv * hd;
    std::vector<float> q((size_t)batch * T * qw), k((size_t)batch * S * kw), v(k.size());
    for (auto &x : q) x = frand();
    for (auto &x : k) x = frand();
    for (auto &x : v) x = frand();
    std::vector<uint16_t> o((size_t)batch * T * qw);
    float *dq = dev(q), *dk = dev(k), *dv = dev(v);
    uint16_t *oa = dev(o), *ob = dev(o);
    const float scale = 1.0f / sqrtf((float)hd);
    int rc = 0;
    for (int m = 0; m < 2; ++m)
        rc |= vk_attn_f32_map(m, dq, qw, dk, kw, dv, kw, m ? ob : oa, qw, T, S, Hq, Hkv, hd,
                              scale, causal, batch, (int64_t)T * qw, (int64_t)S * kw,
                              (int64_t)T * qw, 0);
    CK(hipDeviceSynchronize());
    char what[96];
    snprintf(what, sizeof what, "attn_f32 maps T=%d S=%d H=%d/%d hd=%d%s x%d", T, S, Hq, Hkv, hd,
             causal ? " causal" : "", batch);
    report_bitwise(what, ndiff_dev(oa, ob, o.size()), rc);
    CK(hipFree(dq)); CK(hipFree(dk)); CK(hipFree(dv)); CK(hipFree(oa)); CK(hipFree(ob));
}

/*
 * vk_gemm_packed_rope == packed GEMM + vk_qkv_store_d (nkv > 0) or
 * vk_rope_neox_d (nkv = 0), bitwise on q, k, v and the fp16 copies.
 */
static void test_rope_fused(int T, int nq, int nkv, int K, int i8) {
    const int N = (nq + 2 * nkv) * 64, kv = nkv * 64, nr = (nq + nkv) * 64;
    std::vector<uint16_t> w((size_t)N * K), wr(w.size()), xb((size_t)T * K);
    for (auto &v : w) v = to_bf16(frand() * 0.05f);
    for (auto &v : xb) v = to_bf16(frand());
    for (int r = 0; r < N; ++r)
        memcpy(&wr[(size_t)r * K], &w[(size_t)(r < nr ? vk_rope_rows(r) : r) * K], (size_t)K * 2);
    std::vector<int32_t> pos(T);
    for (int t = 0; t < T; ++t) pos[t] = (t * 37 + 11) % 300;
    float *s1, *s2;
    void *p1 = pack_dev(w, N, K, i8, &s1), *p2 = pack_dev(wr, N, K, i8, &s2);
    std::vector<float> y((size_t)T * N), qf((size_t)T * nq * 64), kvf((size_t)T * (kv ? kv : 1));
    std::vector<uint16_t> kvh(kvf.size());
    uint16_t *dx = dev(xb);
    int32_t *dpos = dev(pos);
    float *dy = dev(y), *q1 = dev(qf), *q2 = dev(qf), *k1 = dev(kvf), *k2 = dev(kvf), *v1 = dev(kvf),
          *v2 = dev(kvf);
    uint16_t *k161 = dev(kvh), *k162 = dev(kvh), *v161 = dev(kvh), *v162 = dev(kvh);
    int rc = gemm_pk_dev(p1, s1, dx, K, dy, N, K, T);
    if (nkv)
        vk_qkv_store_d(dy, N, dpos, T, nq, nkv, 64, 10000.f, q1, nq * 64, k1, v1, kv, k161, v161, 0);
    else
        vk_rope_neox_d(dy, N, q1, nq * 64, dpos, T, nq, 64, 10000.f, 0);
    const vk_rope_out o = { dpos, 10000.f, nq, nkv, q2, nq * 64, k2, v2, kv, k162, v162 };
    rc |= vk_gemm_packed_rope(p2, s2, dx, K, K, T, &o, 0);
    CK(hipDeviceSynchronize());
    size_t nd = ndiff_dev(q1, q2, qf.size());
    if (nkv)
        nd += ndiff_dev(k1, k2, kvf.size()) + ndiff_dev(v1, v2, kvf.size()) +
              ndiff_dev(k161, k162, kvh.size()) + ndiff_dev(v161, v162, kvh.size());
    char what[96];
    snprintf(what, sizeof what, "rope_fused_%s T=%d nq=%d nkv=%d K=%d", i8 ? "i8" : "bf16", T, nq,
             nkv, K);
    report_bitwise(what, nd, rc);
    for (void *p : { p1, p2, (void *)dx, (void *)dpos, (void *)dy, (void *)q1, (void *)q2,
                     (void *)k1, (void *)k2, (void *)v1, (void *)v2, (void *)k161, (void *)k162,
                     (void *)v161, (void *)v162 })
        CK(hipFree(p));
    if (s1) { CK(hipFree(s1)); CK(hipFree(s2)); }
}

/* vk_gemm_packed_geglu == packed GEMM on [gate; up] + vk_geglu_cat_bf16, bitwise. */
static void test_geglu(int T, int inter, int K, int i8) {
    std::vector<uint16_t> cat((size_t)2 * inter * K), il(cat.size()), xb((size_t)T * K);
    for (auto &v : cat) v = to_bf16(frand() * 0.05f);
    for (auto &v : xb) v = to_bf16(frand());
    for (int t = 0; t < inter / 8; ++t)
        for (int j = 0; j < 16; ++j) {
            const int src = j < 8 ? 8 * t + j : inter + 8 * t + j - 8;
            memcpy(&il[(size_t)(16 * t + j) * K], &cat[(size_t)src * K], (size_t)K * 2);
        }
    float *s1, *s2;
    void *p1 = pack_dev(cat, 2 * inter, K, i8, &s1), *p2 = pack_dev(il, 2 * inter, K, i8, &s2);
    std::vector<float> y((size_t)T * 2 * inter);
    std::vector<uint16_t> o((size_t)T * inter);
    uint16_t *dx = dev(xb), *o1 = dev(o), *o2 = dev(o);
    float *dy = dev(y);
    int rc = gemm_pk_dev(p1, s1, dx, K, dy, 2 * inter, K, T);
    vk_geglu_cat_bf16(dy, o1, inter, T, inter, 0);
    rc |= vk_gemm_packed_geglu(p2, s2, dx, K, o2, inter, 2 * inter, K, T, 0);
    CK(hipDeviceSynchronize());
    char what[96];
    snprintf(what, sizeof what, "geglu_%s T=%d inter=%d K=%d", i8 ? "i8" : "bf16", T, inter, K);
    report_bitwise(what, ndiff_dev(o1, o2, o.size()), rc);
    CK(hipFree(p1)); CK(hipFree(p2)); CK(hipFree(dx)); CK(hipFree(o1)); CK(hipFree(o2));
    CK(hipFree(dy));
    if (s1) { CK(hipFree(s1)); CK(hipFree(s2)); }
}

/*
 * vk_gemm_packed_rope_tab == packed GEMM + vk_qkv_rope_tab, bitwise on q, k,
 * v and the fp16 q / k / V^T copies.
 */
static void test_rope_tab(int T, int nq, int nkv, int hd, int K, int i8) {
    const int N = (nq + 2 * nkv) * hd, kv = nkv * hd, qf = nq * hd, nr = (nq + nkv) * hd;
    const int vt_ld = (T + 63) / 64 * 64;
    std::vector<uint16_t> w((size_t)N * K), wr(w.size()), xb((size_t)T * K);
    for (auto &v : w) v = to_bf16(frand() * 0.05f);
    for (auto &v : xb) v = to_bf16(frand());
    for (int r = 0; r < N; ++r)
        memcpy(&wr[(size_t)r * K], &w[(size_t)(r < nr ? vk_rope_rows_hd(r, hd) : r) * K],
               (size_t)K * 2);
    std::vector<int32_t> pos(T);
    for (int t = 0; t < T; ++t) pos[t] = (t * 37 + 11) % 600;
    float *s1, *s2;
    void *p1 = pack_dev(w, N, K, i8, &s1), *p2 = pack_dev(wr, N, K, i8, &s2);
    std::vector<float> y((size_t)T * N), qv((size_t)T * qf), kvf((size_t)T * kv),
        cs((size_t)T * hd);
    std::vector<uint16_t> qh(qv.size()), kh(kvf.size()), vth((size_t)kv * vt_ld);
    uint16_t *dx = dev(xb);
    int32_t *dpos = dev(pos);
    float *dy = dev(y), *dcs = dev(cs), *q1 = dev(qv), *q2 = dev(qv), *k1 = dev(kvf),
          *k2 = dev(kvf), *v1 = dev(kvf), *v2 = dev(kvf);
    uint16_t *q161 = dev(qh), *q162 = dev(qh), *k161 = dev(kh), *k162 = dev(kh),
             *vt1 = dev(vth), *vt2 = dev(vth);
    vk_rope_table(dpos, T, hd, 10000.f, dcs, 0);
    int rc = gemm_pk_dev(p1, s1, dx, K, dy, N, K, T);
    vk_qkv_rope_tab(dy, N, dcs, T, nq, nkv, hd, q1, qf, k1, v1, kv, q161, k161, vt1, vt_ld, 0);
    vk_rope_out o = {};
    o.nq = nq;
    o.nkv = nkv;
    o.q = q2;
    o.q_ld = qf;
    o.k = k2;
    o.v = v2;
    o.kv_ld = kv;
    o.k16 = k162;
    o.cs = dcs;
    o.hd = hd;
    o.q16 = q162;
    o.vt16 = vt2;
    o.vt_ld = vt_ld;
    rc |= vk_gemm_packed_rope_tab(p2, s2, dx, K, K, T, &o, 0);
    CK(hipDeviceSynchronize());
    const size_t nd = ndiff_dev(q1, q2, qv.size()) + ndiff_dev(k1, k2, kvf.size()) +
                      ndiff_dev(v1, v2, kvf.size()) + ndiff_dev(q161, q162, qh.size()) +
                      ndiff_dev(k161, k162, kh.size()) + ndiff_dev(vt1, vt2, vth.size());
    char what[96];
    snprintf(what, sizeof what, "rope_tab_%s T=%d nq=%d nkv=%d hd=%d K=%d", i8 ? "i8" : "bf16", T,
             nq, nkv, hd, K);
    report_bitwise(what, nd, rc);
    for (void *p : { p1, p2, (void *)dx, (void *)dpos, (void *)dy, (void *)dcs, (void *)q1,
                     (void *)q2, (void *)k1, (void *)k2, (void *)v1, (void *)v2, (void *)q161,
                     (void *)q162, (void *)k161, (void *)k162, (void *)vt1, (void *)vt2 })
        CK(hipFree(p));
    if (s1) { CK(hipFree(s1)); CK(hipFree(s2)); }
}

/*
 * The T <= 64 packed GEMM's rows do not depend on T: T rows (three row
 * fragments up to 48) equal the first T of 64 rows (four), bitwise.
 */
static void test_packed_rows(int T, int N, int K, int i8) {
    std::vector<uint16_t> wb((size_t)N * K), xb((size_t)64 * K);
    for (auto &v : wb) v = to_bf16(frand() * 0.05f);
    for (auto &v : xb) v = to_bf16(frand());
    float *sc;
    void *p = pack_dev(wb, N, K, i8, &sc);
    std::vector<float> y((size_t)64 * N);
    uint16_t *dx = dev(xb);
    float *y1 = dev(y), *y2 = dev(y);
    int rc = gemm_pk_dev(p, sc, dx, K, y1, N, K, T);
    rc |= gemm_pk_dev(p, sc, dx, K, y2, N, K, 64);
    CK(hipDeviceSynchronize());
    char what[96];
    snprintf(what, sizeof what, "packed_rows_%s T=%d of 64 N=%d K=%d", i8 ? "i8" : "bf16", T, N,
             K);
    report_bitwise(what, ndiff_dev(y1, y2, (size_t)T * N), rc);
    CK(hipFree(p)); CK(hipFree(dx)); CK(hipFree(y1)); CK(hipFree(y2));
    if (sc) CK(hipFree(sc));
}

/* Effective weight bandwidth of the T <= 64 GEMM at the denoise shapes. */
static int g_packed = 1;
static void gemm_any(const uint16_t *w, const uint16_t *x, int ldx, float *y, int N, int K, int T) {
    if (g_packed)
        vk_gemm_bf16_packed(w, x, ldx, y, N, N, K, T, 0.f, 0);
    else
        vk_gemm_bf16(w, x, ldx, y, N, N, K, T, 0.f, 0);
}

static void bench_gemm(int T, int N, int K) {
    std::vector<uint16_t> wb((size_t)N * K, 0x3c00), xb((size_t)T * K, 0x3c00);
    std::vector<float> y((size_t)T * N, 0.f);
    uint16_t *dw = dev(wb), *dx = dev(xb);
    float *dy = dev(y);
    /* rotate over enough weight copies to defeat the 32 MB last-level cache */
    const int copies = (int)(256.0e6 / (wb.size() * 2.0)) + 1;
    std::vector<uint16_t *> ws(copies);
    for (int c = 0; c < copies; ++c) ws[c] = dev(wb, 0);
    hipEvent_t a, b;
    CK(hipEventCreate(&a)); CK(hipEventCreate(&b));
    for (int i = 0; i < copies; ++i) gemm_any(ws[i], dx, K, dy, N, K, T);
    const int iters = copies * 4;
    CK(hipEventRecord(a, 0));
    for (int i = 0; i < iters; ++i) gemm_any(ws[i % copies], dx, K, dy, N, K, T);
    CK(hipEventRecord(b, 0));
    CK(hipEventSynchronize(b));
    float ms;
    CK(hipEventElapsedTime(&ms, a, b));
    const double us = ms * 1e3 / iters;
    printf("bench gemm_bf16 T=%d N=%-5d K=%-5d %7.2f us  %6.1f GB/s\n", T, N, K, us,
           wb.size() * 2.0 / us * 1e-3);
    for (auto p : ws) CK(hipFree(p));
    CK(hipFree(dw)); CK(hipFree(dx)); CK(hipFree(dy));
}

/* The f32 rows kernel vs its lane-quad form on cold weights (copies past the 32 MB cache). */
static void bench_f32rows(int T, int N, int K) {
    std::vector<float> w((size_t)N * K), x((size_t)T * K), b(N), y((size_t)T * N);
    for (auto &v : w) v = frand() * 0.05f;
    for (auto &v : x) v = frand();
    for (auto &v : b) v = frand();
    const int copies = (int)(256.0e6 / (w.size() * 4.0)) + 1;
    std::vector<float *> ws(copies), wq(copies);
    for (int c = 0; c < copies; ++c) {
        ws[c] = dev(w, 0);
        CK(hipMalloc(&wq[c], vk_f32_quad_elems(N, K) * 4));
        if (vk_f32_pack_quad(ws[c], wq[c], N, K, 0)) exit(1);
    }
    float *dx = dev(x), *db = dev(b), *ya = dev(y), *yb = dev(y);
    hipEvent_t a, e;
    CK(hipEventCreate(&a)); CK(hipEventCreate(&e));
    for (int q = 0; q < 2; ++q) {
        auto run = [&](int i) {
            const int rc = q ? vk_gemm_f32q_epi(wq[i], dx, K, yb, N, N, K, T, db, VK_F32_BIAS, 0.f, 0)
                             : vk_gemm_f32_epi_wide(ws[i], dx, K, ya, N, N, K, T, db, VK_F32_BIAS,
                                                    0.f, 0);
            if (rc) exit(1);
        };
        for (int i = 0; i < copies; ++i) run(i);
        CK(hipEventRecord(a, 0));
        for (int i = 0; i < copies * 4; ++i) run(i % copies);
        CK(hipEventRecord(e, 0));
        CK(hipEventSynchronize(e));
        float ms;
        CK(hipEventElapsedTime(&ms, a, e));
        const double us = ms * 1e3 / (copies * 4);
        printf("bench f32 %-5s T=%d N=%-5d K=%-5d %8.2f us %6.1f GB/s\n", q ? "quad" : "rows", T, N,
               K, us, w.size() * 4.0 / us * 1e-3);
    }
    printf("  outputs %s\n", ndiff_dev(ya, yb, y.size()) ? "DIFFER" : "bitwise equal");
    for (int c = 0; c < copies; ++c) { CK(hipFree(ws[c])); CK(hipFree(wq[c])); }
    CK(hipFree(dx)); CK(hipFree(db)); CK(hipFree(ya)); CK(hipFree(yb));
}

/*
 * bf16 vs int8 packed weights on random data, rotating copies past the 32 MB
 * cache; BENCH_PLAIN=1 adds vk_gemm_bf16 on the unpacked copies.
 */
static void bench_wq(int T, int N, int K) {
    std::vector<uint16_t> wb((size_t)N * K), xb((size_t)T * K);
    for (auto &v : wb) v = to_bf16(frand() * 0.05f);
    for (auto &v : xb) v = to_bf16(frand());
    std::vector<float> y((size_t)T * N, 0.f);
    uint16_t *dx = dev(xb);
    float *dy = dev(y), *ds;
    CK(hipMalloc(&ds, N * 4));
    /* BENCH_COPIES=n: rotate over n copies only (1: hot in L2, ~8: within the 32 MB cache) */
    const char *nc = getenv("BENCH_COPIES");
    const int copies = nc ? atoi(nc) : (int)(256.0e6 / (wb.size() * 1.0)) + 1;
    const char *pl = getenv("BENCH_PLAIN");
    const int plain = pl && *pl && *pl != '0';
    std::vector<uint16_t *> wp(copies), wu(copies, nullptr), wg(copies, nullptr);
    std::vector<uint8_t *> qp(copies);
    const int grp = N % (16 * VK_PACK_GROUP) == 0;
    for (int c = 0; c < copies; ++c) {
        uint16_t *w = dev(wb, 0);
        CK(hipMalloc(&wp[c], wb.size() * 2));
        CK(hipMalloc(&qp[c], wb.size()));
        vk_pack_bf16(w, wp[c], N, K, 0);
        if (grp) {
            CK(hipMalloc(&wg[c], wb.size() * 2));
            vk_pack_bf16_grp(w, wg[c], N, K, 0);
        }
        vk_quant_pack_i8(w, qp[c], ds, N, K, 0);
        CK(hipDeviceSynchronize());
        if (plain)
            wu[c] = w;
        else
            CK(hipFree(w));
    }
    hipEvent_t a, b;
    CK(hipEventCreate(&a)); CK(hipEventCreate(&b));
    const int mid = T > 64 && T <= 256;
    for (int q = 0; q < 8; ++q) {
        if ((q == 2 && !plain) || ((q == 3 || q == 5 || q == 6) && !mid) || (q == 4 && T <= 64) ||
            ((q < 2 || q == 7) && T > 192) || (q >= 6 && !grp))
            continue;
        auto run = [&](int i) {
            if (q == 7) return vk_gemm_packed_ex_grp(wg[i % copies], dx, K, dy, N, N, K, T, 0.f, NULL, VK_EPI_F32, 0);
            if (q == 6) return vk_gemm_packed_mid_grp(wg[i % copies], dx, K, dy, N, N, K, T, 0.f, NULL, VK_EPI_F32, 1, 0);
            if (q == 5) return vk_gemm_bf16_packed_mid(wp[i % copies], dx, K, dy, N, N, K, T, 0.f, 0);
            if (q == 4) return vk_gemm_packed_wide(wp[i % copies], dx, K, dy, N, N, K, T, 0.f, NULL, VK_EPI_F32, 0, 0);
            if (q == 3) return vk_gemm_packed_mid(wp[i % copies], dx, K, dy, N, N, K, T, 0.f, NULL, VK_EPI_F32, 0);
            if (q == 2) return vk_gemm_bf16(wu[i % copies], dx, K, dy, N, N, K, T, 0.f, 0);
            if (q) return vk_gemm_i8_packed(qp[i % copies], ds, dx, K, dy, N, N, K, T, 0.f, 0);
            return vk_gemm_bf16_packed(wp[i % copies], dx, K, dy, N, N, K, T, 0.f, 0);
        };
        if (run(0))
            continue;
        for (int i = 0; i < copies + 20; ++i) run(i);
        const char *ni = getenv("BENCH_ITERS");
        const int iters = ni ? atoi(ni) : copies * 8 < 200 ? 200 : copies * 8;
        CK(hipEventRecord(a, 0));
        for (int i = 0; i < iters; ++i) run(i);
        CK(hipEventRecord(b, 0));
        CK(hipEventSynchronize(b));
        float ms;
        CK(hipEventElapsedTime(&ms, a, b));
        const double us = ms * 1e3 / iters;
        printf("bench %s T=%d N=%-5d K=%-5d %7.2f us  %6.1f GB/s  %5.1f TFLOP/s\n",
               q == 7   ? "packed_grp "
               : q == 6 ? "mid_grp    "
               : q == 5 ? "pmid_bf16  "
               : q == 4 ? "wide_bf16  "
               : q == 3 ? "mid_bf16   "
               : q == 2 ? "plain_bf16 "
               : q      ? "packed_i8  "
                        : "packed_bf16",
               T, N, K, us, wb.size() * (q == 1 ? 1.0 : 2.0) / us * 1e-3,
               2.0 * T * N * K / us * 1e-6);
    }
    for (int c = 0; c < copies; ++c) {
        CK(hipFree(wp[c]));
        CK(hipFree(qp[c]));
        if (wu[c]) CK(hipFree(wu[c]));
        if (wg[c]) CK(hipFree(wg[c]));
    }
    CK(hipFree(dx)); CK(hipFree(dy)); CK(hipFree(ds));
}

__global__ void k_read_bw(const uint4 *p, size_t n, unsigned *out) {
    unsigned acc = 0;
    for (size_t i = (size_t)blockIdx.x * blockDim.x + threadIdx.x; i < n;
         i += (size_t)gridDim.x * blockDim.x) {
        const uint4 v = p[i];
        acc ^= v.x ^ v.y ^ v.z ^ v.w;
    }
    if (acc == 0x12345678u)
        out[0] = acc;
}

/* Streaming-read ceiling over a buffer far larger than the last-level cache. */
static void bench_read_bw() {
    const size_t bytes = (size_t)1 << 30;
    uint4 *p;
    unsigned *o;
    CK(hipMalloc(&p, bytes));
    CK(hipMalloc(&o, 4));
    CK(hipMemset(p, 1, bytes));
    hipEvent_t a, b;
    CK(hipEventCreate(&a)); CK(hipEventCreate(&b));
    for (int blocks : { 160, 640, 2560 }) {
        k_read_bw<<<blocks, 256>>>(p, bytes / 16, o);
        CK(hipEventRecord(a, 0));
        for (int i = 0; i < 5; ++i) k_read_bw<<<blocks, 256>>>(p, bytes / 16, o);
        CK(hipEventRecord(b, 0));
        CK(hipEventSynchronize(b));
        float ms;
        CK(hipEventElapsedTime(&ms, a, b));
        printf("read bw: %5d blocks  %6.1f GB/s\n", blocks, 5.0 * bytes / (ms * 1e-3) * 1e-9);
    }
    CK(hipFree(p)); CK(hipFree(o));
}

/* Throughput of vk_gemm_bf16 at the vision / prefix shapes. */
/* pi05 single-KV-head attention: R = T * Hq query rows of D, S keys, og = Hq. */
static void bench_attn_wide(int R, int S, int D, int og) {
    std::vector<float> q((size_t)R * D), kv((size_t)S * D);
    uint32_t st = 777;
    auto rnd = [&] {
        st = st * 1664525u + 1013904223u;
        return ((float)(st >> 8) / 16777216.0f - 0.5f);
    };
    for (auto &x : q) x = rnd();
    for (auto &x : kv) x = rnd();
    std::vector<uint16_t> o((size_t)R * D);
    std::vector<float> ws((size_t)64 * R * (D + 2));
    float *dq = dev(q), *dk = dev(kv), *dv = dev(kv), *dws = dev(ws);
    uint16_t *dout = dev(o);
    auto run = [&] {
        if (vk_flash_attn_wide(dq, D, dk, D, dv, D, dout, D * og, R, S, 1, 1, D,
                               1.0f / sqrtf((float)D), 1, 0, 0, 0, og, dws, ws.size(), 0))
            fprintf(stderr, "bench: unsupported\n");
    };
    for (int i = 0; i < 5; ++i) run();
    hipEvent_t a, b;
    CK(hipEventCreate(&a)); CK(hipEventCreate(&b));
    const int iters = 50;
    CK(hipEventRecord(a, 0));
    for (int i = 0; i < iters; ++i) run();
    CK(hipEventRecord(b, 0));
    CK(hipEventSynchronize(b));
    float ms;
    CK(hipEventElapsedTime(&ms, a, b));
    const double us = ms * 1e3 / iters;
    printf("bench attn_wide R=%-5d S=%-5d D=%d %8.1f us  %5.1f TFLOP/s\n", R, S, D, us,
           4.0 * R * S * D / us * 1e-6);
    CK(hipFree(dq)); CK(hipFree(dk)); CK(hipFree(dv)); CK(hipFree(dws)); CK(hipFree(dout));
}

/* vk_flash_attn_kvt vs exact attention on the fp16-rounded q / k / v; bench > 0 times it. */
static void test_attn_kvt(int R, int S, int og, int bench) {
    const int D = 256, vt_ld = (S + 63) / 64 * 64 + 64;
    std::vector<float> q((size_t)R * D), k((size_t)S * D), v((size_t)S * D);
    for (auto &a : q) a = from_half(frand());
    for (auto &a : k) a = from_half(frand());
    for (auto &a : v) a = from_half(frand());
    std::vector<uint16_t> k16(k.size()), vt((size_t)D * vt_ld, 0), out((size_t)R * D);
    auto h16 = [](float f) { __half h = __float2half_rn(f); return *reinterpret_cast<uint16_t *>(&h); };
    for (int j = 0; j < S; ++j)
        for (int d = 0; d < D; ++d) {
            k16[(size_t)j * D + d] = h16(k[(size_t)j * D + d]);
            vt[(size_t)d * vt_ld + j] = h16(v[(size_t)j * D + d]);
        }
    std::vector<float> ws((size_t)64 * R * 258);
    std::vector<uint16_t> q16(q.size());
    for (size_t i = 0; i < q.size(); ++i) q16[i] = h16(q[i]);
    uint16_t *dq = dev(q16);
    float *dws = dev(ws);
    uint16_t *dk = dev(k16), *dvt = dev(vt), *dout = dev(out);
    const float scale = 1.0f / 16.0f;
    auto run = [&] {
        return vk_flash_attn_kvt(dq, D, dk, D, dvt, vt_ld, dout, D * og, R, S, scale, og, dws,
                                 ws.size(), 0);
    };
    const int rc = run();
    CK(hipDeviceSynchronize());
    if (bench) {
        hipEvent_t a, b;
        CK(hipEventCreate(&a)); CK(hipEventCreate(&b));
        for (int i = 0; i < 5; ++i) run();
        CK(hipEventRecord(a, 0));
        for (int i = 0; i < 50; ++i) run();
        CK(hipEventRecord(b, 0));
        CK(hipEventSynchronize(b));
        float ms;
        CK(hipEventElapsedTime(&ms, a, b));
        const double us = ms * 1e3 / 50;
        printf("bench attn_kvt  R=%-5d S=%-5d D=%d %8.1f us  %5.1f TFLOP/s\n", R, S, D, us,
               4.0 * R * S * D / us * 1e-6);
    }
    CK(hipMemcpy(out.data(), dout, out.size() * 2, hipMemcpyDeviceToHost));
    CK(hipFree(dq)); CK(hipFree(dws)); CK(hipFree(dk)); CK(hipFree(dvt)); CK(hipFree(dout));
    if (bench)
        return;
    double mr = 0;
    std::vector<double> sc(S);
    for (int i = 0; i < R; ++i) {
        double mx = -INFINITY;
        for (int j = 0; j < S; ++j) {
            double s = 0;
            for (int d = 0; d < D; ++d) s += (double)q[(size_t)i * D + d] * k[(size_t)j * D + d];
            sc[j] = s * scale;
            mx = fmax(mx, sc[j]);
        }
        double den = 0;
        for (int j = 0; j < S; ++j) { sc[j] = exp(sc[j] - mx); den += sc[j]; }
        for (int d = 0; d < D; ++d) {
            double o = 0;
            for (int j = 0; j < S; ++j) o += sc[j] * v[(size_t)j * D + d];
            const double got = from_bf16(out[(size_t)(i / og) * D * og + (i % og) * D + d]);
            mr = fmax(mr, fabs(got - o / den));
        }
    }
    char what[96];
    snprintf(what, sizeof what, "flash_attn_kvt R=%d S=%d og=%d%s", R, S, og,
             rc ? " (unsupported)" : "");
    report(what, rc ? 1.0 : mr, 6e-3);
}

/* SmolVLA expert attention timing (T = chunk queries over S fp16 keys). */
static void bench_attn_kv16(int T, int S, int Hq, int Hkv, int masked) {
    const int D = 64, qld = Hq * D, kld = Hkv * D;
    std::vector<float> q((size_t)T * qld), mask((size_t)T * S);
    std::vector<uint16_t> k16((size_t)(S + 16) * kld), v16((size_t)(S + 16) * kld);
    uint32_t st = 4242;
    auto rnd = [&] {
        st = st * 1664525u + 1013904223u;
        return ((float)(st >> 8) / 16777216.0f - 0.5f);
    };
    auto h16 = [](float f) { __half h = __float2half_rn(f); return *reinterpret_cast<uint16_t *>(&h); };
    for (auto &a : q) a = rnd() * 4.f;
    for (auto &a : k16) a = h16(rnd() * 4.f);
    for (auto &a : v16) a = h16(rnd() * 2.f);
    for (int i = 0; i < T; ++i)
        for (int j = 0; j < S; ++j)
            mask[(size_t)i * S + j] = (j % 11 == 5 || j > S - T + i) ? -INFINITY : 0.f;
    float *dq = dev(q), *dm = masked ? dev(mask) : nullptr;
    uint16_t *dk = dev(k16), *dv = dev(v16);
    std::vector<uint16_t> o((size_t)T * qld);
    uint16_t *dout = dev(o);
    hipEvent_t a, b;
    CK(hipEventCreate(&a)); CK(hipEventCreate(&b));
    auto run = [&] { return vk_attn_kv16(dq, qld, dk, dv, kld, dm, dout, qld, T, S, Hq, Hkv, 0.125f, 0); };
    for (int i = 0; i < 5; ++i) run();
    CK(hipEventRecord(a, 0));
    for (int i = 0; i < 200; ++i) run();
    CK(hipEventRecord(b, 0));
    CK(hipEventSynchronize(b));
    float ms;
    CK(hipEventElapsedTime(&ms, a, b));
    printf("bench attn_kv16 T=%d S=%-4d Hq=%d mask=%d %7.2f us\n", T, S, Hq, masked, ms * 1e3 / 200);
    CK(hipFree(dq)); CK(hipFree(dk)); CK(hipFree(dv)); CK(hipFree(dout));
    if (dm) CK(hipFree(dm));
}

static void bench_big(int T, int N, int K) {
    /* BENCH_PADX / BENCH_PADW: extra elements per X / W row */
    const char *px = getenv("BENCH_PADX"), *pw = getenv("BENCH_PADW");
    const int ldx = K + (px ? atoi(px) : 0), ldw = K + (pw ? atoi(pw) : 0);
    /* BENCH_EPI=geglu: interleaved gate / up epilogue (bf16 [T][N/2] out) */
    const char *pe = getenv("BENCH_EPI");
    const int geglu = pe && !strcmp(pe, "geglu");
    std::vector<uint16_t> wb((size_t)N * ldw), xb((size_t)T * ldx);
    /* random operands: constant ones draw less power and clock higher than real weights */
    uint32_t st = 12345;
    auto rnd = [&] {
        st = st * 1664525u + 1013904223u;
        return to_bf16(((float)(st >> 8) / 16777216.0f - 0.5f) * 0.1f);
    };
    for (auto &v : wb) v = rnd();
    for (auto &v : xb) v = rnd();
    std::vector<float> y((size_t)T * N, 0.f);
    uint16_t *dw = dev(wb), *dx = dev(xb);
    float *dy = dev(y);
    hipEvent_t a, b;
    CK(hipEventCreate(&a)); CK(hipEventCreate(&b));
    auto run = [&] {
        if (vk_gemm_bf16_ldw(dw, ldw, dx, ldx, dy, geglu ? N / 2 : N, N, K, T, 0.f, NULL,
                             geglu ? VK_EPI_GEGLU_IL16 : VK_EPI_F32, 0))
            fprintf(stderr, "bench: unsupported\n");
    };
    for (int i = 0; i < 3; ++i) run();
    /* BENCH_ITERS: long runs for sampling clocks / power under sustained load */
    const char *pi = getenv("BENCH_ITERS");
    const int iters = pi ? atoi(pi) : 20;
    CK(hipEventRecord(a, 0));
    for (int i = 0; i < iters; ++i) run();
    CK(hipEventRecord(b, 0));
    CK(hipEventSynchronize(b));
    float ms;
    CK(hipEventElapsedTime(&ms, a, b));
    const double us = ms * 1e3 / iters;
    printf("bench gemm_bf16 T=%-5d N=%-5d K=%-5d %8.1f us  %5.1f TFLOP/s  %6.1f GB/s(W)\n", T, N,
           K, us, 2.0 * T * N * K / us * 1e-6, wb.size() * 2.0 / us * 1e-3);
    CK(hipFree(dw)); CK(hipFree(dx)); CK(hipFree(dy));
}

/* vk_flash_attn_kvt must ignore V^T columns >= S: pi05 leaves the previous call's suffix
 * values there, which used to move a few outputs by one fp16 step (S = 555: 3 of 1.1M). */
/*
 * vk_flash_attn_wide at head dim 64 (fp16 q / k / v staging, f32 softmax) vs
 * vk_attn_f32 on the same f32 inputs: GR00T N1.7's ViT shape, heads x batch.
 */
static void test_attn_wide64(int T, int H, int batch) {
    const int D = 64, ld = 3 * H * D;
    std::vector<float> qkv((size_t)batch * T * ld);
    for (auto &a : qkv) a = frand();
    float *dx = dev(qkv);
    std::vector<uint16_t> o((size_t)batch * T * H * D);
    uint16_t *o0 = dev(o), *o1 = dev(o);
    const int64_t zq = (int64_t)T * ld, zo = (int64_t)T * H * D;
    const float sc = 0.125f;
    int rc = vk_attn_f32(dx, ld, dx + H * D, ld, dx + 2 * H * D, ld, o0, H * D, T, T, H, H, D, sc,
                         0, batch, zq, zq, zo, 0);
    rc |= vk_flash_attn_wide(dx, ld, dx + H * D, ld, dx + 2 * H * D, ld, o1, H * D, T, T, H, H, D,
                             sc, batch, zq, zq, zo, 1, NULL, 0, 0);
    CK(hipDeviceSynchronize());
    std::vector<uint16_t> h0(o.size()), h1(o.size());
    CK(hipMemcpy(h0.data(), o0, o.size() * 2, hipMemcpyDeviceToHost));
    CK(hipMemcpy(h1.data(), o1, o.size() * 2, hipMemcpyDeviceToHost));
    double md = 0, mx = 0;
    for (size_t i = 0; i < o.size(); ++i) {
        md = std::max(md, (double)fabsf(from_bf16(h0[i]) - from_bf16(h1[i])));
        mx = std::max(mx, (double)fabsf(from_bf16(h0[i])));
    }
    char what[64];
    snprintf(what, sizeof what, "attn_wide D=64 T=%d H=%d x%d vs f32%s", T, H, batch,
             rc ? " (unsupported)" : "");
    report(what, rc ? 1.0 : md / mx, 2e-2);
    CK(hipFree(dx)); CK(hipFree(o0)); CK(hipFree(o1));
}

static void test_attn_kvt_tail(int R, int S, int og) {
    const int D = 256, vt_ld = (S + 63) / 64 * 64 + 64;
    std::vector<uint16_t> q16((size_t)R * D), k16((size_t)S * D), vt((size_t)D * vt_ld, 0);
    auto h16 = [](float f) { __half h = __float2half_rn(f); return *reinterpret_cast<uint16_t *>(&h); };
    for (auto &a : q16) a = h16(frand());
    for (auto &a : k16) a = h16(frand());
    for (int d = 0; d < D; ++d)
        for (int j = 0; j < S; ++j) vt[(size_t)d * vt_ld + j] = h16(frand());
    std::vector<uint16_t> vt_stale = vt;
    for (int d = 0; d < D; ++d)
        for (int j = S; j < vt_ld; ++j) vt_stale[(size_t)d * vt_ld + j] = h16(5.f * frand());
    std::vector<float> ws((size_t)64 * R * 258);
    uint16_t *dq = dev(q16), *dk = dev(k16), *dv = dev(vt), *dvs = dev(vt_stale);
    uint16_t *o0 = dev(std::vector<uint16_t>((size_t)R * D)), *o1 = dev(std::vector<uint16_t>((size_t)R * D));
    float *dws = dev(ws);
    int rc = vk_flash_attn_kvt(dq, D, dk, D, dv, vt_ld, o0, D * og, R, S, 1.0f / 16.0f, og, dws, ws.size(), 0);
    rc |= vk_flash_attn_kvt(dq, D, dk, D, dvs, vt_ld, o1, D * og, R, S, 1.0f / 16.0f, og, dws, ws.size(), 0);
    CK(hipDeviceSynchronize());
    char what[64];
    snprintf(what, sizeof what, "attn_kvt S=%d stale V^T tail == zero tail", S);
    report_bitwise(what, ndiff_dev(o0, o1, (size_t)R * D), rc);
    for (void *p : {(void *)dq, (void *)dk, (void *)dv, (void *)dvs, (void *)o0, (void *)o1, (void *)dws})
        CK(hipFree(p));
}

/* vk_px_to_chw: u8 views as vk_rgb_to_chw, float views as vla.cpp's (x - 0.5f) / 0.5f,
 * and a float view of u8 / 255.0f as its u8 view. */
static void test_px_to_chw(int side) {
    const size_t n = (size_t)side * side * 3, px = (size_t)side * side;
    std::vector<uint8_t> u8(n);
    std::vector<float> f(n), f255(n), want(n), h(n);
    for (size_t i = 0; i < n; ++i) {
        u8[i] = (uint8_t)((frand() + 1.f) * 127.9f);
        f[i] = (frand() + 1.f) * 0.5f;
        f255[i] = (float)u8[i] / 255.0f;
    }
    for (size_t c = 0; c < 3; ++c)
        for (size_t p = 0; p < px; ++p)
            want[c * px + p] = (f[p * 3 + c] - 0.5f) / 0.5f;
    uint8_t *du = dev(u8);
    float *df = dev(f), *df255 = dev(f255), *dwant = dev(want);
    int *d1 = dev(std::vector<int>{1}), *d0 = dev(std::vector<int>{0});
    float *ref = dev(std::vector<float>(n)), *out = dev(std::vector<float>(n));
    char what[64];
    vk_rgb_to_chw(du, ref, side, 0);
    vk_px_to_chw(du, df, d0, out, side, 0);
    CK(hipDeviceSynchronize());
    snprintf(what, sizeof what, "px_to_chw %d u8 == rgb_to_chw", side);
    report_bitwise(what, ndiff_dev(out, ref, n), 0);
    vk_px_to_chw(du, df255, d1, out, side, 0);
    CK(hipDeviceSynchronize());
    snprintf(what, sizeof what, "px_to_chw %d f32 u8/255 == u8", side);
    report_bitwise(what, ndiff_dev(out, ref, n), 0);
    vk_px_to_chw(du, df, d1, out, side, 0);
    CK(hipDeviceSynchronize());
    snprintf(what, sizeof what, "px_to_chw %d f32 == (x - 0.5f) / 0.5f", side);
    report_bitwise(what, ndiff_dev(out, dwant, n), 0);
    for (void *p : {(void *)du, (void *)df, (void *)df255, (void *)dwant, (void *)d1, (void *)d0,
                    (void *)ref, (void *)out})
        CK(hipFree(p));
}

/* vk_attn_small_f32 (TurboVLA) against exact softmax attention in double. */
static void test_attn_small(int T, int S, int H, int hd, int masked, int mask_ld0) {
    const int w = H * hd;
    std::vector<float> q((size_t)T * w), k((size_t)S * w), v(k.size()), out(q.size());
    std::vector<float> mask(masked ? (size_t)(mask_ld0 ? 1 : T) * S : 1, 0.f);
    for (auto &x : q) x = frand();
    for (auto &x : k) x = frand();
    for (auto &x : v) x = frand();
    if (masked)
        for (size_t i = 0; i < mask.size(); ++i)
            mask[i] = (i % S) % 3 == 1 ? -INFINITY : 0.f;
    float *dq = dev(q), *dk = dev(k), *dv = dev(v), *dm = dev(mask), *dout = dev(out), *dws;
    CK(hipMalloc(&dws, (size_t)H * T * S * 4));
    const float scale = 1.0f / sqrtf((float)hd);
    const int rc = vk_attn_small_f32(dq, w, dk, w, dv, w, masked ? dm : NULL, mask_ld0 ? 0 : S,
                                     dout, w, T, S, H, hd, scale, dws, (size_t)H * T * S, 0);
    CK(hipDeviceSynchronize());
    CK(hipMemcpy(out.data(), dout, out.size() * 4, hipMemcpyDeviceToHost));
    double mr = 0, scl = 0;
    std::vector<double> p(S);
    for (int t = 0; t < T; ++t)
        for (int h = 0; h < H; ++h) {
            double mx = -INFINITY, sum = 0;
            for (int j = 0; j < S; ++j) {
                double d = 0;
                for (int e = 0; e < hd; ++e)
                    d += (double)q[(size_t)t * w + h * hd + e] * k[(size_t)j * w + h * hd + e];
                p[j] = d * scale + (masked ? mask[(size_t)(mask_ld0 ? 0 : t) * S + j] : 0.f);
                mx = fmax(mx, p[j]);
            }
            for (int j = 0; j < S; ++j)
                sum += (p[j] = exp(p[j] - mx));
            for (int e = 0; e < hd; ++e) {
                double o = 0;
                for (int j = 0; j < S; ++j)
                    o += p[j] / sum * v[(size_t)j * w + h * hd + e];
                scl = fmax(scl, fabs(o));
                mr = fmax(mr, fabs(o - out[(size_t)t * w + h * hd + e]));
            }
        }
    char what[96];
    snprintf(what, sizeof what, "attn_small T=%d S=%d H=%d hd=%d%s", T, S, H, hd,
             masked ? (mask_ld0 ? " keymask" : " mask") : "");
    report(what, rc ? 1.0 : mr / scl, 1e-5);
    for (void *x : {(void *)dq, (void *)dk, (void *)dv, (void *)dm, (void *)dout, (void *)dws})
        CK(hipFree(x));
}

/* vk_gemm_f32_t64 sums each output as vk_gemm_f32 does: the same bits. */
static void test_f32_t64(int T, int N, int K) {
    std::vector<float> w((size_t)N * K), x((size_t)T * K), y((size_t)T * N);
    for (auto &e : w) e = frand();
    for (auto &e : x) e = frand();
    float *dw = dev(w), *dx = dev(x), *a = dev(y), *b = dev(y);
    vk_gemm_f32(dw, dx, K, a, N, N, K, T, 0.f, 0);
    const int rc = vk_gemm_f32_t64(dw, dx, K, b, N, N, K, T, 0.f, 0);
    CK(hipDeviceSynchronize());
    char what[64];
    snprintf(what, sizeof what, "gemm_f32_t64 T=%d N=%d K=%d == gemm_f32", T, N, K);
    report_bitwise(what, ndiff_dev(a, b, y.size()), rc);
    for (void *e : {(void *)dw, (void *)dx, (void *)a, (void *)b})
        CK(hipFree(e));
}

int main(int argc, char **argv) {
    if (argc > 1 && !strcmp(argv[1], "--bench-bw")) {
        bench_read_bw();
        return 0;
    }
    if (argc > 4 && !strcmp(argv[1], "--bench-packed")) {
        g_packed = 1;
        bench_gemm(atoi(argv[2]), atoi(argv[3]), atoi(argv[4]));
        return 0;
    }
    if (argc > 4 && !strcmp(argv[1], "--bench-f32rows")) {
        bench_f32rows(atoi(argv[2]), atoi(argv[3]), atoi(argv[4]));
        return 0;
    }
    if (argc > 8 && !strcmp(argv[1], "--bench-attn-f32")) {
        /* T S Hq Hkv head_dim causal batch */
        const int T = atoi(argv[2]), S = atoi(argv[3]), Hq = atoi(argv[4]), Hkv = atoi(argv[5]);
        const int hd = atoi(argv[6]), causal = atoi(argv[7]), batch = atoi(argv[8]);
        std::vector<float> q((size_t)batch * T * Hq * hd), k((size_t)batch * S * Hkv * hd);
        for (auto &x : q) x = frand();
        for (auto &x : k) x = frand();
        std::vector<uint16_t> o(q.size());
        float *dq = dev(q), *dk = dev(k), *dv = dev(k);
        uint16_t *dout = dev(o);
        auto run = [&] {
            vk_attn_f32(dq, Hq * hd, dk, Hkv * hd, dv, Hkv * hd, dout, Hq * hd, T, S, Hq, Hkv, hd,
                        0.125f, causal, batch, (int64_t)T * Hq * hd, (int64_t)S * Hkv * hd,
                        (int64_t)T * Hq * hd, 0);
        };
        for (int i = 0; i < 5; ++i) run();
        hipEvent_t a, b;
        CK(hipEventCreate(&a)); CK(hipEventCreate(&b));
        CK(hipEventRecord(a, 0));
        for (int i = 0; i < 50; ++i) run();
        CK(hipEventRecord(b, 0));
        CK(hipEventSynchronize(b));
        float ms;
        CK(hipEventElapsedTime(&ms, a, b));
        printf("bench attn_f32 T=%d S=%d H=%d/%d hd=%d causal=%d x%d %8.1f us\n", T, S, Hq, Hkv, hd,
               causal, batch, ms * 1e3 / 50);
        return 0;
    }
    if (argc > 4 && !strcmp(argv[1], "--bench-wq")) {
        bench_wq(atoi(argv[2]), atoi(argv[3]), atoi(argv[4]));
        return 0;
    }
    if (argc > 1 && !strcmp(argv[1], "--bench-smol-prefix")) {
        /* SmolVLA prefix LM per 128-row chunk: qkv, o, gate|up, down (T = 113 at 1 camera) */
        for (int T : { 113, 128 }) {
            bench_wq(T, 1600, 960);
            bench_wq(T, 960, 960);
            bench_wq(T, 5120, 960);
            bench_wq(T, 960, 2560);
        }
        return 0;
    }
    if (argc > 1 && !strcmp(argv[1], "--bench-i8-smol")) {
        /* SmolVLA expert: self qkv, cross q, o, gate|up, down at T = chunk */
        bench_wq(50, 1600, 480);
        bench_wq(50, 960, 480);
        bench_wq(50, 480, 960);
        bench_wq(50, 2560, 480);
        bench_wq(50, 480, 1280);
        return 0;
    }
    if (argc > 1 && !strcmp(argv[1], "--bench-i8")) {
        /* pi05 expert: qkv, o, gate|up, down at T = chunk */
        bench_wq(50, 2560, 1024);
        bench_wq(50, 1024, 2048);
        bench_wq(50, 8192, 1024);
        bench_wq(50, 1024, 4096);
        return 0;
    }
    if (argc > 1 && !strcmp(argv[1], "--bench-attn-wide")) {
        bench_attn_wide(400, 612, 256, 8);  /* pi05 denoise: 50 x 8 heads over prefix + chunk */
        bench_attn_wide(4496, 562, 256, 8); /* pi05 prefix: 562 x 8 heads */
        test_attn_kvt(400, 612, 8, 1);
        test_attn_kvt(4496, 562, 8, 1);
        return 0;
    }
    if (argc > 1 && !strcmp(argv[1], "--bench-attn-kv16")) {
        const int ss[] = { 113, 163, 177, 227, 241, 291 };
        for (int S : ss) bench_attn_kv16(50, S, 15, 5, 1);
        bench_attn_kv16(50, 291, 15, 5, 0);
        bench_attn_kv16(7, 5, 15, 5, 0);
        bench_attn_kv16(113, 113, 15, 5, 1);
        return 0;
    }
    if (argc > 4 && !strcmp(argv[1], "--bench-shape")) {
        bench_big(atoi(argv[2]), atoi(argv[3]), atoi(argv[4]));
        return 0;
    }
    if (argc > 1 && !strcmp(argv[1], "--bench-pi05")) {
        /* prefix (2 views, 50 tokens), vision (2 views), expert chunk */
        bench_big(562, 2048, 2048);
        bench_big(562, 256, 2048);
        bench_big(562, 16384, 2048);
        bench_big(562, 2048, 16384);
        bench_big(512, 3456, 1152);
        bench_big(512, 1152, 1152);
        bench_big(512, 4304, 1152);
        bench_big(512, 1152, 4304);
        bench_big(50, 2048, 1024);
        bench_big(50, 1024, 2048);
        bench_big(50, 4096, 1024);
        bench_big(50, 1024, 4096);
        return 0;
    }
    if (argc > 1 && !strcmp(argv[1], "--bench-big")) {
        bench_big(1024, 2304, 768);
        bench_big(1024, 768, 768);
        bench_big(1024, 3072, 768);
        bench_big(1024, 768, 3072);
        bench_big(2048, 2304, 768);
        bench_big(2048, 768, 768);
        bench_big(2048, 3072, 768);
        bench_big(2048, 768, 3072);
        bench_big(113, 1600, 960);
        bench_big(113, 960, 960);
        bench_big(113, 5120, 960);
        bench_big(113, 960, 2560);
        bench_big(64, 960, 12288);
        bench_big(128, 960, 12288);
        return 0;
    }
    if (argc > 1 && !strcmp(argv[1], "--bench")) {
        g_packed = !(argc > 2 && !strcmp(argv[2], "--unpacked"));
        bench_gemm(50, 1600, 480);
        bench_gemm(50, 960, 480);
        bench_gemm(50, 480, 960);
        bench_gemm(50, 2560, 480);
        bench_gemm(50, 480, 1280);
        bench_gemm(113, 1600, 960);
        bench_gemm(113, 960, 960);
        bench_gemm(113, 5120, 960);
        bench_gemm(113, 960, 2560);
        bench_gemm(177, 5120, 960);
        bench_gemm(64, 960, 12288);
        return 0;
    }
    /* denoise, prefix (1 and 2 views), vision, odd shapes */
    test_gemm(50, 1600, 480, 480, 0.f, 0);
    test_gemm(50, 480, 1280, 1280, 1.f, 0);
    test_gemm(50, 32, 480, 480, 0.f, 0);
    test_gemm(113, 5120, 960, 960, 0.f, 0);
    test_gemm(177, 960, 2560, 2560, 1.f, 0);
    test_gemm(1024, 2304, 768, 768, 0.f, 0);
    test_gemm(2048, 768, 3072, 3072, 1.f, 0);
    test_gemm(128, 960, 12288, 12288, 0.f, 0);
    test_gemm(512, 1024, 4096, 4096, 1.f, 0);
    test_gemm(148, 2048, 2048, 2048, 0.f, 0); /* power-of-two K: rotated k start */
    test_gemm(37, 48, 64, 96, 1.f, 0);
    test_gemm(50, 1600, 480, 480, 0.f, 2);
    test_gemm(50, 480, 1280, 1280, 1.f, 2);
    test_gemm(50, 480, 960, 960, 1.f, 2);
    test_gemm(50, 32, 480, 960, 0.f, 2);
    test_gemm(7, 48, 64, 96, 1.f, 2);
    test_gemm(64, 2560, 480, 480, 0.f, 2);
    test_gemm(113, 5120, 960, 960, 0.f, 2);
    test_gemm(113, 960, 2560, 2560, 1.f, 2);
    test_gemm(177, 1600, 960, 960, 0.f, 2);
    test_gemm(128, 960, 12288, 12288, 0.f, 2);
    test_gemm(65, 48, 64, 64, 1.f, 2);
    test_gemm(148, 2048, 2048, 2048, 0.f, 3); /* mid: GR00T LM o (K split) */
    test_gemm(148, 2048, 6144, 6144, 1.f, 3); /* LM down */
    test_gemm(128, 3072, 2048, 2048, 0.f, 3); /* cross K / V over 128 image rows */
    test_gemm(100, 10240, 256, 256, 1.f, 3);  /* no K split */
    test_gemm(192, 1024, 1024, 1024, 0.f, 3);
    test_gemm(226, 4096, 2048, 2048, 0.f, 3); /* VLA-JEPA LM qkv: two 128-row blocks */
    test_gemm(65, 1024, 512, 512, 0.f, 3);
    test_gemm(130, 12288, 256, 256, 1.f, 3); /* 64 k per chunk */
    test_gemm(512, 3072, 1024, 1024, 0.f, 4); /* wide: GR00T ViT qkv, 64 x 64 waves */
    test_gemm(512, 1024, 4096, 4096, 1.f, 4); /* fc2, 32 x 32 */
    test_gemm(256, 4096, 1024, 1024, 0.f, 4); /* fc1 on one view, 64 x 32 */
    test_gemm(530, 2560, 64, 64, 1.f, 4);     /* one chunk, partial row block */
    test_gemm(300, 2304, 128, 192, 0.f, 4);
    test_gemm(77, 384, 192, 256, 1.f, 4);
    test_gemm(1024, 768, 3072, 3072, 1.f, 4); /* SmolVLA ViT fc2 */
    test_gemm_i8(50, 2560, 1024, 0.f);
    test_gemm_i8(50, 1024, 4096, 1.f);
    test_gemm_i8(7, 48, 64, 0.f);
    test_gemm_i8(50, 48, 96, 1.f);
    test_gemm_i8(113, 960, 2560, 0.f);
    test_gemm_i8(262, 3072, 1024, 0.f, 1); /* X-VLA's DiT */
    test_gemm_i8(262, 1024, 4096, 1.f, 1);
    for (int i8 = 0; i8 < 2; ++i8) {
        test_swiglu(50, 1280, 480, i8); /* SmolVLA expert gate / up */
        test_swiglu(7, 64, 64, i8);
        test_rope_fused(50, 15, 5, 480, i8); /* self-attention qkv */
        test_rope_fused(50, 15, 0, 480, i8); /* cross-attention q */
        test_rope_fused(9, 3, 1, 64, i8);
        test_geglu(50, 4096, 1024, i8);         /* pi0.5 expert gate / up */
        test_geglu(9, 64, 64, i8);
        test_rope_tab(50, 8, 1, 256, 1024, i8); /* pi0.5 expert qkv */
        test_rope_tab(9, 2, 2, 64, 64, i8);
        test_packed_rows(41, 1536, 6144, i8); /* GR00T N1.7 DiT down */
        test_packed_rows(40, 768, 3072, i8);  /* VLA-JEPA DiT down */
        test_packed_rows(48, 2560, 1024, i8);
        test_packed_ex(41, 1536, 1536, i8); /* GR00T DiT o / ff0 */
        test_packed_ex(128, 3072, 2048, i8); /* cross K / V over the image rows */
        test_packed_ex(148, 2048, 2048, i8); /* LM / VL self-attention at 148 tokens */
    }
    test_mid_ex(148, 2048, 2048);
    test_mid_ex(148, 10240, 512);
    test_mid_ex(80, 1024, 384);
    test_mid_ex(148, 2048, 8192);
    test_mid_ex(226, 2048, 2048); /* two row blocks */
    test_mid_rows(226, 4096, 2048); /* VLA-JEPA LM qkv */
    test_mid_rows(240, 2048, 6144); /* down */
    test_mid_rows(257, 6144, 2560); /* XR1 LM qkv: three row blocks */
    test_mid_rows(300, 2560, 4096); /* o */
    test_mid_rows(330, 6144, 2560); /* 11 fragments a block */
    test_mid_rows(384, 2560, 9728); /* down, 64-k chunks below 256 rows */
    test_mid_rows(260, 19456, 2560); /* gate|up */
    test_mid_cols(226, 2048);       /* VLA-JEPA LM qkv in two calls */
    test_mid_cols(256, 1536);       /* no K rotation (K not a power of two), last row block full */
    test_grp(148, 4096, 2048, 0);  /* GR00T LM qkv, K rotation */
    test_grp(148, 2048, 2048, 0);  /* o */
    test_grp(148, 12288, 2048, 0); /* gate|up, 64-column chunks */
    test_grp(148, 2048, 6144, 0);  /* down, no rotation */
    test_grp(148, 2048, 8192, 0);  /* VL ff2, 64-column chunks */
    test_grp(82, 2048, 2048, 0);   /* one view */
    test_grp(192, 2048, 2048, 0);  /* 12 row fragments */
    test_grp(226, 12288, 2048, 0); /* VLA-JEPA gate|up: two row blocks, 32-k chunks */
    test_grp(226, 2048, 6144, 0);  /* down */
    test_grp(128, 3072, 2048, 0);  /* DiT cross K / V over the image rows */
    test_grp(11, 2048, 2048, 0);   /* short prompt: the packed kernel */
    test_grp(64, 4096, 2048, 0);
    test_grp(100, 1600, 960, 1);   /* packed kernel, 2 column tiles per block */
    test_grp(160, 2048, 2048, 1);  /* packed kernel, 192-row path */
    test_f32q(40, 1536, 3072, 3072, 1536); /* GR00T N1.7 action encoder W2 */
    test_f32q(40, 1536, 1536, 1536, 1536); /* W3 */
    test_f32q(40, 1024, 1024, 1024, 1024); /* action decoder l1 */
    test_f32q(40, 132, 1024, 1024, 132);   /* l2 (Euler into the actions) */
    test_f32q(1, 1536, 1024, 1024, 1536);  /* state encoder: one row a block */
    test_f32q(7, 768, 1536, 1536, 768);    /* VLA-JEPA's 7 actions */
    test_f32q(41, 100, 300, 320, 112);     /* K tail, strided X and Y */
    test_wide_rope(512, 3072, 1024);       /* GR00T N1.7 ViT qkv, 2 views */
    test_wide_rope(768, 3072, 1024);       /* 3 views */
    test_wide_rope(600, 2304, 768);        /* partial row block, other widths */
    test_packed_mid_eq(113, 1600, 960, 0.f); /* SmolVLA prefix qkv, 1 camera */
    test_packed_mid_eq(128, 960, 960, 1.f);  /* o */
    test_packed_mid_eq(128, 5120, 960, 0.f); /* gate|up (2 column tiles per packed block) */
    test_packed_mid_eq(113, 960, 2560, 1.f); /* down */
    test_packed_mid_eq(177, 1024, 640, 1.f); /* the packed kernel's 192-row path */
    test_packed_mid_eq(65, 4096, 1280, 0.f);
    test_packed_mid_eq(100, 2048, 1024, 1.f); /* a 4-tile weight ring (K / 64 = 16) */
    test_wide_ex(512, 1024, 1024, 0);
    test_wide_ex(200, 4096, 1024, 0);
    test_wide_ex(520, 3072, 256, 0);
    test_wide_ex(2048, 2304, 768, 1); /* SmolVLA ViT qkv, two views */
    test_wide_ex(1024, 768, 3072, 1); /* fc2 */
    test_wide_ex(300, 3072, 1024, 1);
    test_wide_ex(512, 4352, 1152, 1); /* pi0.5 ViT fc1, N padded 4304 -> 4352 */
    test_wide_ex(768, 1152, 4352, 1); /* pi0.5 fc2 (K padded), three views */
    test_attn_f32(256, 256, 16, 16, 64, 0, 2); /* GR00T vision, 2 views */
    test_attn_f32(148, 148, 16, 8, 128, 1, 1); /* LM */
    test_attn_f32(148, 148, 32, 32, 64, 0, 1); /* VL self-attention */
    test_attn_f32(41, 41, 32, 32, 48, 0, 1);   /* DiT self / cross */
    test_attn_f32(41, 20, 32, 32, 48, 0, 1);
    test_attn_f32(41, 128, 32, 32, 48, 0, 1);
    test_attn_map(148, 148, 16, 8, 128, 1, 1); /* GR00T N1.7 LM */
    test_attn_map(226, 226, 16, 8, 128, 1, 1); /* VLA-JEPA LM */
    test_attn_map(73, 73, 16, 8, 128, 1, 1);   /* GEAR-SONIC, one view */
    test_attn_map(148, 148, 32, 32, 64, 0, 1); /* VL self-attention */
    test_attn_map(41, 41, 32, 32, 48, 0, 1);   /* DiT self / cross */
    test_attn_map(41, 20, 32, 32, 48, 0, 1);
    test_attn_map(41, 128, 32, 32, 48, 0, 1);
    test_attn_map(40, 32, 12, 12, 64, 0, 1);   /* VLA-JEPA DiT cross */
    test_attn_map(256, 256, 16, 16, 64, 0, 2); /* vision, forced */
    test_attn_map(37, 37, 4, 2, 64, 1, 3);     /* partial tiles, GQA, batch copies */
    test_gemm(50, 480, 960, 960, 0.f, 1);
    test_gemm(1024, 768, 768, 768, 0.f, 1);
    test_gemm(113, 320, 320, 320, 0.f, 1);
    test_gemm(1, 960, 32, 32, 0.f, 1);
    test_gemm(50, 32, 480, 480, 1.f, 1);
    test_gemm(177, 320, 320, 320, 0.f, 1);
    test_gemm(50, 480, 32, 32, 0.f, 1);
    test_gemm_epi(1024, 2304, 768, VK_EPI_F16, 0.f);
    test_gemm_epi(1024, 768, 768, VK_EPI_F32, 1.f);
    test_gemm_epi(1024, 3072, 768, VK_EPI_GELU_BF16, 0.f);
    test_gemm_epi(2048, 768, 3072, VK_EPI_F32, 1.f);
    test_gemm_epi(200, 96, 64, VK_EPI_F32, 0.f);

    test_attn(1024, 1024, 12, 12, 0, 0);
    test_attn(1024, 1024, 12, 12, 0, 2);
    test_attn(48, 100, 3, 3, 0, 2);
    test_attn(50, 163, 15, 5, 1, 0);
    test_attn(50, 163, 15, 5, 1, 1);
    test_attn(113, 113, 15, 5, 1, 1);
    test_attn(50, 113, 15, 5, 0, 1);
    test_attn(7, 5, 15, 5, 0, 1);
    test_attn_kvt(400, 612, 8, 0);
    test_attn_kvt(37, 70, 1, 0);
    test_attn_kvt(4496, 562, 8, 0); /* pi05 prefix: the one-wave-per-16-rows kernel */
    test_attn_wide64(256, 16, 2);   /* VLA-JEPA's ViT, 2 views */
    test_attn_kvt_tail(4440, 555, 8); /* pi05 prefix, 43 prompt tokens */
    test_attn_kvt_tail(400, 605, 8);  /* pi05 denoise over that prefix (split S) */
    test_px_to_chw(224);
    test_px_to_chw(512);
    test_attn_small(512, 21, 4, 256, 1, 1); /* TurboVLA fusion: vision queries */
    test_attn_small(21, 512, 4, 256, 0, 0); /* language queries */
    test_attn_small(21, 21, 12, 64, 1, 0);  /* BERT, sub-sentence mask */
    test_attn_small(12, 535, 8, 32, 0, 0);  /* ACT decoder cross-attention */
    test_f32_t64(512, 256, 1024);
    test_f32_t64(535, 512, 256);

    printf("%s (%d failing)\n", fails ? "FAIL" : "PASS", fails);
    return fails ? 1 : 0;
}
