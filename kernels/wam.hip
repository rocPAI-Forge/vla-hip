/* LingBot-VA device kernels (see wam.h). bf16 rounding follows the upstream
 * PyTorch bf16 model: a rounding wherever a tensor is materialised in bf16,
 * f32 in between. */
#include <hip/hip_runtime.h>
#include <hipblas/hipblas.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>

#include "wam.h"

#define BS 256
#define DH 128

__device__ __forceinline__ float bfv(uint16_t x) { return __uint_as_float(((uint32_t)x) << 16); }

__device__ __forceinline__ uint16_t fbv(float f) {
    uint32_t u = __float_as_uint(f);
    if ((u & 0x7fffffffu) > 0x7f800000u) return (uint16_t)((u >> 16) | 0x40u);
    u += 0x7fffu + ((u >> 16) & 1u);
    return (uint16_t)(u >> 16);
}

/* double -> bf16 with one rounding (to nearest even), as torch's complex128 -> bf16 cast. */
__device__ __forceinline__ uint16_t fbv_d(double v) {
    unsigned long long u = (unsigned long long)__double_as_longlong(v);
    u += 0xFFFFFFFFFFFull + ((u >> 45) & 1ull);
    u &= ~0x1FFFFFFFFFFFull;
    return (uint16_t)(__float_as_uint((float)__longlong_as_double((long long)u)) >> 16);
}

template <int N>
__device__ __forceinline__ float block_sum(float v, float *red) {
    red[threadIdx.x] = v;
    __syncthreads();
    for (int o = N / 2; o > 0; o >>= 1) {
        if ((int)threadIdx.x < o) red[threadIdx.x] += red[threadIdx.x + o];
        __syncthreads();
    }
    float r = red[0];
    __syncthreads();
    return r;
}

/* Mean and reciprocal std of one row (two passes, f32). */
__device__ __forceinline__ void row_stats(const uint16_t *xr, int D, float eps, float *red,
                                          float *mean_out, float *rstd_out) {
    float s = 0.f;
    for (int c = threadIdx.x; c < D; c += BS) s += bfv(xr[c]);
    float mean = block_sum<BS>(s, red) / (float)D;
    float v = 0.f;
    for (int c = threadIdx.x; c < D; c += BS) {
        float d = bfv(xr[c]) - mean;
        v += d * d;
    }
    float var = block_sum<BS>(v, red) / (float)D;
    *mean_out = mean;
    *rstd_out = 1.0f / sqrtf(var + eps);
}

__global__ void k_ln_adaln(const uint16_t *x, uint16_t *out, const uint16_t *sst,
                           const uint16_t *tp, int N, int tpf, int ia, int ib, int D) {
    __shared__ float red[BS];
    int row = blockIdx.x;
    int f = (row % N) / tpf;
    const uint16_t *xr = x + (size_t)row * D;
    float mean, rstd;
    row_stats(xr, D, 1e-6f, red, &mean, &rstd);
    const uint16_t *ta = tp + ((size_t)f * 6 + ia) * D;
    const uint16_t *tb = tp + ((size_t)f * 6 + ib) * D;
    for (int c = threadIdx.x; c < D; c += BS) {
        float sa = bfv(sst[(size_t)ia * D + c]) + bfv(ta[c]);
        float sb = bfv(sst[(size_t)ib * D + c]) + bfv(tb[c]);
        float y = (bfv(xr[c]) - mean) * rstd;
        out[(size_t)row * D + c] = fbv(y * (1.0f + sa) + sb);
    }
}

__global__ void k_ln_affine(const uint16_t *x, uint16_t *out, const uint16_t *w,
                            const uint16_t *b, int D) {
    __shared__ float red[BS];
    int row = blockIdx.x;
    const uint16_t *xr = x + (size_t)row * D;
    float mean, rstd;
    row_stats(xr, D, 1e-6f, red, &mean, &rstd);
    for (int c = threadIdx.x; c < D; c += BS) {
        float y = (bfv(xr[c]) - mean) * rstd;
        out[(size_t)row * D + c] = fbv(y * bfv(w[c]) + bfv(b[c]));
    }
}

__global__ void k_ln_final(const uint16_t *x, uint16_t *out, const uint16_t *sst_out,
                           const uint16_t *temb, int N, int tpf, int D) {
    __shared__ float red[BS];
    int row = blockIdx.x;
    int f = (row % N) / tpf;
    const uint16_t *xr = x + (size_t)row * D;
    float mean, rstd;
    row_stats(xr, D, 1e-6f, red, &mean, &rstd);
    const uint16_t *te = temb + (size_t)f * D;
    /* The head adds the bf16 table to the bf16 temb (no f32 promotion), so both sums and the
     * 1 + scale are rounded to bf16. */
    for (int c = threadIdx.x; c < D; c += BS) {
        float shift = bfv(fbv(bfv(sst_out[c]) + bfv(te[c])));
        float scale = bfv(fbv(bfv(sst_out[D + c]) + bfv(te[c])));
        scale = bfv(fbv(1.0f + scale));
        float y = (bfv(xr[c]) - mean) * rstd;
        out[(size_t)row * D + c] = fbv(y * scale + shift);
    }
}

__global__ void k_rmsnorm(const uint16_t *x, uint16_t *out, const uint16_t *w, int D, float eps) {
    __shared__ float red[BS];
    int row = blockIdx.x;
    const uint16_t *xr = x + (size_t)row * D;
    /* torch 2.5's rms_norm on bf16 runs every op in bf16: x^2, mean, + eps, rsqrt, * x, * w */
    float s = 0.f;
    for (int c = threadIdx.x; c < D; c += BS) {
        float v = bfv(xr[c]);
        s += bfv(fbv(v * v));
    }
    float mean = bfv(fbv(block_sum<BS>(s, red) / (float)D));
    float r = bfv(fbv(1.0f / sqrtf(bfv(fbv(mean + eps)))));
    for (int c = threadIdx.x; c < D; c += BS) {
        float t = bfv(fbv(bfv(xr[c]) * r));
        out[(size_t)row * D + c] = fbv(t * bfv(w[c]));
    }
}

__global__ void k_rope(uint16_t *x, const float *cos_tab, const float *sin_tab, int N, int D,
                       int dh, int R) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x; /* (row, pair) */
    int half = dh / 2;
    int pairs = D / 2;
    if (idx >= R * pairs) return;
    int row = idx / pairs;
    int p = idx % pairs;
    int pq = p % half;
    int tok = row % N;
    float c = cos_tab[(size_t)tok * half + pq];
    float s = sin_tab[(size_t)tok * half + pq];
    uint16_t *xp = x + (size_t)row * D + 2 * p;
    double x0 = bfv(xp[0]), x1 = bfv(xp[1]); /* upstream rotates in complex128 */
    xp[0] = fbv_d(x0 * (double)c - x1 * (double)s);
    xp[1] = fbv_d(x0 * (double)s + x1 * (double)c);
}

__global__ void k_residual_gate(uint16_t *h, const uint16_t *a, const uint16_t *sst,
                                const uint16_t *tp, int N, int tpf, int idx, int D) {
    int row = blockIdx.x;
    int f = (row % N) / tpf;
    const uint16_t *tt = tp + ((size_t)f * 6 + idx) * D;
    for (int c = threadIdx.x; c < D; c += BS) {
        float m = bfv(sst[(size_t)idx * D + c]) + bfv(tt[c]);
        size_t i = (size_t)row * D + c;
        h[i] = fbv(bfv(h[i]) + bfv(a[i]) * m);
    }
}

__global__ void k_residual_add(uint16_t *h, const uint16_t *a, int n) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n) h[i] = fbv(bfv(h[i]) + bfv(a[i]));
}

/* out[r][c] = bf16(acc[r][c] + bias[c]), then act: 0 none, 1 gelu-tanh, 2 silu (each
 * rounded to bf16 as the upstream module materialises it). */
__global__ void k_bias_act2(const float *acc, const uint16_t *bias, uint16_t *out, int rows,
                            int cols, int act) {
    size_t i = (size_t)blockIdx.x * blockDim.x + threadIdx.x;
    size_t n = (size_t)rows * cols;
    if (i >= n) return;
    int c = (int)(i % cols);
    float v = bfv(fbv(acc[i] + bfv(bias[c])));
    if (act == 1) {
        float u = v + 0.044715f * v * v * v;
        v = 0.5f * v * (1.0f + tanhf(0.7978845608028654f * u));
        v = bfv(fbv(v));
    } else if (act == 2) {
        v = v / (1.0f + expf(-v));
        v = bfv(fbv(v));
    }
    out[i] = fbv(v);
}

__global__ void k_silu(const uint16_t *in, uint16_t *out, int n) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= n) return;
    float v = bfv(in[i]);
    out[i] = fbv(v / (1.0f + expf(-v)));
}

__global__ void k_scatter_rows(const uint16_t *src, uint16_t *pool, const int *slots, int N,
                               int cap, int D) {
    int b = blockIdx.y;
    int i = blockIdx.x;
    const uint16_t *s = src + ((size_t)b * N + i) * D;
    uint16_t *d = pool + ((size_t)b * cap + slots[i]) * D;
    for (int c = threadIdx.x; c < D; c += BS) d[c] = s[c];
}

__global__ void k_gather_rows(const uint16_t *pool, const int *valid, uint16_t *dst, int L,
                              int cap, int D) {
    int b = blockIdx.y;
    int j = blockIdx.x;
    const uint16_t *s = pool + ((size_t)b * cap + valid[j]) * D;
    uint16_t *d = dst + ((size_t)b * L + j) * D;
    for (int c = threadIdx.x; c < D; c += BS) d[c] = s[c];
}

/* PyTorch's CPU flash attention (the upstream SDPA) on one score row: keys in blocks of
 * WAM_KVB with a running max m_j; the block's exp(s * scale - m_j) rounded to bf16 for the
 * P V GEMM, its f32 sum and m_j kept in stat ([H N][WAM_MAXB] each, max then sum). */
__global__ void k_softmax_flash(const float *S, uint16_t *P, float *stat_m, float *stat_s, int L,
                                float scale) {
    __shared__ float red[BS];
    size_t row = blockIdx.x; /* (h, n) */
    const float *sr = S + row * L;
    uint16_t *pr = P + row * L;
    float m_prev = -INFINITY;
    int nb = (L + WAM_KVB - 1) / WAM_KVB;
    for (int j = 0; j < nb; j++) {
        int lo = j * WAM_KVB, hi = min(L, lo + WAM_KVB);
        float m = -INFINITY;
        for (int l = lo + threadIdx.x; l < hi; l += BS) m = fmaxf(m, sr[l] * scale);
        red[threadIdx.x] = m;
        __syncthreads();
        for (int o = BS / 2; o > 0; o >>= 1) {
            if ((int)threadIdx.x < o) red[threadIdx.x] = fmaxf(red[threadIdx.x], red[threadIdx.x + o]);
            __syncthreads();
        }
        float mn = fmaxf(m_prev, red[0]);
        __syncthreads();
        float s = 0.f;
        for (int l = lo + threadIdx.x; l < hi; l += BS) {
            float e = expf(sr[l] * scale - mn);
            s += e;
            pr[l] = fbv(e);
        }
        float bs = block_sum<BS>(s, red);
        if (threadIdx.x == 0) {
            stat_m[row * WAM_MAXB + j] = mn;
            stat_s[row * WAM_MAXB + j] = bs;
        }
        m_prev = mn;
    }
}

/* dst = dst * exp(m_{j-1} - m_j) + O_j over the key blocks, sum likewise; out = bf16(dst / sum). */
__global__ void k_flash_combine(const float *O, const float *stat_m, const float *stat_s,
                                uint16_t *out, int N, int D, int nb) {
    int n = blockIdx.x, h = blockIdx.y, d = threadIdx.x;
    size_t row = (size_t)h * N + n;
    size_t idx = (size_t)n * D + h * DH + d;
    float dst = 0.f, sum = 0.f, mp = 0.f;
    for (int j = 0; j < nb; j++) {
        float m = stat_m[row * WAM_MAXB + j], bs = stat_s[row * WAM_MAXB + j];
        float o = O[(size_t)j * N * D + idx];
        if (j == 0) {
            dst = o;
            sum = bs;
        } else {
            float e = expf(mp - m);
            dst = dst * e + o;
            sum = bs + e * sum;
        }
        mp = m;
    }
    out[idx] = fbv(dst * (1.0f / sum));
}

__global__ void k_f32_to_bf16(const float *src, uint16_t *dst, int n) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n) dst[i] = fbv(src[i]);
}

#define CHECK_BLAS_W(x)                                                                 \
    do {                                                                                \
        hipblasStatus_t _st = (x);                                                      \
        if (_st != HIPBLAS_STATUS_SUCCESS) {                                            \
            fprintf(stderr, "%s:%d: hipBLAS error %d\n", __FILE__, __LINE__, (int)_st); \
            return -1;                                                                  \
        }                                                                               \
    } while (0)

extern "C" {

void wam_ln_adaln(const uint16_t *x, uint16_t *out, const uint16_t *sst, const uint16_t *tp,
                  int R, int N, int tpf, int ia, int ib, int D, hipStream_t s) {
    k_ln_adaln<<<R, BS, 0, s>>>(x, out, sst, tp, N, tpf, ia, ib, D);
}

void wam_ln_affine(const uint16_t *x, uint16_t *out, const uint16_t *w, const uint16_t *b, int R,
                   int D, hipStream_t s) {
    k_ln_affine<<<R, BS, 0, s>>>(x, out, w, b, D);
}

void wam_ln_final(const uint16_t *x, uint16_t *out, const uint16_t *sst_out, const uint16_t *temb,
                  int R, int N, int tpf, int D, hipStream_t s) {
    k_ln_final<<<R, BS, 0, s>>>(x, out, sst_out, temb, N, tpf, D);
}

void wam_rmsnorm(const uint16_t *x, uint16_t *out, const uint16_t *w, int R, int D, float eps,
                 hipStream_t s) {
    k_rmsnorm<<<R, BS, 0, s>>>(x, out, w, D, eps);
}

void wam_rope(uint16_t *x, const float *cos_tab, const float *sin_tab, int R, int N, int D, int dh,
              hipStream_t s) {
    int total = R * (D / 2);
    k_rope<<<(total + BS - 1) / BS, BS, 0, s>>>(x, cos_tab, sin_tab, N, D, dh, R);
}

void wam_residual_gate(uint16_t *h, const uint16_t *a, const uint16_t *sst, const uint16_t *tp,
                       int R, int N, int tpf, int idx, int D, hipStream_t s) {
    k_residual_gate<<<R, BS, 0, s>>>(h, a, sst, tp, N, tpf, idx, D);
}

void wam_residual_add(uint16_t *h, const uint16_t *a, int n, hipStream_t s) {
    k_residual_add<<<(n + BS - 1) / BS, BS, 0, s>>>(h, a, n);
}

void wam_bias_act(const float *acc, const uint16_t *bias, uint16_t *out, int R, int n, int act,
                  hipStream_t s) {
    size_t tot = (size_t)R * n;
    k_bias_act2<<<(unsigned)((tot + BS - 1) / BS), BS, 0, s>>>(acc, bias, out, R, n, act);
}

void wam_silu(const uint16_t *in, uint16_t *out, int n, hipStream_t s) {
    k_silu<<<(n + BS - 1) / BS, BS, 0, s>>>(in, out, n);
}

void wam_scatter_rows(const uint16_t *src, uint16_t *pool, const int *slots, int B, int N, int cap,
                      int D, hipStream_t s) {
    dim3 g(N, B);
    k_scatter_rows<<<g, BS, 0, s>>>(src, pool, slots, N, cap, D);
}

void wam_gather_rows(const uint16_t *pool, const int *valid, uint16_t *dst, int B, int L, int cap,
                     int D, hipStream_t s) {
    dim3 g(L, B);
    k_gather_rows<<<g, BS, 0, s>>>(pool, valid, dst, L, cap, D);
}

void wam_f32_to_bf16(const float *src, uint16_t *dst, int n, hipStream_t s) {
    k_f32_to_bf16<<<(n + BS - 1) / BS, BS, 0, s>>>(src, dst, n);
}

int wam_attention(void *blasv, const uint16_t *Q, const uint16_t *K, const uint16_t *V,
                  uint16_t *out, float *S, uint16_t *P, float *O32, float *stat, int N, int L, int D,
                  int H, hipStream_t s) {
    hipblasHandle_t blas = (hipblasHandle_t)blasv;
    int nb = (L + WAM_KVB - 1) / WAM_KVB;
    if (nb > WAM_MAXB) {
        fprintf(stderr, "wam_attention: %d keys exceed %d blocks\n", L, WAM_MAXB);
        return -1;
    }
    CHECK_BLAS_W(hipblasSetStream(blas, s));
    const float alpha = 1.0f, beta = 0.0f;
    /* S[h][n][l] = sum_d K[l][h*DH+d] Q[n][h*DH+d]  (column-major: m = L, n = N, k = DH) */
    CHECK_BLAS_W(hipblasGemmStridedBatchedEx(
        blas, HIPBLAS_OP_T, HIPBLAS_OP_N, L, N, DH, &alpha, K, HIP_R_16BF, D, DH, Q, HIP_R_16BF, D,
        DH, &beta, S, HIP_R_32F, L, (long long)N * L, H, HIPBLAS_COMPUTE_32F,
        HIPBLAS_GEMM_DEFAULT));
    float *stat_m = stat, *stat_s = stat + (size_t)H * N * WAM_MAXB;
    k_softmax_flash<<<H * N, BS, 0, s>>>(S, P, stat_m, stat_s, L, 1.0f / sqrtf((float)DH));
    /* O_j[n][h*DH+d] = sum_{l in block j} P[h][n][l] V[l][h*DH+d]  (m = DH, n = N, k = block) */
    for (int j = 0; j < nb; j++) {
        int lo = j * WAM_KVB, kb = min(L, lo + WAM_KVB) - lo;
        CHECK_BLAS_W(hipblasGemmStridedBatchedEx(
            blas, HIPBLAS_OP_N, HIPBLAS_OP_N, DH, N, kb, &alpha, V + (size_t)lo * D, HIP_R_16BF, D,
            DH, P + lo, HIP_R_16BF, L, (long long)N * L, &beta, O32 + (size_t)j * N * D, HIP_R_32F,
            D, DH, H, HIPBLAS_COMPUTE_32F, HIPBLAS_GEMM_DEFAULT));
    }
    dim3 g(N, H);
    k_flash_combine<<<g, DH, 0, s>>>(O32, stat_m, stat_s, out, N, D, nb);
    return 0;
}

} /* extern "C" */
