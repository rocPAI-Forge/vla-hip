#include "vla_kernels.h"

#include <hip/hip_fp16.h>
#include <hip/hip_runtime.h>
#include <type_traits>
#include <math.h>

#ifndef VLA_WAVE
#error "VLA_WAVE must be set from HIP_ARCH (32 on RDNA, 64 on CDNA)"
#endif

#define HD 64

/* Round-to-nearest-even, the same rounding ggml applies before a BF16 GEMM. */
__device__ __forceinline__ uint16_t f2bf(float f) {
    const uint32_t u = __float_as_uint(f);
    if ((u & 0x7fffffffu) > 0x7f800000u)
        return (uint16_t)((u >> 16) | 64);
    return (uint16_t)((u + (0x7fffu + ((u >> 16) & 1u))) >> 16);
}

__device__ __forceinline__ float wave_sum(float v) {
    for (int o = VLA_WAVE / 2; o > 0; o >>= 1)
        v += __shfl_xor(v, o);
    return v;
}

__device__ __forceinline__ float wave_max(float v) {
    for (int o = VLA_WAVE / 2; o > 0; o >>= 1)
        v = fmaxf(v, __shfl_xor(v, o));
    return v;
}

/* blockDim.x must be a multiple of VLA_WAVE and at most 1024. */
__device__ float block_sum(float v) {
    __shared__ float sh[32];
    const int lane = threadIdx.x % VLA_WAVE, w = threadIdx.x / VLA_WAVE;
    const int nw = blockDim.x / VLA_WAVE;
    v = wave_sum(v);
    __syncthreads();
    if (lane == 0)
        sh[w] = v;
    __syncthreads();
    v = (int)threadIdx.x < nw ? sh[threadIdx.x] : 0.f;
    if (w == 0)
        v = wave_sum(v);
    if (threadIdx.x == 0)
        sh[0] = v;
    __syncthreads();
    return sh[0];
}

__device__ float block_max(float v) {
    __shared__ float sh[32];
    const int lane = threadIdx.x % VLA_WAVE, w = threadIdx.x / VLA_WAVE;
    const int nw = blockDim.x / VLA_WAVE;
    v = wave_max(v);
    __syncthreads();
    if (lane == 0)
        sh[w] = v;
    __syncthreads();
    v = (int)threadIdx.x < nw ? sh[threadIdx.x] : -INFINITY;
    if (w == 0)
        v = wave_max(v);
    if (threadIdx.x == 0)
        sh[0] = v;
    __syncthreads();
    return sh[0];
}

static inline unsigned nblk(int64_t n, int bs) {
    return (unsigned)((n + bs - 1) / bs);
}

/* ------------------------------------------------------------------------ */

__global__ void k_f32_to_bf16(const float *x, uint16_t *y, int64_t n) {
    const int64_t i = (int64_t)blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n)
        y[i] = f2bf(x[i]);
}

extern "C" void vk_f32_to_bf16(const float *x, uint16_t *y, int64_t n, hipStream_t s) {
    k_f32_to_bf16<<<nblk(n, 256), 256, 0, s>>>(x, y, n);
}

__global__ void k_rmsnorm(const float *x, const float *w, float *yf, uint16_t *yb, int yb_ld,
                          int cols, float eps) {
    const float *xr = x + (int64_t)blockIdx.x * cols;
    float ss = 0.f;
    for (int c = threadIdx.x; c < cols; c += blockDim.x)
        ss += xr[c] * xr[c];
    ss = block_sum(ss);
    const float scale = 1.0f / sqrtf(ss / (float)cols + eps);
    for (int c = threadIdx.x; c < cols; c += blockDim.x) {
        const float y = (xr[c] * scale) * w[c];
        if (yf)
            yf[(int64_t)blockIdx.x * cols + c] = y;
        if (yb)
            yb[(int64_t)blockIdx.x * yb_ld + c] = f2bf(y);
    }
}

extern "C" void vk_rmsnorm(const float *x, const float *w, float *yf, uint16_t *yb, int rows,
                           int cols, float eps, hipStream_t s) {
    k_rmsnorm<<<rows, 256, 0, s>>>(x, w, yf, yb, cols, cols, eps);
}

extern "C" void vk_rmsnorm_ld(const float *x, const float *w, float *yf, uint16_t *yb, int yb_ld,
                              int rows, int cols, float eps, hipStream_t s) {
    k_rmsnorm<<<rows, 256, 0, s>>>(x, w, yf, yb, yb_ld, cols, eps);
}

__global__ void k_layernorm(const float *x, const float *w, const float *b, float *yf,
                            uint16_t *yb, int cols, float eps) {
    const float *xr = x + (int64_t)blockIdx.x * cols;
    float sum = 0.f;
    for (int c = threadIdx.x; c < cols; c += blockDim.x)
        sum += xr[c];
    const float mean = block_sum(sum) / (float)cols;
    float var = 0.f;
    for (int c = threadIdx.x; c < cols; c += blockDim.x) {
        const float d = xr[c] - mean;
        var += d * d;
    }
    var = block_sum(var) / (float)cols;
    const float scale = 1.0f / sqrtf(var + eps);
    for (int c = threadIdx.x; c < cols; c += blockDim.x) {
        const float y = ((xr[c] - mean) * scale) * w[c] + b[c];
        if (yf)
            yf[(int64_t)blockIdx.x * cols + c] = y;
        if (yb)
            yb[(int64_t)blockIdx.x * cols + c] = f2bf(y);
    }
}

extern "C" void vk_layernorm(const float *x, const float *w, const float *b, float *yf,
                             uint16_t *yb, int rows, int cols, float eps, hipStream_t s) {
    k_layernorm<<<rows, 256, 0, s>>>(x, w, b, yf, yb, cols, eps);
}

__global__ void k_bias(float *x, const float *b, int rows, int cols, int ld) {
    const int64_t i = (int64_t)blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= (int64_t)rows * cols)
        return;
    const int r = (int)(i / cols), c = (int)(i % cols);
    x[(int64_t)r * ld + c] += b[c];
}

extern "C" void vk_bias(float *x, const float *b, int rows, int cols, int ld, hipStream_t s) {
    k_bias<<<nblk((int64_t)rows * cols, 256), 256, 0, s>>>(x, b, rows, cols, ld);
}

__device__ __forceinline__ float silu(float x) {
    return x / (1.0f + expf(-x));
}

__global__ void k_bias_silu(float *x, const float *b, int rows, int cols, int ld) {
    const int64_t i = (int64_t)blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= (int64_t)rows * cols)
        return;
    const int r = (int)(i / cols), c = (int)(i % cols);
    float *p = &x[(int64_t)r * ld + c];
    *p = silu(*p + b[c]);
}

extern "C" void vk_bias_silu(float *x, const float *b, int rows, int cols, int ld, hipStream_t s) {
    k_bias_silu<<<nblk((int64_t)rows * cols, 256), 256, 0, s>>>(x, b, rows, cols, ld);
}

__device__ __forceinline__ float gelu_tanh(float x) {
    const float k = 0.79788456080286535587989211986876f;
    return 0.5f * x * (1.0f + tanhf(k * x * (1.0f + 0.044715f * x * x)));
}

__global__ void k_bias_gelu_bf16(const float *x, const float *b, uint16_t *y, int ldy, int rows,
                                 int cols, int fp16_lut) {
    const int64_t i = (int64_t)blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= (int64_t)rows * cols)
        return;
    float v = x[i] + b[i % cols];
    if (fp16_lut) {
        if (v <= -10.0f)
            v = 0.0f;
        else if (v < 10.0f)
            v = __half2float(__float2half_rn(gelu_tanh(__half2float(__float2half_rn(v)))));
    } else {
        v = gelu_tanh(v);
    }
    y[i / cols * ldy + i % cols] = f2bf(v);
}

extern "C" void vk_bias_gelu_bf16(const float *x, const float *b, uint16_t *y, int rows, int cols,
                                  int fp16_lut, hipStream_t s) {
    k_bias_gelu_bf16<<<nblk((int64_t)rows * cols, 256), 256, 0, s>>>(x, b, y, cols, rows, cols,
                                                                    fp16_lut);
}

extern "C" void vk_bias_gelu_bf16_ld(const float *x, const float *b, uint16_t *y, int ldy,
                                     int rows, int cols, int fp16_lut, hipStream_t s) {
    k_bias_gelu_bf16<<<nblk((int64_t)rows * cols, 256), 256, 0, s>>>(x, b, y, ldy, rows, cols,
                                                                    fp16_lut);
}

__global__ void k_silu_mul_bf16(const float *gu, uint16_t *y, int rows, int inter) {
    const int64_t i = (int64_t)blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= (int64_t)rows * inter)
        return;
    const int64_t r = i / inter, c = i % inter;
    const float g = gu[r * 2 * inter + c], u = gu[r * 2 * inter + inter + c];
    y[i] = f2bf(silu(g) * u);
}

extern "C" void vk_silu_mul_bf16(const float *gu, uint16_t *y, int rows, int inter,
                                 hipStream_t s) {
    k_silu_mul_bf16<<<nblk((int64_t)rows * inter, 256), 256, 0, s>>>(gu, y, rows, inter);
}

/* One thread per (t, h, pair). theta follows ggml's iterated theta *= theta_scale. */
__global__ void k_rope_neox(const float *src, int src_ld, float *dst, int dst_ld,
                            const int32_t *pos, int T, int H, float theta_scale) {
    const int64_t i = (int64_t)blockIdx.x * blockDim.x + threadIdx.x;
    const int half = HD / 2;
    if (i >= (int64_t)T * H * half)
        return;
    const int ic = (int)(i % half);
    const int h  = (int)((i / half) % H);
    const int t  = (int)(i / ((int64_t)half * H));
    float theta = (float)pos[t];
    for (int k = 0; k < ic; ++k)
        theta *= theta_scale;
    const float c = cosf(theta), sn = sinf(theta);
    const float *xs = src + (int64_t)t * src_ld + h * HD;
    float *xd = dst + (int64_t)t * dst_ld + h * HD;
    const float x0 = xs[ic], x1 = xs[ic + half];
    xd[ic]        = x0 * c - x1 * sn;
    xd[ic + half] = x0 * sn + x1 * c;
}

extern "C" void vk_rope_neox(const float *src, int src_ld, float *dst, int dst_ld,
                             const int32_t *pos, int T, int H, float base, hipStream_t s) {
    vk_rope_neox_d(src, src_ld, dst, dst_ld, pos, T, H, HD, base, s);
}

__global__ void k_rope_neox_d(const float *src, int src_ld, float *dst, int dst_ld,
                              const int32_t *pos, int T, int H, int hd, float theta_scale) {
    const int half = hd / 2;
    const int64_t i = (int64_t)blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= (int64_t)T * H * half)
        return;
    const int ic = (int)(i % half);
    const int h  = (int)((i / half) % H);
    const int t  = (int)(i / ((int64_t)half * H));
    float theta = (float)pos[t];
    for (int k = 0; k < ic; ++k)
        theta *= theta_scale;
    const float c = cosf(theta), sn = sinf(theta);
    const float *xs = src + (int64_t)t * src_ld + h * hd;
    float *xd = dst + (int64_t)t * dst_ld + h * hd;
    const float x0 = xs[ic], x1 = xs[ic + half];
    xd[ic]        = x0 * c - x1 * sn;
    xd[ic + half] = x0 * sn + x1 * c;
}

extern "C" void vk_rope_neox_d(const float *src, int src_ld, float *dst, int dst_ld,
                               const int32_t *pos, int T, int H, int head_dim, float base,
                               hipStream_t s) {
    const float theta_scale = powf(base, -2.0f / (float)head_dim);
    const int64_t n = (int64_t)T * H * (head_dim / 2);
    k_rope_neox_d<<<nblk(n, 256), 256, 0, s>>>(src, src_ld, dst, dst_ld, pos, T, H, head_dim,
                                               theta_scale);
}

/* cs[t][i] = (cos, sin) of k_rope_neox_d's angle for pair i of token t. */
__global__ void k_rope_table(const int32_t *pos, int T, int half, float theta_scale, float *cs) {
    const int64_t i = (int64_t)blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= (int64_t)T * half)
        return;
    const int ic = (int)(i % half), t = (int)(i / half);
    float theta = (float)pos[t];
    for (int k = 0; k < ic; ++k)
        theta *= theta_scale;
    cs[2 * i] = cosf(theta);
    cs[2 * i + 1] = sinf(theta);
}

extern "C" void vk_rope_table(const int32_t *pos, int T, int head_dim, float base, float *cs,
                              hipStream_t s) {
    const float theta_scale = powf(base, -2.0f / (float)head_dim);
    const int64_t n = (int64_t)T * (head_dim / 2);
    k_rope_table<<<nblk(n, 256), 256, 0, s>>>(pos, T, head_dim / 2, theta_scale, cs);
}

/*
 * One thread per (token, head slot, rotary pair) of a [q | k | v] row: NeoX
 * RoPE on the nq q heads and nkv k heads from the cos/sin table, v copied.
 */
__device__ __forceinline__ uint16_t f2h_bits(float f) {
    const __half h = __float2half_rn(f);
    return *reinterpret_cast<const uint16_t *>(&h);
}

__global__ void k_qkv_rope_tab(const float *src, int src_ld, const float *cs, int T, int nq,
                               int nkv, int hd, float *q, int q_ld, float *k, float *v,
                               int kv_ld, uint16_t *q16, uint16_t *k16, uint16_t *vt16,
                               int vt_ld) {
    const int64_t i = (int64_t)blockIdx.x * blockDim.x + threadIdx.x;
    const int half = hd / 2, slots = nq + 2 * nkv;
    if (i >= (int64_t)T * slots * half)
        return;
    const int ic = (int)(i % half);
    const int hs = (int)((i / half) % slots);
    const int t = (int)(i / ((int64_t)half * slots));
    const float *xs = src + (int64_t)t * src_ld + hs * hd;
    const float x0 = xs[ic], x1 = xs[ic + half];
    float *xd;
    uint16_t *xh = NULL;
    if (hs < nq) {
        xd = q + (int64_t)t * q_ld + hs * hd;
        if (q16)
            xh = q16 + (int64_t)t * q_ld + hs * hd;
    } else if (hs < nq + nkv) {
        xd = k + (int64_t)t * kv_ld + (hs - nq) * hd;
        if (k16)
            xh = k16 + (int64_t)t * kv_ld + (hs - nq) * hd;
    } else {
        float *vd = v + (int64_t)t * kv_ld + (hs - nq - nkv) * hd;
        vd[ic] = x0;
        vd[ic + half] = x1;
        if (vt16) {
            uint16_t *vh = vt16 + (int64_t)(hs - nq - nkv) * hd * vt_ld + t;
            vh[(int64_t)ic * vt_ld] = f2h_bits(x0);
            vh[(int64_t)(ic + half) * vt_ld] = f2h_bits(x1);
        }
        return;
    }
    const float c = cs[((int64_t)t * half + ic) * 2], sn = cs[((int64_t)t * half + ic) * 2 + 1];
    const float y0 = x0 * c - x1 * sn, y1 = x0 * sn + x1 * c;
    xd[ic] = y0;
    xd[ic + half] = y1;
    if (xh) {
        xh[ic] = f2h_bits(y0);
        xh[ic + half] = f2h_bits(y1);
    }
}

extern "C" void vk_qkv_rope_tab(const float *src, int src_ld, const float *cs, int T, int nq,
                                int nkv, int head_dim, float *q, int q_ld, float *k, float *v,
                                int kv_ld, uint16_t *q16, uint16_t *k16, uint16_t *vt16,
                                int vt_ld, hipStream_t s) {
    const int64_t n = (int64_t)T * (nq + 2 * nkv) * (head_dim / 2);
    k_qkv_rope_tab<<<nblk(n, 256), 256, 0, s>>>(src, src_ld, cs, T, nq, nkv, head_dim, q, q_ld,
                                                k, v, kv_ld, q16, k16, vt16, vt_ld);
}

/* One thread per (token, head slot, rotary pair); slots are nq q-heads, nkv k-heads, nkv v-heads. */
__global__ void k_qkv_store(const float *qkv, int qkv_ld, const int32_t *pos, int T, int nq,
                            int nkv, float theta_scale, float *q, int q_ld, float *k, float *v,
                            int kv_ld, uint16_t *k16, uint16_t *v16) {
    const int64_t i = (int64_t)blockIdx.x * blockDim.x + threadIdx.x;
    const int half = HD / 2, slots = nq + 2 * nkv;
    if (i >= (int64_t)T * slots * half)
        return;
    const int ic = (int)(i % half);
    const int hs = (int)((i / half) % slots);
    const int t  = (int)(i / ((int64_t)half * slots));
    const float *xs = qkv + (int64_t)t * qkv_ld + hs * HD;
    const float x0 = xs[ic], x1 = xs[ic + half];
    if (hs >= nq + nkv) {
        const int64_t o = (int64_t)t * kv_ld + (hs - nq - nkv) * HD + ic;
        v[o] = x0;
        v[o + half] = x1;
        if (v16) {
            v16[o] = f2h_bits(x0);
            v16[o + half] = f2h_bits(x1);
        }
        return;
    }
    float theta = (float)pos[t];
    for (int kk = 0; kk < ic; ++kk)
        theta *= theta_scale;
    const float c = cosf(theta), sn = sinf(theta);
    const float y0 = x0 * c - x1 * sn, y1 = x0 * sn + x1 * c;
    if (hs < nq) {
        float *xd = q + (int64_t)t * q_ld + hs * HD;
        xd[ic] = y0;
        xd[ic + half] = y1;
        return;
    }
    const int64_t o = (int64_t)t * kv_ld + (hs - nq) * HD + ic;
    k[o] = y0;
    k[o + half] = y1;
    if (k16) {
        k16[o] = f2h_bits(y0);
        k16[o + half] = f2h_bits(y1);
    }
}

extern "C" void vk_qkv_store(const float *qkv, int qkv_ld, const int32_t *pos, int T, int nq,
                             int nkv, float base, float *q, int q_ld, float *k, float *v,
                             int kv_ld, uint16_t *k16, uint16_t *v16, hipStream_t s) {
    vk_qkv_store_d(qkv, qkv_ld, pos, T, nq, nkv, HD, base, q, q_ld, k, v, kv_ld, k16, v16, s);
}

__global__ void k_qkv_store_d(const float *qkv, int qkv_ld, const int32_t *pos, int T, int nq,
                              int nkv, int hd, float theta_scale, float *q, int q_ld, float *k,
                              float *v, int kv_ld, uint16_t *k16, uint16_t *v16) {
    const int64_t i = (int64_t)blockIdx.x * blockDim.x + threadIdx.x;
    const int half = hd / 2, slots = nq + 2 * nkv;
    if (i >= (int64_t)T * slots * half)
        return;
    const int ic = (int)(i % half);
    const int hs = (int)((i / half) % slots);
    const int t  = (int)(i / ((int64_t)half * slots));
    const float *xs = qkv + (int64_t)t * qkv_ld + hs * hd;
    const float x0 = xs[ic], x1 = xs[ic + half];
    if (hs >= nq + nkv) {
        const int64_t o = (int64_t)t * kv_ld + (hs - nq - nkv) * hd + ic;
        v[o] = x0;
        v[o + half] = x1;
        if (v16) {
            v16[o] = f2h_bits(x0);
            v16[o + half] = f2h_bits(x1);
        }
        return;
    }
    float theta = (float)pos[t];
    for (int kk = 0; kk < ic; ++kk)
        theta *= theta_scale;
    const float c = cosf(theta), sn = sinf(theta);
    const float y0 = x0 * c - x1 * sn, y1 = x0 * sn + x1 * c;
    if (hs < nq) {
        float *xd = q + (int64_t)t * q_ld + hs * hd;
        xd[ic] = y0;
        xd[ic + half] = y1;
        return;
    }
    const int64_t o = (int64_t)t * kv_ld + (hs - nq) * hd + ic;
    k[o] = y0;
    k[o + half] = y1;
    if (k16) {
        k16[o] = f2h_bits(y0);
        k16[o + half] = f2h_bits(y1);
    }
}

extern "C" void vk_qkv_store_d(const float *qkv, int qkv_ld, const int32_t *pos, int T, int nq,
                               int nkv, int head_dim, float base, float *q, int q_ld, float *k,
                               float *v, int kv_ld, uint16_t *k16, uint16_t *v16, hipStream_t s) {
    const float theta_scale = powf(base, -2.0f / (float)head_dim);
    const int64_t n = (int64_t)T * (nq + 2 * nkv) * (head_dim / 2);
    k_qkv_store_d<<<nblk(n, 256), 256, 0, s>>>(qkv, qkv_ld, pos, T, nq, nkv, head_dim, theta_scale,
                                               q, q_ld, k, v, kv_ld, k16, v16);
}

__global__ void k_geglu_bf16(const float *gate, const float *up, uint16_t *y, int rows, int inter) {
    const int64_t i = (int64_t)blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= (int64_t)rows * inter)
        return;
    const int64_t r = i / inter, c = i % inter;
    const float g = gate[(int64_t)r * inter + c], u = up[(int64_t)r * inter + c];
    y[i] = f2bf(gelu_tanh(g) * u);
}

extern "C" void vk_geglu_bf16(const float *gate, const float *up, uint16_t *y, int rows, int inter,
                              hipStream_t s) {
    k_geglu_bf16<<<nblk((int64_t)rows * inter, 256), 256, 0, s>>>(gate, up, y, rows, inter);
}

__global__ void k_geglu_cat_bf16(const float *gu, uint16_t *y, int y_ld, int rows, int inter) {
    const int64_t i = (int64_t)blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= (int64_t)rows * inter)
        return;
    const int64_t r = i / inter, c = i % inter;
    const float *row = gu + r * 2 * inter;
    y[r * y_ld + c] = f2bf(gelu_tanh(row[c]) * row[inter + c]);
}

extern "C" void vk_geglu_cat_bf16(const float *gu, uint16_t *y, int y_ld, int rows, int inter,
                                  hipStream_t s) {
    k_geglu_cat_bf16<<<nblk((int64_t)rows * inter, 256), 256, 0, s>>>(gu, y, y_ld, rows, inter);
}

__global__ void k_geglu_il16_bf16(const float *gu, uint16_t *y, int y_ld, int rows, int inter) {
    const int64_t i = (int64_t)blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= (int64_t)rows * inter)
        return;
    const int64_t r = i / inter, c = i % inter;
    const float *g = gu + r * 2 * inter + (c / 16) * 32 + c % 16;
    y[r * y_ld + c] = f2bf(gelu_tanh(g[0]) * g[16]);
}

extern "C" void vk_geglu_il16_bf16(const float *gu, uint16_t *y, int y_ld, int rows, int inter,
                                   hipStream_t s) {
    k_geglu_il16_bf16<<<nblk((int64_t)rows * inter, 256), 256, 0, s>>>(gu, y, y_ld, rows, inter);
}

__global__ void k_geglu_f32(const float *gate, const float *up, float *y, int rows, int inter) {
    const int64_t i = (int64_t)blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= (int64_t)rows * inter)
        return;
    const int64_t r = i / inter, c = i % inter;
    y[i] = gelu_tanh(gate[(int64_t)r * inter + c]) * up[(int64_t)r * inter + c];
}

extern "C" void vk_geglu_f32(const float *gate, const float *up, float *y, int rows, int inter,
                             hipStream_t s) {
    k_geglu_f32<<<nblk((int64_t)rows * inter, 256), 256, 0, s>>>(gate, up, y, rows, inter);
}

__global__ void k_adarms(const float *x, const float *mod, float *y, float *gate_out, int cols,
                         float eps) {
    const int r = blockIdx.x;
    const float *xr = x + (int64_t)r * cols;
    float *yr = y + (int64_t)r * cols;
    const float *sc = mod, *sh = mod + cols, *gt = mod + 2 * cols;
    float ss = 0.f;
    for (int c = threadIdx.x; c < cols; c += blockDim.x)
        ss += xr[c] * xr[c];
    ss = block_sum(ss);
    const float inv = 1.0f / sqrtf(ss / (float)cols + eps);
    for (int c = threadIdx.x; c < cols; c += blockDim.x) {
        const float n = xr[c] * inv;
        yr[c] = n * (1.0f + sc[c]) + sh[c];
    }
    if (gate_out) {
        float *gr = gate_out + (int64_t)r * cols;
        for (int c = threadIdx.x; c < cols; c += blockDim.x)
            gr[c] = gt[c];
    }
}

extern "C" void vk_adarms(const float *x, const float *mod, float *y, float *gate_out, int rows,
                          int cols, float eps, hipStream_t s) {
    k_adarms<<<rows, 256, 0, s>>>(x, mod, y, gate_out, cols, eps);
}

__global__ void k_gated_add(float *x, const float *y, const float *gate, int rows, int cols,
                            int ld) {
    const int64_t i = (int64_t)blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= (int64_t)rows * cols)
        return;
    const int r = (int)(i / cols), c = (int)(i % cols);
    x[(int64_t)r * ld + c] += y[(int64_t)r * ld + c] * gate[(int64_t)r * cols + c];
}

extern "C" void vk_gated_add(float *x, const float *y, const float *gate, int rows, int cols,
                             int ld, hipStream_t s) {
    k_gated_add<<<nblk((int64_t)rows * cols, 256), 256, 0, s>>>(x, y, gate, rows, cols, ld);
}

/*
 * k_gated_add followed by k_adarms in one row pass: same per-thread column
 * split and block_sum as k_adarms, so the outputs are bitwise identical.
 */
__global__ void k_add_adarms(float *x, const float *y, const float *gate, const float *mod,
                             float *yf, uint16_t *yb, int cols, float eps) {
    const int r = blockIdx.x;
    float *xr = x + (int64_t)r * cols;
    const float *sc = mod, *sh = mod + cols;
    float ss = 0.f;
    for (int c = threadIdx.x; c < cols; c += blockDim.x) {
        float v = xr[c];
        if (y) {
            v += y[(int64_t)r * cols + c] * gate[c];
            xr[c] = v;
        }
        ss += v * v;
    }
    ss = block_sum(ss);
    const float inv = 1.0f / sqrtf(ss / (float)cols + eps);
    for (int c = threadIdx.x; c < cols; c += blockDim.x) {
        const float n = xr[c] * inv;
        const float o = n * (1.0f + sc[c]) + sh[c];
        if (yf)
            yf[(int64_t)r * cols + c] = o;
        if (yb)
            yb[(int64_t)r * cols + c] = f2bf(o);
    }
}

extern "C" void vk_add_adarms(float *x, const float *y, const float *gate, const float *mod,
                              float *yf, uint16_t *yb, int rows, int cols, float eps,
                              hipStream_t s) {
    k_add_adarms<<<rows, 256, 0, s>>>(x, y, gate, mod, yf, yb, cols, eps);
}

__global__ void k_gqa_scores(const float *q, int q_ld, const float *k, int k_ld, float *sc, int T,
                             int S, int Hq, int g, int hd, float scale) {
    const int h = blockIdx.z, t = blockIdx.y, s = blockIdx.x * blockDim.x + threadIdx.x;
    if (h >= Hq || t >= T || s >= S)
        return;
    const int hk = h / g;
    const float *qr = q + (int64_t)t * q_ld + h * hd;
    const float *kr = k + (int64_t)s * k_ld + hk * hd;
    float acc = 0.f;
    for (int d = 0; d < hd; ++d)
        acc += qr[d] * kr[d];
    (void)scale;
    sc[(int64_t)h * T * S + (int64_t)t * S + s] = acc;
}

__global__ void k_gqa_out(const float *v, int v_ld, const float *sc, float *out, int out_ld, int T,
                          int S, int Hq, int g, int hd) {
    const int h = blockIdx.z, t = blockIdx.y, d = blockIdx.x * blockDim.x + threadIdx.x;
    if (h >= Hq || t >= T || d >= hd)
        return;
    const int hk = h / g;
    const float *sr = sc + (int64_t)h * T * S + (int64_t)t * S;
    float acc = 0.f;
    for (int s = 0; s < S; ++s)
        acc += sr[s] * v[(int64_t)s * v_ld + hk * hd + d];
    out[(int64_t)t * out_ld + h * hd + d] = acc;
}

extern "C" void vk_gqa_attn_f32(const float *q, int q_ld, const float *k, int k_ld,
                                const float *v, int v_ld, float *out, int out_ld, float *scratch,
                                int T, int S, int Hq, int Hkv, int head_dim, float scale,
                                hipStream_t s) {
    const int g = Hq / Hkv;
    dim3 grid((unsigned)((S + 255) / 256), (unsigned)T, (unsigned)Hq);
    k_gqa_scores<<<grid, 256, 0, s>>>(q, q_ld, k, k_ld, scratch, T, S, Hq, g, head_dim, 1.f);
    vk_softmax_rows(scratch, Hq * T, S, scale, s);
    dim3 grid2((unsigned)((head_dim + 255) / 256), (unsigned)T, (unsigned)Hq);
    k_gqa_out<<<grid2, 256, 0, s>>>(v, v_ld, scratch, out, out_ld, T, S, Hq, g, head_dim);
}

__global__ void k_copy2d(const float *src, int src_ld, float *dst, int dst_ld, int rows,
                         int cols) {
    const int64_t i = (int64_t)blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= (int64_t)rows * cols)
        return;
    const int r = (int)(i / cols), c = (int)(i % cols);
    dst[(int64_t)r * dst_ld + c] = src[(int64_t)r * src_ld + c];
}

extern "C" void vk_copy2d(const float *src, int src_ld, float *dst, int dst_ld, int rows,
                          int cols, hipStream_t s) {
    k_copy2d<<<nblk((int64_t)rows * cols, 256), 256, 0, s>>>(src, src_ld, dst, dst_ld, rows,
                                                            cols);
}

__global__ void k_scale(const float *src, float *dst, int64_t n, float scale) {
    const int64_t i = (int64_t)blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n)
        dst[i] = src[i] * scale;
}

extern "C" void vk_scale(const float *src, float *dst, int64_t n, float scale, hipStream_t s) {
    k_scale<<<nblk(n, 256), 256, 0, s>>>(src, dst, n, scale);
}

/* One block per (query, q-head); scores for all S keys live in LDS. */
#define ATT_THREADS 128
__global__ void __launch_bounds__(ATT_THREADS)
k_attention(const float *q, int q_ld, const float *k, int k_ld, const float *v, int v_ld,
            const float *mask, uint16_t *out, int out_ld, int S, int Hq, int Hkv, float scale) {
    extern __shared__ float sc[];
    __shared__ float qs[HD];
    __shared__ float red[ATT_THREADS];
    const int t = blockIdx.x, h = blockIdx.y, hk = h / (Hq / Hkv);
    const int tid = threadIdx.x;
    if (tid < HD)
        qs[tid] = q[(int64_t)t * q_ld + h * HD + tid];
    __syncthreads();

    float lmax = -INFINITY;
    for (int j = tid; j < S; j += ATT_THREADS) {
        const float4 *kr = (const float4 *)(k + (int64_t)j * k_ld + hk * HD);
        float acc = 0.f;
#pragma unroll
        for (int d4 = 0; d4 < HD / 4; ++d4) {
            const float4 kk = kr[d4];
            acc += qs[4 * d4 + 0] * kk.x;
            acc += qs[4 * d4 + 1] * kk.y;
            acc += qs[4 * d4 + 2] * kk.z;
            acc += qs[4 * d4 + 3] * kk.w;
        }
        float s = acc * scale;
        if (mask)
            s += mask[(int64_t)t * S + j];
        sc[j] = s;
        lmax = fmaxf(lmax, s);
    }
    const float m = block_max(lmax);
    float lsum = 0.f;
    for (int j = tid; j < S; j += ATT_THREADS) {
        const float e = expf(sc[j] - m);
        sc[j] = e;
        lsum += e;
    }
    const float sum = block_sum(lsum);

    const int d = tid & (HD - 1), part = tid / HD;
    float acc = 0.f;
    for (int j = part; j < S; j += ATT_THREADS / HD)
        acc += sc[j] * v[(int64_t)j * v_ld + hk * HD + d];
    red[tid] = acc;
    __syncthreads();
    if (tid < HD) {
        float o = 0.f;
        for (int p = 0; p < ATT_THREADS / HD; ++p)
            o += red[p * HD + tid];
        out[(int64_t)t * out_ld + h * HD + tid] = f2bf(o / sum);
    }
}

extern "C" void vk_attention_bf16out(const float *q, int q_ld, const float *k, int k_ld,
                                     const float *v, int v_ld, const float *mask, uint16_t *out,
                                     int out_ld, int T, int S, int Hq, int Hkv, float scale,
                                     hipStream_t s) {
    dim3 grid((unsigned)T, (unsigned)Hq);
    k_attention<<<grid, ATT_THREADS, (size_t)S * sizeof(float), s>>>(
        q, q_ld, k, k_ld, v, v_ld, mask, out, out_ld, S, Hq, Hkv, scale);
}

__global__ void k_softmax_rows(float *x, int cols, float scale) {
    float *xr = x + (int64_t)blockIdx.x * cols;
    float lmax = -INFINITY;
    for (int c = threadIdx.x; c < cols; c += blockDim.x)
        lmax = fmaxf(lmax, xr[c] * scale);
    const float m = block_max(lmax);
    float lsum = 0.f;
    for (int c = threadIdx.x; c < cols; c += blockDim.x) {
        const float e = expf(xr[c] * scale - m);
        xr[c] = e;
        lsum += e;
    }
    const float inv = 1.0f / block_sum(lsum);
    for (int c = threadIdx.x; c < cols; c += blockDim.x)
        xr[c] *= inv;
}

extern "C" void vk_softmax_rows(float *x, int rows, int cols, float scale, hipStream_t s) {
    k_softmax_rows<<<rows, 256, 0, s>>>(x, cols, scale);
}

__global__ void k_im2col_patch(const float *chw, float *out, int side, int patch) {
    const int grid = side / patch, pd = 3 * patch * patch;
    const int64_t i = (int64_t)blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= (int64_t)grid * grid * pd)
        return;
    const int p = (int)(i / pd), e = (int)(i % pd);
    const int c = e / (patch * patch), kh = (e / patch) % patch, kw = e % patch;
    const int r = p / grid, cc = p % grid;
    out[i] = chw[((int64_t)c * side + (r * patch + kh)) * side + cc * patch + kw];
}

extern "C" void vk_im2col_patch(const float *chw, float *out, int side, int patch,
                                hipStream_t s) {
    const int grid = side / patch;
    const int64_t n = (int64_t)grid * grid * 3 * patch * patch;
    k_im2col_patch<<<nblk(n, 256), 256, 0, s>>>(chw, out, side, patch);
}

__global__ void k_bias_pos(float *y, const float *b, const float *pos, int rows, int cols) {
    const int64_t i = (int64_t)blockIdx.x * blockDim.x + threadIdx.x;
    if (i < (int64_t)rows * cols)
        y[i] = (y[i] + b[i % cols]) + pos[i];
}

extern "C" void vk_bias_pos(float *y, const float *b, const float *pos, int rows, int cols,
                            hipStream_t s) {
    k_bias_pos<<<nblk((int64_t)rows * cols, 256), 256, 0, s>>>(y, b, pos, rows, cols);
}

__global__ void k_rgb_to_chw(const uint8_t *rgb, float *chw, int side) {
    const int64_t n = (int64_t)side * side;
    const int64_t i = (int64_t)blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= 3 * n)
        return;
    const int c = (int)(i / n);
    const int64_t px = i % n;
    chw[i] = ((float)rgb[px * 3 + c] / 255.0f - 0.5f) / 0.5f;
}

extern "C" void vk_rgb_to_chw(const uint8_t *rgb, float *chw, int side, hipStream_t s) {
    const int64_t n = 3 * (int64_t)side * side;
    k_rgb_to_chw<<<nblk(n, 256), 256, 0, s>>>(rgb, chw, side);
}

/* As k_rgb_to_chw, from rgbf (float RGB in [0, 1]) when *is_f32; the flag
 * lives on the device so one captured graph serves both formats. */
__global__ void k_px_to_chw(const uint8_t *rgb, const float *rgbf, const int *is_f32, float *chw,
                            int side) {
    const int64_t n = (int64_t)side * side;
    const int64_t i = (int64_t)blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= 3 * n)
        return;
    const int c = (int)(i / n);
    const int64_t px = i % n;
    const float x = *is_f32 ? rgbf[px * 3 + c] : (float)rgb[px * 3 + c] / 255.0f;
    chw[i] = (x - 0.5f) / 0.5f;
}

extern "C" void vk_px_to_chw(const uint8_t *rgb, const float *rgbf, const int *is_f32, float *chw,
                             int side, hipStream_t s) {
    const int64_t n = 3 * (int64_t)side * side;
    k_px_to_chw<<<nblk(n, 256), 256, 0, s>>>(rgb, rgbf, is_f32, chw, side);
}

/*
 * Token (c/sc) + (grid/sc)*(r/sc), feature h + H*(c%sc) + H*sc*(r%sc), for the
 * input patch at row r, column c of the grid. This is the order ggml's two
 * reshape/permute pairs produce.
 */
__global__ void k_pixel_shuffle_bf16(const float *x, uint16_t *y, int grid, int sc, int H) {
    const int64_t i = (int64_t)blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= (int64_t)grid * grid * H)
        return;
    const int h = (int)(i % H);
    const int p = (int)(i / H);
    const int r = p / grid, c = p % grid;
    const int g2 = grid / sc;
    const int64_t tok = (c / sc) + (int64_t)g2 * (r / sc);
    const int64_t f = h + (int64_t)H * (c % sc) + (int64_t)H * sc * (r % sc);
    y[tok * ((int64_t)H * sc * sc) + f] = f2bf(x[i]);
}

extern "C" void vk_pixel_shuffle_bf16(const float *x, uint16_t *y, int grid, int sc, int H,
                                      hipStream_t s) {
    const int64_t n = (int64_t)grid * grid * H;
    k_pixel_shuffle_bf16<<<nblk(n, 256), 256, 0, s>>>(x, y, grid, sc, H);
}

__global__ void k_euler(float *x, const float *v, const float *b, int rows, int cols, float dt) {
    const int64_t i = (int64_t)blockIdx.x * blockDim.x + threadIdx.x;
    if (i < (int64_t)rows * cols)
        x[i] = x[i] + (v[i] + b[i % cols]) * dt;
}

extern "C" void vk_euler(float *x, const float *v, const float *b, int rows, int cols, float dt,
                         hipStream_t s) {
    k_euler<<<nblk((int64_t)rows * cols, 256), 256, 0, s>>>(x, v, b, rows, cols, dt);
}

/* ---- GR00T N1.7 --------------------------------------------------------- */

/* One thread per (row, head of q or k, pair j < hd/2). */
__global__ void k_rope2d_qk(float *x, int ld, const float *cs, const float *sn, int S, int heads,
                            int hd) {
    const int half = hd / 2;
    const int64_t i = (int64_t)blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= (int64_t)S * 2 * heads * half)
        return;
    const int j = (int)(i % half);
    const int hh = (int)((i / half) % (2 * heads));
    const int s = (int)(i / ((int64_t)half * 2 * heads));
    float *p = x + (int64_t)s * ld + hh * hd;
    const float *c = cs + (int64_t)s * hd, *sv = sn + (int64_t)s * hd;
    const float x0 = p[j], x1 = p[j + half];
    /* x * cos + rotate_half(x) * sin, each product and the sum rounded on its own (ggml) */
    p[j] = __fadd_rn(__fmul_rn(x0, c[j]), __fmul_rn(-x1, sv[j]));
    p[j + half] = __fadd_rn(__fmul_rn(x1, c[j + half]), __fmul_rn(x0, sv[j + half]));
}

extern "C" void vk_rope2d_qk(float *x, int ld, const float *cs, const float *sn, int S, int H,
                             int hd, hipStream_t s) {
    const int heads = H / hd;
    const int64_t n = (int64_t)S * 2 * heads * (hd / 2);
    k_rope2d_qk<<<nblk(n, 256), 256, 0, s>>>(x, ld, cs, sn, S, heads, hd);
}

/*
 * One block of hd / 2 threads per (token, q or k head): rmsnorm over the head
 * times w, then ggml's interleaved M-RoPE on pairs (j, j + hd / 2). The four
 * position streams advance their own theta *= theta_scale per pair as in
 * ggml_mrope_cache_init; pair j takes t / h / w by j % 3 inside the first
 * 3 * section, else e.
 */
__global__ void k_qk_norm_imrope(const float *qkv, int ld, int T, int nq, int nkv, int hd,
                                 const float *wq, const float *wk, float eps, const int32_t *pos,
                                 int s0, int s1, int s2, float theta_scale, float *q, float *k) {
    const int t = blockIdx.x, h = blockIdx.y, j = threadIdx.x, half = hd / 2;
    const bool isq = h < nq;
    const float *x = qkv + (int64_t)t * ld + h * hd;
    const float *w = isq ? wq : wk;
    float *y = isq ? q + (int64_t)t * nq * hd + h * hd : k + (int64_t)t * nkv * hd + (h - nq) * hd;
    const float a = x[j], b = x[j + half];
    const float ss = block_sum(a * a + b * b);
    const float scale = 1.0f / sqrtf(ss / (float)hd + eps);
    const float x0 = w ? (a * scale) * w[j] : a, x1 = w ? (b * scale) * w[j + half] : b;

    const int sect = s0 + s1 + s2;
    const int sec = j % sect;
    int stream;
    if (sec % 3 == 1 && sec < 3 * s1)
        stream = 1;
    else if (sec % 3 == 2 && sec < 3 * s2)
        stream = 2;
    else if (sec % 3 == 0 && sec < 3 * s0)
        stream = 0;
    else
        stream = 3;
    float theta = (float)pos[stream * T + t];
    for (int i = 0; i < j; ++i)
        theta *= theta_scale;
    const float c = cosf(theta), sn = sinf(theta);
    y[j] = x0 * c - x1 * sn;
    y[j + half] = x0 * sn + x1 * c;
}

extern "C" void vk_qk_norm_imrope(const float *qkv, int ld, int T, int nq, int nkv, int hd,
                                  const float *wq, const float *wk, float eps, const int32_t *pos,
                                  const int sections[3], float base, float *q, float *k,
                                  hipStream_t s) {
    const float theta_scale = powf(base, -2.0f / (float)hd);
    dim3 grid((unsigned)T, (unsigned)(nq + nkv));
    k_qk_norm_imrope<<<grid, hd / 2, 0, s>>>(qkv, ld, T, nq, nkv, hd, wq, wk, eps, pos,
                                            sections[0], sections[1], sections[2], theta_scale,
                                            q, k);
}

__global__ void k_gqa_scores_causal(const float *q, int q_ld, const float *k, int k_ld, float *sc,
                                    int T, int S, int Hq, int g, int hd) {
    const int h = blockIdx.z, t = blockIdx.y, s = blockIdx.x * blockDim.x + threadIdx.x;
    if (h >= Hq || t >= T || s >= S)
        return;
    float acc = -INFINITY;
    if (s <= t) {
        const float *qr = q + (int64_t)t * q_ld + h * hd;
        const float *kr = k + (int64_t)s * k_ld + (h / g) * hd;
        acc = 0.f;
        for (int d = 0; d < hd; ++d)
            acc += qr[d] * kr[d];
    }
    sc[(int64_t)h * T * S + (int64_t)t * S + s] = acc;
}

extern "C" void vk_gqa_attn_f32_causal(const float *q, int q_ld, const float *k, int k_ld,
                                       const float *v, int v_ld, float *out, int out_ld,
                                       float *scratch, int T, int Hq, int Hkv, int head_dim,
                                       float scale, hipStream_t s) {
    const int g = Hq / Hkv;
    dim3 grid((unsigned)((T + 255) / 256), (unsigned)T, (unsigned)Hq);
    k_gqa_scores_causal<<<grid, 256, 0, s>>>(q, q_ld, k, k_ld, scratch, T, T, Hq, g, head_dim);
    vk_softmax_rows(scratch, Hq * T, T, scale, s);
    dim3 grid2((unsigned)((head_dim + 255) / 256), (unsigned)T, (unsigned)Hq);
    k_gqa_out<<<grid2, 256, 0, s>>>(v, v_ld, scratch, out, out_ld, T, T, Hq, g, head_dim);
}

/* ggml_gelu_erf on f32 inputs. */
__device__ __forceinline__ float gelu_erf(float x) {
    return 0.5f * x * (1.0f + erff(x * 0.70710678118654752440084436210484f));
}

__global__ void k_bias_gelu_erf_bf16(const float *x, const float *b, uint16_t *y, int rows,
                                     int cols) {
    const int64_t i = (int64_t)blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= (int64_t)rows * cols)
        return;
    y[i] = f2bf(gelu_erf(x[i] + b[i % cols]));
}

extern "C" void vk_bias_gelu_erf_bf16(const float *x, const float *b, uint16_t *y, int rows,
                                      int cols, hipStream_t s) {
    k_bias_gelu_erf_bf16<<<nblk((int64_t)rows * cols, 256), 256, 0, s>>>(x, b, y, rows, cols);
}

/*
 * k_layernorm without the affine part, then the DiT modulation
 * (xn + xn * scale) + shift (scale / shift NULL: xn), to bf16. The product
 * and the two sums are rounded separately, as ggml's separate ops are.
 */
__global__ void k_ln_mod_bf16(const float *x, const float *scale_v, const float *shift_v,
                              uint16_t *y, int cols, float eps) {
    const float *xr = x + (int64_t)blockIdx.x * cols;
    float sum = 0.f;
    for (int c = threadIdx.x; c < cols; c += blockDim.x)
        sum += xr[c];
    const float mean = block_sum(sum) / (float)cols;
    float var = 0.f;
    for (int c = threadIdx.x; c < cols; c += blockDim.x) {
        const float d = xr[c] - mean;
        var += d * d;
    }
    var = block_sum(var) / (float)cols;
    const float sc = 1.0f / sqrtf(var + eps);
    for (int c = threadIdx.x; c < cols; c += blockDim.x) {
        float v = __fmul_rn(xr[c] - mean, sc);
        if (scale_v)
            v = __fadd_rn(__fadd_rn(v, __fmul_rn(v, scale_v[c])), shift_v[c]);
        y[(int64_t)blockIdx.x * cols + c] = f2bf(v);
    }
}

extern "C" void vk_ln_mod_bf16(const float *x, const float *scale, const float *shift, uint16_t *y,
                               int rows, int cols, float eps, hipStream_t s) {
    k_ln_mod_bf16<<<rows, 256, 0, s>>>(x, scale, shift, y, cols, eps);
}

__global__ void k_residual_add(float *y, int ldy, const float *x, int ldx, const float *b, int rows,
                               int cols) {
    const int64_t i = (int64_t)blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= (int64_t)rows * cols)
        return;
    const int r = (int)(i / cols), c = (int)(i % cols);
    const float v = x[(int64_t)r * ldx + c];
    float *d = y + (int64_t)r * ldy + c;
    *d = *d + (b ? v + b[c] : v);
}

extern "C" void vk_residual_add(float *y, int ldy, const float *x, int ldx, const float *b,
                                int rows, int cols, hipStream_t s) {
    k_residual_add<<<nblk((int64_t)rows * cols, 256), 256, 0, s>>>(y, ldy, x, ldx, b, rows, cols);
}

__global__ void k_gather_rows_bf16(const float *src, int src_ld, const int32_t *idx, uint16_t *dst,
                                   int dst_ld, int n, int cols) {
    const int64_t i = (int64_t)blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= (int64_t)n * cols)
        return;
    const int r = (int)(i / cols), c = (int)(i % cols);
    dst[(int64_t)r * dst_ld + c] = f2bf(src[(int64_t)idx[r] * src_ld + c]);
}

extern "C" void vk_gather_rows_bf16(const float *src, int src_ld, const int32_t *idx,
                                    uint16_t *dst, int dst_ld, int n, int cols, hipStream_t s) {
    k_gather_rows_bf16<<<nblk((int64_t)n * cols, 256), 256, 0, s>>>(src, src_ld, idx, dst, dst_ld,
                                                                   n, cols);
}

__global__ void k_scatter_rows(const float *src, int src_ld, const int32_t *idx, float *dst,
                               int dst_ld, int n, int cols, int add) {
    const int64_t i = (int64_t)blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= (int64_t)n * cols)
        return;
    const int r = (int)(i / cols), c = (int)(i % cols);
    float *d = dst + (int64_t)idx[r] * dst_ld + c;
    const float v = src[(int64_t)r * src_ld + c];
    *d = add ? *d + v : v;
}

extern "C" void vk_scatter_rows(const float *src, int src_ld, const int32_t *idx, float *dst,
                                int dst_ld, int n, int cols, int add, hipStream_t s) {
    k_scatter_rows<<<nblk((int64_t)n * cols, 256), 256, 0, s>>>(src, src_ld, idx, dst, dst_ld, n,
                                                               cols, add);
}

/*
 * One block per (TQ query rows, head, batch copy), 256 threads. The q tile
 * and the TQ x S score rows (Sp = S rounded up to 4, zero past S) sit in
 * LDS. Scores: work item (KS keys, group of 8 q rows); two keys share each
 * q read once there are enough items (vision, 256 keys: 87 -> 50 us), one
 * keeps short tiles spread over the block. A wave normalizes one row at a
 * time (softmax(scale * scores) as k_softmax_rows). Then each thread sums
 * p . v down the keys, four at a time, for 2 dims x PR rows with float2 v
 * reads (pv2; vision 85 -> 62 us) or 1 dim x RPG rows. Every score and
 * output is the same sum in all these splits. QKL: below 512 score work
 * items the item is (two keys, one q row), lane = row, so a half-wave shares
 * its keys; q and score rows are padded by 4 floats against bank conflicts
 * (GR00T N1.7's LM at 148 tokens 48 -> 37 us, the DiT's 41 queries 9 -> 7).
 */
template <int D, int TQ, int QKL>
__global__ void __launch_bounds__(256)
k_attn_f32(const float *__restrict__ q, int q_ld, const float *__restrict__ k, int k_ld,
           const float *__restrict__ v, int v_ld, uint16_t *__restrict__ out, int out_ld, int T,
           int S, int g, float scale, int causal, int64_t zq, int64_t zk, int64_t zo, int pv2) {
    extern __shared__ float sm[];
    constexpr int RQ = 8, NRG = TQ / RQ, DQ = QKL ? D + 4 : D;
    const int Sp = ((S + 3) & ~3) + (QKL ? 4 : 0);
    float *qs = sm, *sc = sm + TQ * DQ;
    const int t0 = blockIdx.x * TQ, h = blockIdx.y, tid = threadIdx.x;
    const int hk = h / g, nr = min(TQ, T - t0);
    q += blockIdx.z * zq + (int64_t)h * D;
    k += blockIdx.z * zk + (int64_t)hk * D;
    v += blockIdx.z * zk + (int64_t)hk * D;
    out += blockIdx.z * zo + (int64_t)h * D;
    for (int i = tid; i < TQ * D; i += 256) {
        const int r = i / D;
        qs[r * DQ + i % D] = r < nr ? q[(int64_t)(t0 + r) * q_ld + i % D] : 0.f;
    }
    __syncthreads();
    const int s_end = causal ? min(S, t0 + nr) : S, s_pad = (s_end + 3) & ~3;
    auto scores = [&](auto ks_c) {
        constexpr int KS = decltype(ks_c)::value;
        const int nks = s_pad / KS;
        for (int w = tid; w < nks * NRG; w += 256) {
            const int s0 = (w % nks) * KS, rg = w / nks;
            float acc[KS][RQ];
            const float *kr[KS];
#pragma unroll
            for (int j = 0; j < KS; ++j) {
                kr[j] = k + (int64_t)min(s0 + j, s_end - 1) * k_ld;
#pragma unroll
                for (int r = 0; r < RQ; ++r)
                    acc[j][r] = 0.f;
            }
            const float *qg = qs + rg * RQ * DQ;
#pragma unroll 4
            for (int d = 0; d < D; d += 4) {
                float4 kv[KS];
#pragma unroll
                for (int j = 0; j < KS; ++j)
                    kv[j] = *reinterpret_cast<const float4 *>(kr[j] + d);
#pragma unroll
                for (int r = 0; r < RQ; ++r) {
                    const float4 qv = *reinterpret_cast<const float4 *>(qg + r * DQ + d);
#pragma unroll
                    for (int j = 0; j < KS; ++j)
                        acc[j][r] += qv.x * kv[j].x + qv.y * kv[j].y + qv.z * kv[j].z + qv.w * kv[j].w;
                }
            }
#pragma unroll
            for (int j = 0; j < KS; ++j)
#pragma unroll
                for (int r = 0; r < RQ; ++r)
                    sc[(rg * RQ + r) * Sp + s0 + j] = s0 + j < s_end ? acc[j][r] : 0.f;
        }
    };
    if constexpr (QKL) {
        for (int w = tid; w < TQ * (s_pad / 2); w += 256) {
            const int r = w % TQ, s0 = w / TQ * 2;
            const float *kr0 = k + (int64_t)min(s0, s_end - 1) * k_ld;
            const float *kr1 = k + (int64_t)min(s0 + 1, s_end - 1) * k_ld;
            const float *qr = qs + r * DQ;
            float a0 = 0.f, a1 = 0.f;
#pragma unroll 4
            for (int d = 0; d < D; d += 4) {
                const float4 qv = *reinterpret_cast<const float4 *>(qr + d);
                const float4 k0 = *reinterpret_cast<const float4 *>(kr0 + d);
                const float4 k1 = *reinterpret_cast<const float4 *>(kr1 + d);
                a0 += qv.x * k0.x + qv.y * k0.y + qv.z * k0.z + qv.w * k0.w;
                a1 += qv.x * k1.x + qv.y * k1.y + qv.z * k1.z + qv.w * k1.w;
            }
            sc[r * Sp + s0] = s0 < s_end ? a0 : 0.f;
            sc[r * Sp + s0 + 1] = s0 + 1 < s_end ? a1 : 0.f;
        }
    } else if (s_pad * NRG >= 512) {
        scores(std::integral_constant<int, 2>{});
    } else {
        scores(std::integral_constant<int, 1>{});
    }
    __syncthreads();
    const int wave = tid / VLA_WAVE, lane = tid % VLA_WAVE, nw = 256 / VLA_WAVE;
    for (int r = wave; r < nr; r += nw) {
        float *row = sc + r * Sp;
        const int lim = causal ? min(S, t0 + r + 1) : S;
        float mx = -INFINITY;
        for (int s = lane; s < lim; s += VLA_WAVE)
            mx = fmaxf(mx, row[s] * scale);
        mx = wave_max(mx);
        float sum = 0.f;
        for (int s = lane; s < lim; s += VLA_WAVE) {
            const float e = expf(row[s] * scale - mx);
            row[s] = e;
            sum += e;
        }
        const float inv = 1.0f / wave_sum(sum);
        for (int s = lane; s < lim; s += VLA_WAVE)
            row[s] *= inv;
        for (int s = lim + lane; s < s_pad; s += VLA_WAVE)
            row[s] = 0.f;
    }
    __syncthreads();
    const int last = s_end - 1;
    if (pv2) {
        constexpr int PR = (TQ * D / 2 + 255) / 256 > 2 ? (TQ * D / 2 + 255) / 256 : 2;
        const int dp = tid % (D / 2), r0 = tid / (D / 2) * PR;
        if (r0 >= nr || tid >= D / 2 * ((TQ + PR - 1) / PR))
            return;
        float2 acc[PR];
#pragma unroll
        for (int i = 0; i < PR; ++i)
            acc[i] = make_float2(0.f, 0.f);
        const float *vc = v + dp * 2;
#pragma unroll 2
        for (int s = 0; s < s_pad; s += 4) {
            const float2 v0 = *reinterpret_cast<const float2 *>(vc + (int64_t)s * v_ld);
            const float2 v1 = *reinterpret_cast<const float2 *>(vc + (int64_t)min(s + 1, last) * v_ld);
            const float2 v2 = *reinterpret_cast<const float2 *>(vc + (int64_t)min(s + 2, last) * v_ld);
            const float2 v3 = *reinterpret_cast<const float2 *>(vc + (int64_t)min(s + 3, last) * v_ld);
#pragma unroll
            for (int i = 0; i < PR; ++i)
                if (r0 + i < TQ) {
                    const float4 p = *reinterpret_cast<const float4 *>(sc + (r0 + i) * Sp + s);
                    acc[i].x += p.x * v0.x + p.y * v1.x + p.z * v2.x + p.w * v3.x;
                    acc[i].y += p.x * v0.y + p.y * v1.y + p.z * v2.y + p.w * v3.y;
                }
        }
#pragma unroll
        for (int i = 0; i < PR; ++i)
            if (r0 + i < nr) {
                uint16_t *o = out + (int64_t)(t0 + r0 + i) * out_ld + dp * 2;
                o[0] = f2bf(acc[i].x);
                o[1] = f2bf(acc[i].y);
            }
        return;
    }
    constexpr int NG = 256 / D, RPG = (TQ + NG - 1) / NG;
    const int d = tid % D, rg = tid / D, r0 = rg * RPG;
    if (rg >= NG || r0 >= nr)
        return;
    float acc[RPG];
#pragma unroll
    for (int i = 0; i < RPG; ++i)
        acc[i] = 0.f;
    const float *vc = v + d;
#pragma unroll 2
    for (int s = 0; s < s_pad; s += 4) {
        /* rows past s_end have p = 0; clamp so they read a valid (finite) v */
        const float v0 = vc[(int64_t)s * v_ld], v1 = vc[(int64_t)min(s + 1, last) * v_ld];
        const float v2 = vc[(int64_t)min(s + 2, last) * v_ld];
        const float v3 = vc[(int64_t)min(s + 3, last) * v_ld];
#pragma unroll
        for (int i = 0; i < RPG; ++i)
            if (r0 + i < TQ) {
                const float4 p = *reinterpret_cast<const float4 *>(sc + (r0 + i) * Sp + s);
                acc[i] += p.x * v0 + p.y * v1 + p.z * v2 + p.w * v3;
            }
    }
#pragma unroll
    for (int i = 0; i < RPG; ++i)
        if (r0 + i < nr)
            out[(int64_t)(t0 + r0 + i) * out_ld + d] = f2bf(acc[i]);
}

/* map -1 picks the score mapping, 0 / 1 force it (QKL; tests compare the two) */
static int attn_f32(const float *q, int q_ld, const float *k, int k_ld, const float *v, int v_ld,
                    uint16_t *out, int out_ld, int T, int S, int Hq, int Hkv, int head_dim,
                    float scale, int causal, int batch, int64_t zq, int64_t zk, int64_t zo,
                    int map, hipStream_t s) {
    if (T <= 0 || S <= 0 || Hq % Hkv || (causal && S != T) || q_ld % 4 || k_ld % 4 ||
        ((uintptr_t)k & 15) || zk % 4 || head_dim % 4)
        return -1;
    /*
     * 16 query rows while the scores fit: on gfx1151 faster than 8, 32 (vision,
     * 179 vs 199 us) and one 48-row tile for the DiT's 41 queries (9.7 vs 13.8 us)
     */
    const int Sp = (S + 3) & ~3;
    const int tq = Sp <= 448 ? 16 : 8;
    /* where (keys, 8 rows) items would take one key each in every block */
    const int qkl = map >= 0 ? map : tq == 16 && Sp * (tq / 8) < 512;
    if (qkl && tq != 16)
        return -1;
    const size_t lds = (size_t)tq * (head_dim + Sp + (qkl ? 8 : 0)) * sizeof(float);
    if (lds > 60 * 1024)
        return -1;
    const dim3 grid((unsigned)((T + tq - 1) / tq), (unsigned)Hq, (unsigned)batch);
    const int g = Hq / Hkv;
    const int pv2 = v_ld % 2 == 0 && zk % 2 == 0 && ((uintptr_t)v & 7) == 0;
#define ATT(DD, TT, QL)                                                                     \
    k_attn_f32<DD, TT, QL><<<grid, 256, lds, s>>>(q, q_ld, k, k_ld, v, v_ld, out, out_ld, T, \
                                                  S, g, scale, causal, zq, zk, zo, pv2)
#define ATT3(DD) \
    if (qkl) ATT(DD, 16, 1); else if (tq == 16) ATT(DD, 16, 0); else ATT(DD, 8, 0)
    if (head_dim == 32) ATT3(32);
    else if (head_dim == 48) ATT3(48);
    else if (head_dim == 64) ATT3(64);
    else if (head_dim == 128) ATT3(128);
    else return -1;
#undef ATT3
#undef ATT
    return hipGetLastError() == hipSuccess ? 0 : -1;
}

extern "C" int vk_attn_f32(const float *q, int q_ld, const float *k, int k_ld, const float *v,
                           int v_ld, uint16_t *out, int out_ld, int T, int S, int Hq, int Hkv,
                           int head_dim, float scale, int causal, int batch, int64_t zq,
                           int64_t zk, int64_t zo, hipStream_t s) {
    return attn_f32(q, q_ld, k, k_ld, v, v_ld, out, out_ld, T, S, Hq, Hkv, head_dim, scale,
                    causal, batch, zq, zk, zo, -1, s);
}

extern "C" int vk_attn_f32_map(int map, const float *q, int q_ld, const float *k, int k_ld,
                               const float *v, int v_ld, uint16_t *out, int out_ld, int T, int S,
                               int Hq, int Hkv, int head_dim, float scale, int causal, int batch,
                               int64_t zq, int64_t zk, int64_t zo, hipStream_t s) {
    return attn_f32(q, q_ld, k, k_ld, v, v_ld, out, out_ld, T, S, Hq, Hkv, head_dim, scale,
                    causal, batch, zq, zk, zo, map, s);
}

/* ---- TurboVLA (vla.cpp src/models/turbovla.cpp) ---- */

/* k_px_to_chw with (x - mean[c]) / std[c] in place of [-1, 1]. */
__global__ void k_px_to_chw_norm(const uint8_t *rgb, const float *rgbf, const int *is_f32,
                                 float *chw, int side, float m0, float m1, float m2, float s0,
                                 float s1, float s2) {
    const int64_t n = (int64_t)side * side;
    const int64_t i = (int64_t)blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= 3 * n)
        return;
    const int c = (int)(i / n);
    const int64_t px = i % n;
    const float x = *is_f32 ? rgbf[px * 3 + c] : (float)rgb[px * 3 + c] / 255.0f;
    const float mean = c == 0 ? m0 : (c == 1 ? m1 : m2);
    const float sd = c == 0 ? s0 : (c == 1 ? s1 : s2);
    chw[i] = (x - mean) / sd;
}

extern "C" void vk_px_to_chw_norm(const uint8_t *rgb, const float *rgbf, const int *is_f32,
                                  float *chw, int side, const float mean[3], const float sd[3],
                                  hipStream_t s) {
    const int64_t n = 3 * (int64_t)side * side;
    k_px_to_chw_norm<<<nblk(n, 256), 256, 0, s>>>(rgb, rgbf, is_f32, chw, side, mean[0], mean[1],
                                                  mean[2], sd[0], sd[1], sd[2]);
}

/*
 * Probabilities of one (query row, head): scale * q.k + mask over all S keys
 * (a wave per key, lanes along the head), the exact softmax, written to
 * p[(h * T + t) * S + s]. mask row t starts at mask + t * mask_ld.
 */
__global__ void k_attn_probs(const float *q, int q_ld, const float *k, int k_ld,
                             const float *mask, int mask_ld, float *p, int T, int S, int hd,
                             float scale) {
    extern __shared__ float sm[];
    float *qs = sm, *sc = sm + hd;
    const int t = blockIdx.x, h = blockIdx.y;
    const int lane = threadIdx.x % VLA_WAVE, w = threadIdx.x / VLA_WAVE;
    const int nw = blockDim.x / VLA_WAVE;
    const float *qr = q + (int64_t)t * q_ld + h * hd;
    for (int d = threadIdx.x; d < hd; d += blockDim.x)
        qs[d] = qr[d];
    __syncthreads();
    float lmax = -INFINITY;
    /* four keys per pass so their loads overlap; each key's sum is unchanged */
    for (int j0 = w; j0 < S; j0 += 4 * nw) {
        float acc[4];
#pragma unroll
        for (int u = 0; u < 4; ++u) {
            const int j = j0 + u * nw;
            acc[u] = 0.f;
            if (j < S) {
                const float *kr = k + (int64_t)j * k_ld + h * hd;
                for (int d = lane; d < hd; d += VLA_WAVE)
                    acc[u] = fmaf(qs[d], kr[d], acc[u]);
            }
        }
#pragma unroll
        for (int u = 0; u < 4; ++u) {
            const int j = j0 + u * nw;
            if (j >= S)
                break;
            float x = wave_sum(acc[u]) * scale;
            if (mask)
                x += mask[(int64_t)t * mask_ld + j];
            if (lane == 0)
                sc[j] = x;
            lmax = fmaxf(lmax, x);
        }
    }
    const float m = block_max(lmax);
    float lsum = 0.f;
    for (int j = threadIdx.x; j < S; j += blockDim.x) {
        const float e = expf(sc[j] - m);
        sc[j] = e;
        lsum += e;
    }
    const float inv = 1.0f / block_sum(lsum);
    float *pr = p + ((int64_t)h * T + t) * S;
    for (int j = threadIdx.x; j < S; j += blockDim.x)
        pr[j] = sc[j] * inv;
}

/*
 * out[t][h * hd + d] = sum_s p[h][t][s] v[s][h * hd + d]: a block per (16
 * columns, head, 16 query rows), the rows' probabilities staged in LDS, each
 * thread one (row, column), keys in order. BF16 writes the output as bf16.
 */
template <bool BF16>
__global__ void k_attn_pv(const float *p, const float *v, int v_ld, void *out, int out_ld, int T,
                          int S, int hd) {
    extern __shared__ float ps[];
    const int h = blockIdx.y, t0 = blockIdx.z * 16, d = blockIdx.x * 16 + threadIdx.x % 16;
    const int r = threadIdx.x / 16;
    const int nt = T - t0 < 16 ? T - t0 : 16;
    for (int i = threadIdx.x; i < nt * S; i += blockDim.x)
        ps[i] = p[((int64_t)h * T + t0) * S + i];
    __syncthreads();
    if (d >= hd || r >= nt)
        return;
    float acc = 0.f;
    const float *vc = v + h * hd + d;
    const float *pr = ps + r * S;
#pragma unroll 8
    for (int j = 0; j < S; ++j)
        acc = fmaf(pr[j], vc[(int64_t)j * v_ld], acc);
    const int64_t o = (int64_t)(t0 + r) * out_ld + h * hd + d;
    if (BF16)
        ((uint16_t *)out)[o] = f2bf(acc);
    else
        ((float *)out)[o] = acc;
}

static int attn_small(const float *q, int q_ld, const float *k, int k_ld, const float *v,
                      int v_ld, const float *mask, int mask_ld, void *out, int bf16, int out_ld,
                      int T, int S, int H, int hd, float scale, float *ws, size_t ws_floats,
                      hipStream_t s) {
    const size_t lds1 = (size_t)(hd + S) * sizeof(float), lds2 = (size_t)16 * S * sizeof(float);
    if (T < 1 || S < 1 || hd < 1 || lds1 > 60 * 1024 || lds2 > 60 * 1024 ||
        (size_t)H * T * S > ws_floats)
        return -1;
    k_attn_probs<<<dim3(T, H), 256, lds1, s>>>(q, q_ld, k, k_ld, mask, mask_ld, ws, T, S, hd,
                                               scale);
    const dim3 g((hd + 15) / 16, H, (T + 15) / 16);
    if (bf16)
        k_attn_pv<true><<<g, 256, lds2, s>>>(ws, v, v_ld, out, out_ld, T, S, hd);
    else
        k_attn_pv<false><<<g, 256, lds2, s>>>(ws, v, v_ld, out, out_ld, T, S, hd);
    return hipGetLastError() == hipSuccess ? 0 : -1;
}

extern "C" int vk_attn_small_f32(const float *q, int q_ld, const float *k, int k_ld,
                                 const float *v, int v_ld, const float *mask, int mask_ld,
                                 float *out, int out_ld, int T, int S, int H, int hd, float scale,
                                 float *ws, size_t ws_floats, hipStream_t s) {
    return attn_small(q, q_ld, k, k_ld, v, v_ld, mask, mask_ld, out, 0, out_ld, T, S, H, hd,
                      scale, ws, ws_floats, s);
}

extern "C" int vk_attn_small_f32_bf16out(const float *q, int q_ld, const float *k, int k_ld,
                                         const float *v, int v_ld, const float *mask, int mask_ld,
                                         uint16_t *out, int out_ld, int T, int S, int H, int hd,
                                         float scale, float *ws, size_t ws_floats, hipStream_t s) {
    return attn_small(q, q_ld, k, k_ld, v, v_ld, mask, mask_ld, out, 1, out_ld, T, S, H, hd,
                      scale, ws, ws_floats, s);
}

/* x = gelu_erf(x) in place over [rows][cols] at row stride ld. */
__global__ void k_gelu_erf_f32(float *x, int rows, int cols, int ld) {
    const int64_t i = (int64_t)blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= (int64_t)rows * cols)
        return;
    float *p = x + (i / cols) * ld + i % cols;
    *p = gelu_erf(*p);
}

extern "C" void vk_gelu_erf_f32(float *x, int rows, int cols, int ld, hipStream_t s) {
    k_gelu_erf_f32<<<nblk((int64_t)rows * cols, 256), 256, 0, s>>>(x, rows, cols, ld);
}

/* x = gelu_tanh(x) in place over [rows][cols] at row stride ld. */
__global__ void k_gelu_tanh_f32(float *x, int rows, int cols, int ld) {
    const int64_t i = (int64_t)blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= (int64_t)rows * cols)
        return;
    float *p = x + (i / cols) * ld + i % cols;
    *p = gelu_tanh(*p);
}

extern "C" void vk_gelu_tanh_f32(float *x, int rows, int cols, int ld, hipStream_t s) {
    k_gelu_tanh_f32<<<nblk((int64_t)rows * cols, 256), 256, 0, s>>>(x, rows, cols, ld);
}

__global__ void k_mul_cols(float *x, const float *s, int rows, int cols) {
    const int64_t i = (int64_t)blockIdx.x * blockDim.x + threadIdx.x;
    if (i < (int64_t)rows * cols)
        x[i] *= s[i % cols];
}

extern "C" void vk_mul_cols(float *x, const float *scale, int rows, int cols, hipStream_t stream) {
    k_mul_cols<<<nblk((int64_t)rows * cols, 256), 256, 0, stream>>>(x, scale, rows, cols);
}

__global__ void k_affine_cols(float *x, const float *s, const float *b, int rows, int cols) {
    const int64_t i = (int64_t)blockIdx.x * blockDim.x + threadIdx.x;
    if (i < (int64_t)rows * cols)
        x[i] = x[i] * s[i % cols] + b[i % cols];
}

extern "C" void vk_affine_cols(float *x, const float *scale, const float *b, int rows, int cols,
                               hipStream_t stream) {
    k_affine_cols<<<nblk((int64_t)rows * cols, 256), 256, 0, stream>>>(x, scale, b, rows, cols);
}

__global__ void k_res_gate(float *x, const float *y, const float *g, int rows, int cols) {
    const int64_t i = (int64_t)blockIdx.x * blockDim.x + threadIdx.x;
    if (i < (int64_t)rows * cols)
        x[i] += y[i] * g[i % cols];
}

extern "C" void vk_res_gate(float *x, const float *y, const float *g, int rows, int cols,
                            hipStream_t s) {
    k_res_gate<<<nblk((int64_t)rows * cols, 256), 256, 0, s>>>(x, y, g, rows, cols);
}

/*
 * Per row: x += y * g when y is given (k_res_gate), then
 * yb = bf16(rmsnorm(x) * w * (1 + scale) + shift) (k_rmsnorm, k_modulate,
 * k_f32_to_bf16), the same per-element arithmetic as those kernels in sequence.
 */
__global__ void k_res_rmsnorm_mod(float *x, const float *y, const float *g, const float *w,
                                  const float *scale, const float *shift, uint16_t *yb, int cols,
                                  float eps) {
    float *xr = x + (int64_t)blockIdx.x * cols;
    const float *yr = y ? y + (int64_t)blockIdx.x * cols : nullptr;
    float ss = 0.f;
    for (int c = threadIdx.x; c < cols; c += blockDim.x) {
        float v = xr[c];
        if (yr) {
            v += yr[c] * g[c];
            xr[c] = v;
        }
        ss += v * v;
    }
    ss = block_sum(ss);
    const float sc = 1.0f / sqrtf(ss / (float)cols + eps);
    for (int c = threadIdx.x; c < cols; c += blockDim.x) {
        const float n = (xr[c] * sc) * w[c];
        yb[(int64_t)blockIdx.x * cols + c] = f2bf(n * (1.0f + scale[c]) + shift[c]);
    }
}

extern "C" void vk_res_rmsnorm_mod_bf16(float *x, const float *y, const float *g, const float *w,
                                        const float *scale, const float *shift, uint16_t *yb,
                                        int rows, int cols, float eps, hipStream_t s) {
    k_res_rmsnorm_mod<<<rows, 256, 0, s>>>(x, y, g, w, scale, shift, yb, cols, eps);
}

__global__ void k_modulate(float *x, const float *scale, const float *shift, int rows, int cols) {
    const int64_t i = (int64_t)blockIdx.x * blockDim.x + threadIdx.x;
    if (i < (int64_t)rows * cols)
        x[i] = x[i] * (1.0f + scale[i % cols]) + shift[i % cols];
}

extern "C" void vk_modulate(float *x, const float *scale, const float *shift, int rows, int cols,
                            hipStream_t s) {
    k_modulate<<<nblk((int64_t)rows * cols, 256), 256, 0, s>>>(x, scale, shift, rows, cols);
}

/* x = tanh(x) in place, contiguous. */
__global__ void k_tanh_f32(float *x, int64_t n) {
    const int64_t i = (int64_t)blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n)
        x[i] = tanhf(x[i]);
}

extern "C" void vk_tanh_f32(float *x, int64_t n, hipStream_t s) {
    k_tanh_f32<<<nblk(n, 256), 256, 0, s>>>(x, n);
}

/* y = base + (acc + b) * gamma, [rows][cols] contiguous; y may alias base. */
__global__ void k_bias_gate_res(float *y, const float *base, const float *acc, const float *b,
                                const float *gamma, int rows, int cols) {
    const int64_t i = (int64_t)blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= (int64_t)rows * cols)
        return;
    const int c = (int)(i % cols);
    y[i] = base[i] + (acc[i] + b[c]) * gamma[c];
}

extern "C" void vk_bias_gate_res(float *y, const float *base, const float *acc, const float *b,
                                 const float *gamma, int rows, int cols, hipStream_t s) {
    k_bias_gate_res<<<nblk((int64_t)rows * cols, 256), 256, 0, s>>>(y, base, acc, b, gamma, rows,
                                                                    cols);
}

/* ---- VLA-Adapter (vla.cpp src/models/vla_adapter.cpp) ---- */

/*
 * VLA-Adapter's head RoPE (vla.cpp's rope_pairwise): a half-split frequency
 * table with an interleaved rotation, rot[2i] = -x[2i+1], rot[2i+1] = x[2i],
 * dst = (x * cs + rot * sn) * scale per head of hd, cs / sn [T][hd] by row.
 */
__global__ void k_rope_pairwise(const float *src, int src_ld, float *dst, int dst_ld,
                                const float *cs, const float *sn, int T, int H, int hd,
                                float scale) {
    const int64_t i = (int64_t)blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= (int64_t)T * H * hd)
        return;
    const int m = (int)(i % hd);
    const int h = (int)((i / hd) % H);
    const int t = (int)(i / ((int64_t)hd * H));
    const float *x = src + (int64_t)t * src_ld + h * hd;
    const float rot = (m & 1) ? x[m - 1] : -x[m + 1];
    const float y = __fadd_rn(__fmul_rn(x[m], cs[(int64_t)t * hd + m]),
                              __fmul_rn(rot, sn[(int64_t)t * hd + m]));
    dst[(int64_t)t * dst_ld + h * hd + m] = scale == 1.0f ? y : y * scale;
}

extern "C" void vk_rope_pairwise(const float *src, int src_ld, float *dst, int dst_ld,
                                 const float *cs, const float *sn, int T, int H, int hd,
                                 float scale, hipStream_t s) {
    const int64_t n = (int64_t)T * H * hd;
    k_rope_pairwise<<<nblk(n, 256), 256, 0, s>>>(src, src_ld, dst, dst_ld, cs, sn, T, H, hd,
                                                 scale);
}

/* x = max(x, 0) in place over [rows][cols] at row stride ld. */
__global__ void k_relu_f32(float *x, int rows, int cols, int ld) {
    const int64_t i = (int64_t)blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= (int64_t)rows * cols)
        return;
    float *p = x + (i / cols) * ld + i % cols;
    *p = fmaxf(*p, 0.0f);
}

extern "C" void vk_relu_f32(float *x, int rows, int cols, int ld, hipStream_t s) {
    k_relu_f32<<<nblk((int64_t)rows * cols, 256), 256, 0, s>>>(x, rows, cols, ld);
}

/* ---- LingBot-VLA-V2 (upstream lingbotvla/models/vla/lingbot_vla) ---- */

__device__ __forceinline__ float bf16_round(float f) {
    return __uint_as_float((uint32_t)f2bf(f) << 16);
}

/*
 * Qwen2TokenMoeBlock's sigmoid router, one block per row: s = sigmoid(logit),
 * top_k experts by s + bias (first index wins a tie), weight s / (sum + 1e-20)
 * * scaling rounded to bf16; the other experts get 0.
 */
__global__ void k_moe_route_sigmoid(const float *lg, const float *bias, float *w, int E, int k,
                                    float scaling) {
    __shared__ float sc[64], ch[64];
    const int r = blockIdx.x, e = threadIdx.x;
    if (e < E) {
        const float s = 1.0f / (1.0f + expf(-lg[(int64_t)r * E + e]));
        sc[e] = s;
        ch[e] = s + bias[e];
    }
    __syncthreads();
    if (e != 0)
        return;
    int sel[8];
    float sum = 0.f;
    for (int j = 0; j < k; ++j) {
        int b = -1;
        for (int i = 0; i < E; ++i) {
            bool used = false;
            for (int q = 0; q < j; ++q)
                used |= sel[q] == i;
            if (!used && (b < 0 || ch[i] > ch[b]))
                b = i;
        }
        sel[j] = b;
        sum += sc[b];
    }
    float *wr = w + (int64_t)r * E;
    for (int i = 0; i < E; ++i)
        wr[i] = 0.f;
    for (int j = 0; j < k; ++j)
        wr[sel[j]] = bf16_round(sc[sel[j]] / (sum + 1e-20f) * scaling);
}

extern "C" void vk_moe_route_sigmoid(const float *logits, const float *bias, float *w, int rows,
                                     int E, int top_k, float scaling, hipStream_t s) {
    k_moe_route_sigmoid<<<rows, 64, 0, s>>>(logits, bias, w, E, top_k, scaling);
}

__global__ void k_silu_mul_route_bf16(const float *gu, const float *w, uint16_t *y, int rows,
                                      int E, int inter) {
    const int64_t i = (int64_t)blockIdx.x * blockDim.x + threadIdx.x;
    const int64_t ei = (int64_t)E * inter;
    if (i >= (int64_t)rows * ei)
        return;
    const int64_t r = i / ei, c = i % ei;
    const float wt = w[r * E + c / inter];
    if (wt == 0.f) {
        y[i] = 0;
        return;
    }
    const float g = gu[r * 2 * ei + c], u = gu[r * 2 * ei + ei + c];
    y[i] = f2bf(silu(g) * u * wt);
}

extern "C" void vk_silu_mul_route_bf16(const float *gu, const float *w, uint16_t *y, int rows,
                                       int E, int inter, hipStream_t s) {
    const int64_t n = (int64_t)rows * E * inter;
    k_silu_mul_route_bf16<<<nblk(n, 256), 256, 0, s>>>(gu, w, y, rows, E, inter);
}

__global__ void k_euler_bf16(float *x, const float *v, int64_t n, float dt) {
    const int64_t i = (int64_t)blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n)
        x[i] = bf16_round(x[i] + bf16_round(dt * bf16_round(v[i])));
}

extern "C" void vk_euler_bf16(float *x, const float *v, int64_t n, float dt, hipStream_t s) {
    k_euler_bf16<<<nblk(n, 256), 256, 0, s>>>(x, v, n, dt);
}

/* ---- X-VLA (Embodied.cpp models/xvla.cpp) ---- */

__global__ void k_im2col_tok_bf16(const float *__restrict__ x, int H, int W, int C, int k,
                                  int stride, int pad, int Ho, int Wo, uint16_t *__restrict__ out,
                                  int Kp, int64_t n) {
    const int64_t i = (int64_t)blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= n)
        return;
    const int64_t row = i / Kp;
    const int col = (int)(i % Kp);
    float val = 0.f;
    if (col < k * k * C) {
        const int c = col % C, kk = col / C, ky = kk / k, kx = kk % k;
        const int ox = (int)(row % Wo), oy = (int)(row / Wo % Ho), v = (int)(row / ((int64_t)Wo * Ho));
        const int iy = oy * stride - pad + ky, ix = ox * stride - pad + kx;
        if (iy >= 0 && iy < H && ix >= 0 && ix < W)
            val = x[(((int64_t)v * H + iy) * W + ix) * C + c];
    }
    out[i] = f2bf(val);
}

extern "C" void vk_im2col_tok_bf16(const float *x, int V, int H, int W, int C, int k, int stride,
                                   int pad, int Ho, int Wo, uint16_t *out, int Kp, hipStream_t s) {
    const int64_t n = (int64_t)V * Ho * Wo * Kp;
    k_im2col_tok_bf16<<<nblk(n, 256), 256, 0, s>>>(x, H, W, C, k, stride, pad, Ho, Wo, out, Kp, n);
}

__global__ void k_dwconv3_res(const float *__restrict__ x, const float *__restrict__ w,
                              const float *__restrict__ b, float *__restrict__ y, int H, int W,
                              int C, int64_t n) {
    const int64_t i = (int64_t)blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= n)
        return;
    const int c = (int)(i % C);
    const int64_t p = i / C;
    const int px = (int)(p % W), py = (int)(p / W % H);
    const int64_t img = p / ((int64_t)W * H) * H * W;
    float acc = 0.f;
#pragma unroll
    for (int ky = 0; ky < 3; ++ky) {
        const int iy = py + ky - 1;
        if (iy < 0 || iy >= H)
            continue;
#pragma unroll
        for (int kx = 0; kx < 3; ++kx) {
            const int ix = px + kx - 1;
            if (ix >= 0 && ix < W)
                acc += w[c * 9 + ky * 3 + kx] * x[(img + (int64_t)iy * W + ix) * C + c];
        }
    }
    y[i] = x[i] + (acc + b[c]);
}

extern "C" void vk_dwconv3_res(const float *x, const float *w, const float *b, float *y, int V,
                               int H, int W, int C, hipStream_t s) {
    const int64_t n = (int64_t)V * H * W * C;
    k_dwconv3_res<<<nblk(n, 256), 256, 0, s>>>(x, w, b, y, H, W, C, n);
}

__global__ void k_win_gather_bf16(const uint16_t *__restrict__ src, const int32_t *__restrict__ idx,
                                  uint16_t *__restrict__ dst, int L, int lpad, int C, int64_t n) {
    const int64_t i = (int64_t)blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= n)
        return;
    const int c = (int)(i % C);
    const int64_t vr = i / C;
    const int r = (int)(vr % lpad), v = (int)(vr / lpad);
    const int t = idx[r];
    dst[i] = t < 0 ? (uint16_t)0 : src[((int64_t)v * L + t) * C + c];
}

extern "C" void vk_win_gather_bf16(const uint16_t *src, const int32_t *idx, uint16_t *dst, int V,
                                   int L, int lpad, int C, hipStream_t s) {
    const int64_t n = (int64_t)V * lpad * C;
    k_win_gather_bf16<<<nblk(n, 256), 256, 0, s>>>(src, idx, dst, L, lpad, C, n);
}

__global__ void k_win_scatter_add(const float *__restrict__ src, const int32_t *__restrict__ idx,
                                  float *__restrict__ x, int L, int lpad, int C, int64_t n) {
    const int64_t i = (int64_t)blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= n)
        return;
    const int c = (int)(i % C);
    const int64_t vr = i / C;
    const int r = (int)(vr % lpad), v = (int)(vr / lpad);
    const int t = idx[r];
    if (t >= 0)
        x[((int64_t)v * L + t) * C + c] += src[i];
}

extern "C" void vk_win_scatter_add(const float *src, const int32_t *idx, float *x, int V, int L,
                                   int lpad, int C, hipStream_t s) {
    const int64_t n = (int64_t)V * lpad * C;
    k_win_scatter_add<<<nblk(n, 256), 256, 0, s>>>(src, idx, x, L, lpad, C, n);
}

/*
 * One block per (group, view). Scores: thread (i = tid / 8, 4 keys from
 * (tid % 8) * 4) sums over the L tokens in LDS tiles of 64; a lane per row
 * normalizes; then every thread produces output channels of whole rows.
 */
__global__ void __launch_bounds__(256)
k_chan_attn32(const float *__restrict__ qkv, int ld, uint16_t *__restrict__ out, int L, int C,
              float scale) {
    __shared__ float qs[64][33], ks[64][33], p[32][33];
    const int g = blockIdx.x, v = blockIdx.y, tid = threadIdx.x;
    const float *base = qkv + (int64_t)v * L * ld + g * 32;
    const int i = tid / 8, j0 = (tid % 8) * 4;
    float acc[4] = { 0.f, 0.f, 0.f, 0.f };
    for (int l0 = 0; l0 < L; l0 += 64) {
        for (int e = tid; e < 64 * 32; e += 256) {
            const int r = e / 32, d = e % 32, l = l0 + r;
            qs[r][d] = l < L ? base[(int64_t)l * ld + d] : 0.f;
            ks[r][d] = l < L ? base[(int64_t)l * ld + C + d] : 0.f;
        }
        __syncthreads();
        for (int r = 0; r < 64; ++r) {
            const float qv = qs[r][i];
#pragma unroll
            for (int jj = 0; jj < 4; ++jj)
                acc[jj] += qv * ks[r][j0 + jj];
        }
        __syncthreads();
    }
#pragma unroll
    for (int jj = 0; jj < 4; ++jj)
        p[i][j0 + jj] = acc[jj] * scale;
    __syncthreads();
    if (tid < 32) {
        float mx = -INFINITY, sum = 0.f;
        for (int j = 0; j < 32; ++j)
            mx = fmaxf(mx, p[tid][j]);
        for (int j = 0; j < 32; ++j) {
            const float e = expf(p[tid][j] - mx);
            p[tid][j] = e;
            sum += e;
        }
        const float inv = 1.0f / sum;
        for (int j = 0; j < 32; ++j)
            p[tid][j] *= inv;
    }
    __syncthreads();
    for (int e = tid; e < L * 32; e += 256) {
        const int l = e / 32, ii = e % 32;
        const float *vr = base + (int64_t)l * ld + 2 * C;
        float s = 0.f;
#pragma unroll 8
        for (int j = 0; j < 32; ++j)
            s += p[ii][j] * vr[j];
        out[((int64_t)v * L + l) * C + g * 32 + ii] = f2bf(s);
    }
}

extern "C" void vk_chan_attn32(const float *qkv, int ld, uint16_t *out, int V, int L, int C,
                               float scale, hipStream_t s) {
    k_chan_attn32<<<dim3((unsigned)(C / 32), (unsigned)V), 256, 0, s>>>(qkv, ld, out, L, C, scale);
}

__global__ void k_xvla_feats(const float *__restrict__ x, const float *__restrict__ pe,
                             const float *__restrict__ tmp, uint16_t *__restrict__ y, int P,
                             int D) {
    const int d = blockIdx.x * blockDim.x + threadIdx.x, v = blockIdx.y;
    if (d >= D)
        return;
    const float *xv = x + (int64_t)v * P * D;
    uint16_t *yv = y + (int64_t)v * (P + 1) * D;
    const float inv = 1.0f / (float)P;
    float sum = 0.f;
    for (int p = 0; p < P; ++p) {
        const float val = (xv[(int64_t)p * D + d] + pe[(int64_t)p * D + d]) + tmp[d];
        sum += val * inv;
        yv[(int64_t)(p + 1) * D + d] = f2bf(val);
    }
    yv[d] = f2bf(sum);
}

extern "C" void vk_xvla_feats(const float *x, const float *pe, const float *tmp, uint16_t *y,
                              int V, int P, int D, hipStream_t s) {
    k_xvla_feats<<<dim3((unsigned)((D + 255) / 256), (unsigned)V), 256, 0, s>>>(x, pe, tmp, y, P, D);
}

__global__ void k_xvla_tokens(const float *__restrict__ noise, const float *__restrict__ prev,
                              const float *__restrict__ prop, const float *__restrict__ temb,
                              float *__restrict__ y, int A, int Da, int Dp, int Dt, float t, int g0,
                              int g1) {
    const int W = Da + Dp + Dt;
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= A * W)
        return;
    const int a = i / W, c = i % W;
    float val;
    if (c < Da)
        val = c == g0 || c == g1 ? 0.f : noise[a * Da + c] * t + prev[a * Da + c] * (1.0f - t);
    else if (c < Da + Dp)
        val = prop[c - Da];
    else
        val = temb[c - Da - Dp];
    y[i] = val;
}

extern "C" void vk_xvla_tokens(const float *noise, const float *prev, const float *prop,
                               const float *temb, float *y, int A, int Da, int Dp, int Dt, float t,
                               int g0, int g1, hipStream_t s) {
    const int n = A * (Da + Dp + Dt);
    k_xvla_tokens<<<nblk(n, 256), 256, 0, s>>>(noise, prev, prop, temb, y, A, Da, Dp, Dt, t, g0, g1);
}
