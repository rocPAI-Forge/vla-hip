/* LingBot-VA device kernels (see wam.h). bf16 rounding follows the upstream
 * PyTorch bf16 model: a rounding wherever a tensor is materialised in bf16,
 * f32 in between. */
#include <hip/hip_runtime.h>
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
                                int Lp, float scale) {
    __shared__ float red[BS];
    size_t row = blockIdx.x; /* (h, n) */
    const float *sr = S + row * L;
    uint16_t *pr = P + row * Lp;
    for (int l = L + threadIdx.x; l < Lp; l += BS) pr[l] = 0; /* the P V GEMM reads 16-k steps */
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

/* ---- bf16 GEMM on WMMA: Y[T][N] = act(bf16(X[T][K] W[N][K]^T + b)), bf16 out ----
 * BM x BN block tile, one wave per WM x WN sub-tile, BK-deep LDS stages with the next
 * stage's global loads issued before this stage's MMAs. Needs K % 32 == 0 and 16-byte
 * aligned rows. */
typedef unsigned v4u __attribute__((ext_vector_type(4)));
typedef short v16s __attribute__((ext_vector_type(16)));
typedef float v8f __attribute__((ext_vector_type(8)));

/* A lane's 16 operand values: its own 8 k from LDS, the other 8 from the opposite lane
 * half (v_permlanex16); lanes 16-31 end with k 8..15 then 0..7. */
__device__ __forceinline__ v16s wam_x16(v4u mine) {
    v4u other;
#pragma unroll
    for (int i = 0; i < 4; ++i) {
        unsigned u;
        asm volatile("" : "=v"(u));
        other[i] = __builtin_amdgcn_permlanex16(u, mine[i], 0x76543210u, 0xfedcba98u, false, false);
    }
    return __builtin_bit_cast(v16s, __builtin_shufflevector(mine, other, 0, 1, 2, 3, 4, 5, 6, 7));
}

__device__ __forceinline__ v16s wam_lds16(const uint16_t *p, int lane) {
    return wam_x16(*reinterpret_cast<const v4u *>(p + (lane & 16) / 2));
}

template <int BM, int BN, int WM, int WN>
__global__ void __launch_bounds__((BM / WM) * (BN / WN) * 32)
k_wam_gemm(const uint16_t *__restrict__ W, int ldw, const uint16_t *__restrict__ X, int ldx,
           const uint16_t *__restrict__ bias, uint16_t *__restrict__ Y, int ldy, int N, int K,
           int T, int act, float *__restrict__ ws) {
    constexpr int BK = 32;
    constexpr int NT = (BM / WM) * (BN / WN) * 32;
    constexpr int LDK = BK + 8;
    constexpr int WCOLS = BN / WN;
    constexpr int FM = WM / 16, FN = WN / 16;
    constexpr int TPR = BK / 8, RPP = NT / TPR;
    constexpr int AV = (BM + RPP - 1) / RPP, BV = (BN + RPP - 1) / RPP;

    __shared__ __align__(16) uint16_t as[2][BM * LDK];
    __shared__ __align__(16) uint16_t bs[2][BN * LDK];
    const int tid = threadIdx.x, wave = tid >> 5, lane = tid & 31;
    const int wr = wave / WCOLS, wc = wave % WCOLS;
    const int r0 = blockIdx.x * BM, n0 = blockIdx.y * BN;
    const int lr = tid / TPR, lk = (tid % TPR) * 8;
    auto in_a = [&](int v) { return BM % RPP == 0 || v < AV - 1 || lr + RPP * v < BM; };
    auto in_b = [&](int v) { return BN % RPP == 0 || v < BV - 1 || lr + RPP * v < BN; };
    const v4u *ag[AV];
    const v4u *bg[BV];
#pragma unroll
    for (int v = 0; v < AV; ++v)
        ag[v] = reinterpret_cast<const v4u *>(X + (size_t)min(r0 + lr + RPP * v, T - 1) * ldx + lk);
#pragma unroll
    for (int v = 0; v < BV; ++v)
        bg[v] = reinterpret_cast<const v4u *>(W + (size_t)min(n0 + lr + RPP * v, N - 1) * ldw + lk);

    v8f acc[FM][FN];
#pragma unroll
    for (int i = 0; i < FM; ++i)
#pragma unroll
        for (int j = 0; j < FN; ++j) acc[i][j] = (v8f){};

    /* split-K: blockIdx.z takes k tiles [kz, kz + nk) and parks its f32 partial in ws */
    const int nkt = K / BK, nz = gridDim.z;
    const int kz = (int)((long)nkt * blockIdx.z / nz);
    const int nk = (int)((long)nkt * (blockIdx.z + 1) / nz) - kz;
    /* k start staggered per column tile (see k_wam_gemm_stream); the row tiles of one
     * column tile (adjacent in the grid) stay in step and share the weight tile in L2 */
    const int k0 = (int)((blockIdx.y * 13u) % (unsigned)nk);
    v4u ra[AV], rb[BV];
#pragma unroll
    for (int v = 0; v < AV; ++v) ra[v] = ag[v][(kz + k0) * BK / 8];
#pragma unroll
    for (int v = 0; v < BV; ++v) rb[v] = bg[v][(kz + k0) * BK / 8];
    for (int kt = 0; kt < nk; ++kt) {
        const int buf = kt & 1;
#pragma unroll
        for (int v = 0; v < AV; ++v)
            if (in_a(v)) *reinterpret_cast<v4u *>(&as[buf][(lr + RPP * v) * LDK + lk]) = ra[v];
#pragma unroll
        for (int v = 0; v < BV; ++v)
            if (in_b(v)) *reinterpret_cast<v4u *>(&bs[buf][(lr + RPP * v) * LDK + lk]) = rb[v];
        __syncthreads();
        if (kt + 1 < nk) {
            int kn = k0 + kt + 1;
            kn = kn >= nk ? kn - nk : kn;
#pragma unroll
            for (int v = 0; v < AV; ++v) ra[v] = ag[v][(kz + kn) * BK / 8];
#pragma unroll
            for (int v = 0; v < BV; ++v) rb[v] = bg[v][(kz + kn) * BK / 8];
        }
#pragma unroll
        for (int kk = 0; kk < BK; kk += 16) {
            v16s fa[FM], fb[FN];
#pragma unroll
            for (int i = 0; i < FM; ++i)
                fa[i] = wam_lds16(&as[buf][(wr * WM + i * 16 + (lane & 15)) * LDK + kk], lane);
#pragma unroll
            for (int j = 0; j < FN; ++j)
                fb[j] = wam_lds16(&bs[buf][(wc * WN + j * 16 + (lane & 15)) * LDK + kk], lane);
#pragma unroll
            for (int i = 0; i < FM; ++i)
#pragma unroll
                for (int j = 0; j < FN; ++j)
                    acc[i][j] = __builtin_amdgcn_wmma_f32_16x16x16_bf16_w32(fa[i], fb[j], acc[i][j]);
        }
    }

    const int col = lane & 15, row0 = r0 + wr * WM + (lane >> 4);
    if (nz > 1) {
        float *wz = ws + (size_t)blockIdx.z * T * N;
#pragma unroll
        for (int i = 0; i < FM; ++i)
#pragma unroll
            for (int j = 0; j < FN; ++j) {
                const int n = n0 + wc * WN + j * 16 + col;
                if (n >= N) continue;
#pragma unroll
                for (int e = 0; e < 8; ++e) {
                    const int row = row0 + i * 16 + 2 * e;
                    if (row < T) wz[(size_t)row * N + n] = acc[i][j][e];
                }
            }
        return;
    }
#pragma unroll
    for (int i = 0; i < FM; ++i)
#pragma unroll
        for (int j = 0; j < FN; ++j) {
            const int n = n0 + wc * WN + j * 16 + col;
            if (n >= N) continue;
            const float b = bfv(bias[n]);
#pragma unroll
            for (int e = 0; e < 8; ++e) {
                const int row = row0 + i * 16 + 2 * e;
                if (row >= T) continue;
                float v = bfv(fbv(acc[i][j][e] + b));
                if (act == 1) {
                    float u = v + 0.044715f * v * v * v;
                    v = bfv(fbv(0.5f * v * (1.0f + tanhf(0.7978845608028654f * u))));
                } else if (act == 2) {
                    v = bfv(fbv(v / (1.0f + expf(-v))));
                }
                Y[(size_t)row * ldy + n] = fbv(v);
            }
        }
}

/* Small T (<= 16 RF rows): weight streaming. A block owns 16 output columns; its KS waves
 * take interleaved 32-wide K slices (U in flight each), summed in wave order through LDS
 * (deterministic). Operands come straight from global memory: each lane reads only its
 * own 8 k of a 16-k step (lanes 16-31 the upper 8) and takes the rest from the opposite
 * lane half, so a row's 64 bytes per step are read once. Blocks start at staggered slabs:
 * K = 14336 rows are 7 x 4 KB, so equal offsets would hit one DRAM channel set. */
template <int RF, int KS, int U>
__global__ void __launch_bounds__(KS * 32)
k_wam_gemm_stream(const uint16_t *__restrict__ W, int ldw, const uint16_t *__restrict__ X,
                  int ldx, const uint16_t *__restrict__ bias, uint16_t *__restrict__ Y, int ldy,
                  int N, int K, int T, int act) {
    constexpr int KW = 32;
    __shared__ float red[KS][RF * 16][16];
    const int wave = threadIdx.x >> 5, lane = threadIdx.x & 31;
    const int n0 = blockIdx.x * 16;
    const int half = (lane >> 4) * 8;
    const uint16_t *wp = W + (size_t)min(n0 + (lane & 15), N - 1) * ldw + half;
    const uint16_t *xp[RF];
#pragma unroll
    for (int f = 0; f < RF; ++f) xp[f] = X + (size_t)min(f * 16 + (lane & 15), T - 1) * ldx + half;
    v8f acc[RF];
#pragma unroll
    for (int f = 0; f < RF; ++f) acc[f] = (v8f){};
    const int nslab = (K + KS * KW - 1) / (KS * KW);
    const int rot = (int)((blockIdx.x * 7u) % (unsigned)nslab);
    for (int it = 0; it < nslab; it += U) {
        v4u wb[U][2];
        int ks[U];
#pragma unroll
        for (int u = 0; u < U; ++u) {
            int sl = it + u + rot;
            sl = sl >= nslab ? sl - nslab : sl;
            ks[u] = (it + u < nslab) ? sl * KS * KW + wave * KW : K;
            if (ks[u] < K) {
                wb[u][0] = *reinterpret_cast<const v4u *>(wp + ks[u]);
                wb[u][1] = *reinterpret_cast<const v4u *>(wp + ks[u] + 16);
            }
        }
#pragma unroll
        for (int u = 0; u < U; ++u) {
            if (ks[u] >= K) continue;
#pragma unroll
            for (int h = 0; h < 2; ++h) {
                const v16s fb = wam_x16(wb[u][h]);
#pragma unroll
                for (int f = 0; f < RF; ++f) {
                    const v16s fa = wam_x16(*reinterpret_cast<const v4u *>(xp[f] + ks[u] + 16 * h));
                    acc[f] = __builtin_amdgcn_wmma_f32_16x16x16_bf16_w32(fa, fb, acc[f]);
                }
            }
        }
    }
#pragma unroll
    for (int f = 0; f < RF; ++f)
#pragma unroll
        for (int e = 0; e < 8; ++e) red[wave][f * 16 + 2 * e + (lane >> 4)][lane & 15] = acc[f][e];
    __syncthreads();
    for (int idx = threadIdx.x; idx < RF * 16 * 16; idx += KS * 32) {
        const int r = idx / 16, c = idx % 16, n = n0 + c;
        if (r >= T || n >= N) continue;
        float sum = red[0][r][c];
#pragma unroll
        for (int w = 1; w < KS; ++w) sum += red[w][r][c];
        float v = bfv(fbv(sum + bfv(bias[n])));
        if (act == 1) {
            float u = v + 0.044715f * v * v * v;
            v = bfv(fbv(0.5f * v * (1.0f + tanhf(0.7978845608028654f * u))));
        } else if (act == 2) {
            v = bfv(fbv(v / (1.0f + expf(-v))));
        }
        Y[(size_t)r * ldy + n] = fbv(v);
    }
}

/* ---- attention GEMMs on WMMA (operands straight from global / L2) ---- */

/* S[h][n][l] = sum_d Q[n][h DH + d] K[l][h DH + d]. A wave owns 16 rows by 64 keys: the Q
 * rows' 8 operands are loaded once, each key tile's 8 are loaded before the previous tile's
 * MMAs run. */
template <int NW>
__global__ void __launch_bounds__(NW * 32)
k_attn_qk(const uint16_t *__restrict__ Q, const uint16_t *__restrict__ K, float *__restrict__ S,
          int N, int L, int D) {
    constexpr int FT = 4;
    const int wave = threadIdx.x >> 5, lane = threadIdx.x & 31;
    const int h = blockIdx.z, n0 = blockIdx.y * 16, l0 = (blockIdx.x * NW + wave) * 16 * FT;
    if (l0 >= L) return;
    const int half = (lane >> 4) * 8, r = lane & 15;
    const uint16_t *qp = Q + (size_t)min(n0 + r, N - 1) * D + h * DH + half;
    v4u qa[DH / 16];
#pragma unroll
    for (int k = 0; k < DH / 16; ++k) qa[k] = *reinterpret_cast<const v4u *>(qp + 16 * k);
    v4u kb[2][DH / 16];
    auto load_k = [&](int t, v4u *dst) {
        const uint16_t *kp = K + (size_t)min(l0 + 16 * t + r, L - 1) * D + h * DH + half;
#pragma unroll
        for (int k = 0; k < DH / 16; ++k) dst[k] = *reinterpret_cast<const v4u *>(kp + 16 * k);
    };
    load_k(0, kb[0]);
#pragma unroll
    for (int t = 0; t < FT; ++t) {
        if (t + 1 < FT) load_k(t + 1, kb[(t + 1) & 1]);
        v8f acc = (v8f){};
#pragma unroll
        for (int k = 0; k < DH / 16; ++k)
            acc = __builtin_amdgcn_wmma_f32_16x16x16_bf16_w32(wam_x16(qa[k]), wam_x16(kb[t & 1][k]), acc);
        const int l = l0 + 16 * t + r;
        if (l < L) {
#pragma unroll
            for (int e = 0; e < 8; ++e) {
                const int n = n0 + 2 * e + (lane >> 4);
                if (n < N) S[((size_t)h * N + n) * L + l] = acc[e];
            }
        }
    }
}

/* O_j[n][h DH + d] = sum_{l in key block j} P[h][n][l] VT[h DH + d][l], f32, for every block
 * j at once (blockIdx.z = j H + h). 16 waves: 4 value groups of 32 by KS = 4 key slices; a
 * wave keeps 2 accumulators sharing the P operand and loads the next k step before this
 * step's MMAs; the slices are summed in order through LDS. P rows have stride Lp; P and
 * VT are zero in [L, Lp). */
__global__ void __launch_bounds__(512)
k_attn_pv(const uint16_t *__restrict__ P, const uint16_t *__restrict__ VT, float *__restrict__ O,
          int N, int L, int Lp, int D, int H) {
    constexpr int FD = 2, KS = 4;
    __shared__ float red[KS][16][DH];
    const int wave = threadIdx.x >> 5, lane = threadIdx.x & 31;
    const int dg = wave & 3, ks = wave >> 2;
    const int h = blockIdx.z % H, j = blockIdx.z / H;
    const int n0 = blockIdx.y * 16, d0 = dg * 16 * FD;
    const int lo = j * WAM_KVB, kb = (min(L, lo + WAM_KVB) - lo + 15) & ~15;
    const int steps = kb / 16, per = (steps + KS - 1) / KS;
    const int k_begin = min(steps, ks * per) * 16, k_end = min(steps, (ks + 1) * per) * 16;
    const int half = (lane >> 4) * 8, r = lane & 15;
    const uint16_t *pp = P + ((size_t)h * N + min(n0 + r, N - 1)) * Lp + lo + half;
    const uint16_t *vp[FD];
#pragma unroll
    for (int f = 0; f < FD; ++f) vp[f] = VT + (size_t)(h * DH + d0 + 16 * f + r) * Lp + lo + half;
    v8f acc[FD];
#pragma unroll
    for (int f = 0; f < FD; ++f) acc[f] = (v8f){};
    v4u pa[2], vb[2][FD];
    if (k_begin < k_end) {
        pa[0] = *reinterpret_cast<const v4u *>(pp + k_begin);
#pragma unroll
        for (int f = 0; f < FD; ++f) vb[0][f] = *reinterpret_cast<const v4u *>(vp[f] + k_begin);
    }
    for (int k = k_begin, c = 0; k < k_end; k += 16, c ^= 1) {
        if (k + 16 < k_end) {
            pa[c ^ 1] = *reinterpret_cast<const v4u *>(pp + k + 16);
#pragma unroll
            for (int f = 0; f < FD; ++f) vb[c ^ 1][f] = *reinterpret_cast<const v4u *>(vp[f] + k + 16);
        }
        const v16s a = wam_x16(pa[c]);
#pragma unroll
        for (int f = 0; f < FD; ++f)
            acc[f] = __builtin_amdgcn_wmma_f32_16x16x16_bf16_w32(a, wam_x16(vb[c][f]), acc[f]);
    }
#pragma unroll
    for (int f = 0; f < FD; ++f)
#pragma unroll
        for (int e = 0; e < 8; ++e) red[ks][2 * e + (lane >> 4)][d0 + 16 * f + r] = acc[f][e];
    __syncthreads();
    float *oj = O + (size_t)j * N * D;
    for (int idx = threadIdx.x; idx < 16 * DH; idx += 512) {
        const int rr = idx / DH, d = idx % DH, n = n0 + rr;
        if (n >= N) continue;
        float sum = red[0][rr][d];
#pragma unroll
        for (int w = 1; w < KS; ++w) sum += red[w][rr][d];
        oj[(size_t)n * D + h * DH + d] = sum;
    }
}

/* VT[b][c][l] = pool[b][valid[l]][c] for l < L, 0 for L <= l < Lp (32 x 32 tiles via LDS). */
__global__ void k_gather_vt(const uint16_t *__restrict__ pool, const int *__restrict__ valid,
                            uint16_t *__restrict__ VT, int L, int Lp, int cap, int D) {
    __shared__ uint16_t tile[32][33];
    const int b = blockIdx.z, l0 = blockIdx.x * 32, c0 = blockIdx.y * 32;
    const int tx = threadIdx.x, ty = threadIdx.y; /* 32 x 8 */
    for (int i = ty; i < 32; i += 8) {
        const int l = l0 + i;
        tile[i][tx] = l < L ? pool[((size_t)b * cap + valid[l]) * D + c0 + tx] : 0;
    }
    __syncthreads();
    for (int i = ty; i < 32; i += 8) {
        const int l = l0 + tx;
        if (l < Lp) VT[((size_t)b * D + c0 + i) * Lp + l] = tile[tx][i];
    }
}

/* VT[c][l] = V[l][c] for a [L][D] matrix (the prompt's values, once per episode). */
__global__ void k_transpose(const uint16_t *__restrict__ V, uint16_t *__restrict__ VT, int L, int D) {
    __shared__ uint16_t tile[32][33];
    const int l0 = blockIdx.x * 32, c0 = blockIdx.y * 32;
    const int tx = threadIdx.x, ty = threadIdx.y;
    for (int i = ty; i < 32; i += 8)
        if (l0 + i < L) tile[i][tx] = V[(size_t)(l0 + i) * D + c0 + tx];
    __syncthreads();
    for (int i = ty; i < 32; i += 8)
        if (l0 + tx < L) VT[(size_t)(c0 + i) * L + l0 + tx] = tile[tx][i];
}

/* Sums the split-K partials in z order, then bias and activation as k_wam_gemm. */
__global__ void k_wam_splitk(const float *__restrict__ ws, int nz, const uint16_t *__restrict__ bias,
                             uint16_t *__restrict__ Y, int ldy, int T, int N, int act) {
    const size_t i = (size_t)blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= (size_t)T * N) return;
    float sum = ws[i];
    for (int z = 1; z < nz; ++z) sum += ws[(size_t)z * T * N + i];
    float v = bfv(fbv(sum + bfv(bias[i % N])));
    if (act == 1) {
        float u = v + 0.044715f * v * v * v;
        v = bfv(fbv(0.5f * v * (1.0f + tanhf(0.7978845608028654f * u))));
    } else if (act == 2) {
        v = bfv(fbv(v / (1.0f + expf(-v))));
    }
    Y[(i / N) * ldy + i % N] = fbv(v);
}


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

int wam_gemm_ld(const uint16_t *W, int ldw, const uint16_t *X, int ldx, const uint16_t *bias,
                uint16_t *Y, int ldy, int T, int K, int N, int act, hipStream_t s) {
    if (K % 32 != 0 || ldw % 8 != 0 || ldx % 8 != 0) return -1;
    const int nb = (N + 15) / 16;
    if (T <= 16) {
        k_wam_gemm_stream<1, 8, 4><<<nb, 256, 0, s>>>(W, ldw, X, ldx, bias, Y, ldy, N, K, T, act);
    } else if (T <= 32) {
        k_wam_gemm_stream<2, 8, 4><<<nb, 256, 0, s>>>(W, ldw, X, ldx, bias, Y, ldy, N, K, T, act);
    } else if (T <= 64) {
        k_wam_gemm_stream<4, 8, 2><<<nb, 256, 0, s>>>(W, ldw, X, ldx, bias, Y, ldy, N, K, T, act);
    } else {
        /* too few output tiles for 40 CUs with a long K: split K (deterministic reduce) */
        int tiles = ((T + 127) / 128) * ((N + 127) / 128);
        int nz = (tiles < 80 && K >= 8192) ? 4 : 1;
        static float *ws;
        static size_t ws_n;
        if (nz > 1 && ws_n < (size_t)nz * T * N) {
            if (ws) (void)hipFree(ws);
            ws_n = (size_t)nz * T * N;
            if (hipMalloc(&ws, ws_n * 4) != hipSuccess) {
                ws = NULL;
                ws_n = 0;
                return -1;
            }
        }
        dim3 g((T + 127) / 128, (N + 127) / 128, nz);
        k_wam_gemm<128, 128, 64, 32><<<g, 256, 0, s>>>(W, ldw, X, ldx, bias, Y, ldy, N, K, T, act, ws);
        if (nz > 1) {
            size_t tot = (size_t)T * N;
            k_wam_splitk<<<(unsigned)((tot + 255) / 256), 256, 0, s>>>(ws, nz, bias, Y, ldy, T, N, act);
        }
    }
    return 0;
}

int wam_gemm(const uint16_t *W, const uint16_t *X, const uint16_t *bias, uint16_t *Y, int T, int K,
             int N, int act, hipStream_t s) {
    return wam_gemm_ld(W, K, X, K, bias, Y, N, T, K, N, act, s);
}

void wam_gather_vt(const uint16_t *pool, const int *valid, uint16_t *VT, int B, int L, int Lp,
                   int cap, int D, hipStream_t s) {
    dim3 g((Lp + 31) / 32, D / 32, B), t(32, 8);
    k_gather_vt<<<g, t, 0, s>>>(pool, valid, VT, L, Lp, cap, D);
}

void wam_transpose(const uint16_t *V, uint16_t *VT, int L, int D, hipStream_t s) {
    dim3 g((L + 31) / 32, D / 32), t(32, 8);
    k_transpose<<<g, t, 0, s>>>(V, VT, L, D);
}

int wam_attention(const uint16_t *Q, const uint16_t *K, const uint16_t *VT, uint16_t *out, float *S,
                  uint16_t *P, float *O32, float *stat, int N, int L, int D, int H, hipStream_t s) {
    const int nb = (L + WAM_KVB - 1) / WAM_KVB, Lp = WAM_LPAD(L);
    if (nb > WAM_MAXB) {
        fprintf(stderr, "wam_attention: %d keys exceed %d blocks\n", L, WAM_MAXB);
        return -1;
    }
    dim3 gq((L + 127) / 128, (N + 15) / 16, H);
    k_attn_qk<2><<<gq, 64, 0, s>>>(Q, K, S, N, L, D);
    float *stat_m = stat, *stat_s = stat + (size_t)H * N * WAM_MAXB;
    k_softmax_flash<<<H * N, BS, 0, s>>>(S, P, stat_m, stat_s, L, Lp, 1.0f / sqrtf((float)DH));
    dim3 gp(1, (N + 15) / 16, H * nb);
    k_attn_pv<<<gp, 512, 0, s>>>(P, VT, O32, N, L, Lp, D, H);
    dim3 g(N, H);
    k_flash_combine<<<g, DH, 0, s>>>(O32, stat_m, stat_s, out, N, D, nb);
    return 0;
}

} /* extern "C" */
