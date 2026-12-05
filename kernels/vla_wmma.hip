/*
 * Tensor-core paths: bf16 GEMM and fp16 flash attention on rocWMMA, plus a
 * register-tiled f32 GEMM. The WMMA kernels assume the RDNA3 wave32 accumulator
 * layout (element i of a 16x16 f32 fragment is row 2*i + (lane >> 4), column
 * lane & 15); on other targets the launchers return -1 and callers fall back.
 */
#include "vla_kernels.h"

#include <hip/hip_fp16.h>
#include <hip/hip_runtime.h>
#include <math.h>
#include <stdint.h>
#include <stdlib.h>

#include <type_traits>

#if VLA_WAVE == 32
#include <rocwmma/rocwmma.hpp>
#define VLA_HAVE_WMMA 1
#else
#define VLA_HAVE_WMMA 0
#endif

__device__ __forceinline__ uint16_t f2bf_w(float f) {
    const uint32_t u = __float_as_uint(f);
    if ((u & 0x7fffffffu) > 0x7f800000u)
        return (uint16_t)((u >> 16) | 64);
    return (uint16_t)((u + (0x7fffu + ((u >> 16) & 1u))) >> 16);
}

/* Same math as k_bias_gelu_bf16 in vla_kernels.hip. */
__device__ __forceinline__ float gelu_w(float x, int fp16_lut) {
    const float k = 0.79788456080286535587989211986876f;
    if (fp16_lut) {
        if (x <= -10.0f)
            return 0.0f;
        if (x >= 10.0f)
            return x;
        const float h = __half2float(__float2half_rn(x));
        return __half2float(__float2half_rn(0.5f * h * (1.0f + tanhf(k * h * (1.0f + 0.044715f * h * h)))));
    }
    return 0.5f * x * (1.0f + tanhf(k * x * (1.0f + 0.044715f * x * x)));
}

/* Same math as silu in vla_kernels.hip. */
__device__ __forceinline__ float silu_w(float x) {
    return x / (1.0f + expf(-x));
}

#if VLA_HAVE_WMMA
namespace wm = rocwmma;
typedef wm::bfloat16_t wbf16;
typedef wm::float16_t wf16;

/*
 * Y[T][N] (+)= X[T][K] . W[N][K]^T. One block owns RF*16 rows by NF*16 columns;
 * its KS waves take interleaved 16-wide K slices (so together they stream whole
 * 128-byte weight lines) and are summed in a fixed order through LDS.
 */
template <int RF, int NF, int KS>
__global__ void __launch_bounds__(KS * 32)
k_gemm_bf16_wmma(const uint16_t *__restrict__ W, const uint16_t *__restrict__ X, int ldx,
                 float *__restrict__ Y, int ldy, int N, int K, int T, float beta) {
    __shared__ float red[KS][RF * 16][NF * 16];
    const int wave = threadIdx.x >> 5;
    const int n0 = blockIdx.x * NF * 16;
    const int r0 = blockIdx.y * RF * 16;
    const int nrf = min(RF, (T - r0 + 15) / 16);

    wm::fragment<wm::accumulator, 16, 16, 16, float> acc[RF][NF];
#pragma unroll
    for (int f = 0; f < RF; ++f)
#pragma unroll
        for (int j = 0; j < NF; ++j)
            wm::fill_fragment(acc[f][j], 0.0f);

    const wbf16 *wp = reinterpret_cast<const wbf16 *>(W) + (size_t)n0 * K;
    const wbf16 *xp = reinterpret_cast<const wbf16 *>(X) + (size_t)r0 * ldx;
    /* U weight slices in flight per wave: the small-T case is pure weight streaming. */
    constexpr int U = RF * NF <= 4 ? 4 : 2;
    for (int kb = wave * 16; kb < K; kb += KS * 16 * U) {
        wm::fragment<wm::matrix_b, 16, 16, 16, wbf16, wm::col_major> fb[U][NF];
#pragma unroll
        for (int u = 0; u < U; ++u) {
            const int k = kb + u * KS * 16;
            if (k < K) {
#pragma unroll
                for (int j = 0; j < NF; ++j)
                    wm::load_matrix_sync(fb[u][j], wp + (size_t)j * 16 * K + k, K);
            }
        }
#pragma unroll
        for (int u = 0; u < U; ++u) {
            const int k = kb + u * KS * 16;
            if (k >= K)
                break;
#pragma unroll
            for (int f = 0; f < RF; ++f) {
                if (f < nrf) {
                    wm::fragment<wm::matrix_a, 16, 16, 16, wbf16, wm::row_major> fa;
                    wm::load_matrix_sync(fa, xp + (size_t)f * 16 * ldx + k, ldx);
#pragma unroll
                    for (int j = 0; j < NF; ++j)
                        wm::mma_sync(acc[f][j], fa, fb[u][j], acc[f][j]);
                }
            }
        }
    }
#pragma unroll
    for (int f = 0; f < RF; ++f)
#pragma unroll
        for (int j = 0; j < NF; ++j)
            wm::store_matrix_sync(&red[wave][f * 16][j * 16], acc[f][j], NF * 16,
                                  wm::mem_row_major);
    __syncthreads();
    for (int idx = threadIdx.x; idx < RF * 16 * NF * 16; idx += KS * 32) {
        const int r = idx / (NF * 16), c = idx % (NF * 16);
        const int row = r0 + r;
        if (row >= T)
            continue;
        float sum = red[0][r][c];
#pragma unroll
        for (int w = 1; w < KS; ++w)
            sum += red[w][r][c];
        float *y = Y + (size_t)row * ldy + n0 + c;
        *y = beta != 0.0f ? *y + sum : sum;
    }
}

/*
 * LDS-tiled variant for long sequences: BM x BN block tile, one wave per
 * WM x WN sub-tile, global loads for step k+1 issued before the MMAs of step
 * k. Row tiles run fastest in the grid so concurrently resident blocks share
 * the same weight tile in L2. Needs K % BK == 0 and 16-byte aligned rows
 * (ldx % 8 == 0).
 */
typedef unsigned v4u __attribute__((ext_vector_type(4)));
typedef unsigned v8u __attribute__((ext_vector_type(8)));
typedef short v16s __attribute__((ext_vector_type(16)));
typedef float v8f __attribute__((ext_vector_type(8)));
typedef float v4f __attribute__((ext_vector_type(4)));

/*
 * One lane's 16 bf16 of a WMMA A/B operand straight from LDS: two 16-byte
 * reads instead of rocWMMA's one read plus 4 ds_swizzle per fragment. Lanes
 * 16-31 hold k 8..15 then 0..7, the order rocWMMA's swizzle produces; the
 * hardware sums the upper-half rows in that order, so keeping it keeps the
 * results bitwise identical to the rocWMMA path. Both lane halves must read
 * the same addresses (LDS broadcast): doing the swap with per-lane addresses
 * instead of v_cndmask is 1.1-1.7x slower on gfx1151.
 */
__device__ __forceinline__ v16s lds_v16(const uint16_t *p, int lane) {
    const v4u a = reinterpret_cast<const v4u *>(p)[0];
    const v4u b = reinterpret_cast<const v4u *>(p)[1];
    const bool up = lane >= 16;
    const v4u lo = up ? b : a, hi = up ? a : b;
    return __builtin_bit_cast(v16s, __builtin_shufflevector(lo, hi, 0, 1, 2, 3, 4, 5, 6, 7));
}

/*
 * Same operand as lds_v16 from half the LDS bytes: each lane reads only its
 * own 8 k (lanes 0-15 k 0..7, lanes 16-31 k 8..15) and takes the other 8 from
 * the opposite lane half with v_permlanex16, which yields lds_v16's order in
 * both halves without a select. x16_v16 starts from the lane's 8 k in registers.
 */
__device__ __forceinline__ v16s x16_v16(v4u mine) {
    v4u other;
#pragma unroll
    for (int i = 0; i < 4; ++i) {
        unsigned u;
        asm volatile("" : "=v"(u)); /* undefined old value: no copy of src into the dst */
        other[i] = __builtin_amdgcn_permlanex16(u, mine[i], 0x76543210u, 0xfedcba98u, false,
                                                false);
    }
    return __builtin_bit_cast(v16s, __builtin_shufflevector(mine, other, 0, 1, 2, 3, 4, 5, 6, 7));
}

__device__ __forceinline__ v16s lds_v16x(const uint16_t *p, int lane) {
    return x16_v16(*reinterpret_cast<const v4u *>(p + (lane & 16) / 2));
}

template <int BM, int BN, int WM, int WN, int BK = 32, int DB = 1>
__global__ void __launch_bounds__((BM / WM) * (BN / WN) * 32)
k_gemm_bf16_tiled(const uint16_t *__restrict__ W, const uint16_t *__restrict__ X, int ldx,
                  void *__restrict__ Yv, int ldy, int N, int K, int T, float beta,
                  const float *__restrict__ bias, int epi, int rot, int ldw) {
    constexpr int NT = (BM / WM) * (BN / WN) * 32;
    constexpr int LDK = BK + 8;
    constexpr int WCOLS = BN / WN;
    constexpr int FM = WM / 16, FN = WN / 16;
    constexpr int TPR = BK / 8, RPP = NT / TPR; /* threads per row, rows per pass */
    constexpr int AV = (BM + RPP - 1) / RPP, BV = (BN + RPP - 1) / RPP; /* v4u per thread */

    __shared__ __align__(16) uint16_t as[DB + 1][BM * LDK];
    __shared__ __align__(16) uint16_t bs[DB + 1][BN * LDK];
    const int tid = threadIdx.x, wave = tid >> 5, lane = tid & 31;
    const int wr = wave / WCOLS, wc = wave % WCOLS;
    const int r0 = blockIdx.x * BM, n0 = blockIdx.y * BN;

    const int lr = tid / TPR, lk = (tid % TPR) * 8;
    /* the last pass covers only part of a tile when BM / BN is not a multiple of RPP */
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
        for (int j = 0; j < FN; ++j)
            acc[i][j] = (v8f){};

    const int nk = K / BK;
    /* rot staggers the K start per block so concurrent blocks spread over channels */
    const int k0 = rot ? (int)((blockIdx.x * 7u + blockIdx.y * 13u) % (unsigned)nk) : 0;
    v4u ra[AV], rb[BV];
#pragma unroll
    for (int v = 0; v < AV; ++v) ra[v] = ag[v][k0 * BK / 8];
#pragma unroll
    for (int v = 0; v < BV; ++v) rb[v] = bg[v][k0 * BK / 8];
    for (int kt = 0; kt < nk; ++kt) {
        const int buf = DB ? kt & 1 : 0;
        if (!DB && kt)
            __syncthreads();
#pragma unroll
        for (int v = 0; v < AV; ++v)
            if (in_a(v))
                *reinterpret_cast<v4u *>(&as[buf][(lr + RPP * v) * LDK + lk]) = ra[v];
#pragma unroll
        for (int v = 0; v < BV; ++v)
            if (in_b(v))
                *reinterpret_cast<v4u *>(&bs[buf][(lr + RPP * v) * LDK + lk]) = rb[v];
        __syncthreads();
        if (kt + 1 < nk) {
            int kn = k0 + kt + 1;
            kn = kn >= nk ? kn - nk : kn;
#pragma unroll
            for (int v = 0; v < AV; ++v) ra[v] = ag[v][kn * BK / 8];
#pragma unroll
            for (int v = 0; v < BV; ++v) rb[v] = bg[v][kn * BK / 8];
        }
#pragma unroll
        for (int kk = 0; kk < BK; kk += 16) {
            v16s fa[FM], fb[FN];
#pragma unroll
            for (int i = 0; i < FM; ++i)
                fa[i] = lds_v16x(&as[buf][(wr * WM + i * 16 + (lane & 15)) * LDK + kk], lane);
#pragma unroll
            for (int j = 0; j < FN; ++j)
                fb[j] = lds_v16x(&bs[buf][(wc * WN + j * 16 + (lane & 15)) * LDK + kk], lane);
#pragma unroll
            for (int i = 0; i < FM; ++i)
#pragma unroll
                for (int j = 0; j < FN; ++j)
                    acc[i][j] = __builtin_amdgcn_wmma_f32_16x16x16_bf16_w32(fa[i], fb[j], acc[i][j]);
        }
    }

    const int col = lane & 15, rowg = lane >> 4;
    if constexpr (FN % 2 == 0) {
        if (epi == VK_EPI_GEGLU_IL16) {
            /* fragment pairs (2jj, 2jj+1) hold gate / up of the same 16 outputs */
#pragma unroll
            for (int i = 0; i < FM; ++i)
#pragma unroll
                for (int jj = 0; jj < FN / 2; ++jj) {
                    const int nb = n0 + wc * WN + jj * 32;
                    if (nb >= N)
                        continue;
                    const int c = nb / 2 + col;
#pragma unroll
                    for (int e = 0; e < 8; ++e) {
                        const int row = r0 + wr * WM + i * 16 + 2 * e + rowg;
                        if (row < T)
                            static_cast<uint16_t *>(Yv)[(size_t)row * ldy + c] = f2bf_w(
                                gelu_w(acc[i][2 * jj][e], 0) * acc[i][2 * jj + 1][e]);
                    }
                }
            return;
        }
    }
    /*
     * One loop nest per output kind, so the per-element code does not branch on
     * epi / beta: with the choice inside, the compiler read *y for every element
     * and waited on each read before the store, even at beta = 0 (512 x 4096
     * F32: +88 us per call). With beta, the 8 old values of a fragment are read
     * before any is written back.
     */
    const int row0 = r0 + wr * WM + rowg;
    auto frags = [&](auto out) {
#pragma unroll
        for (int i = 0; i < FM; ++i)
#pragma unroll
            for (int j = 0; j < FN; ++j) {
                const int n = n0 + wc * WN + j * 16 + col;
                if (n < N)
                    out(i, j, n, bias ? bias[n] : 0.0f);
            }
    };
    auto val = [&](int i, int j, int e, float b) { return bias ? acc[i][j][e] + b : acc[i][j][e]; };
    if (epi == VK_EPI_F32 && beta != 0.0f) {
        float *Y = static_cast<float *>(Yv);
        frags([&](int i, int j, int n, float b) {
            float old[8];
#pragma unroll
            for (int e = 0; e < 8; ++e) {
                const int row = row0 + i * 16 + 2 * e;
                old[e] = row < T ? Y[(size_t)row * ldy + n] : 0.0f;
            }
#pragma unroll
            for (int e = 0; e < 8; ++e) {
                const int row = row0 + i * 16 + 2 * e;
                if (row < T)
                    Y[(size_t)row * ldy + n] = old[e] + val(i, j, e, b);
            }
        });
    } else if (epi == VK_EPI_F32) {
        float *Y = static_cast<float *>(Yv);
        frags([&](int i, int j, int n, float b) {
#pragma unroll
            for (int e = 0; e < 8; ++e) {
                const int row = row0 + i * 16 + 2 * e;
                if (row < T)
                    Y[(size_t)row * ldy + n] = val(i, j, e, b);
            }
        });
    } else if (epi == VK_EPI_F16) {
        uint16_t *Y = static_cast<uint16_t *>(Yv);
        frags([&](int i, int j, int n, float b) {
#pragma unroll
            for (int e = 0; e < 8; ++e) {
                const int row = row0 + i * 16 + 2 * e;
                if (row < T) {
                    const __half hv = __float2half_rn(val(i, j, e, b));
                    Y[(size_t)row * ldy + n] = *reinterpret_cast<const uint16_t *>(&hv);
                }
            }
        });
    } else {
        uint16_t *Y = static_cast<uint16_t *>(Yv);
        const int lut = epi == VK_EPI_GELU_BF16_LUT;
        frags([&](int i, int j, int n, float b) {
#pragma unroll
            for (int e = 0; e < 8; ++e) {
                const int row = row0 + i * 16 + 2 * e;
                if (row < T)
                    Y[(size_t)row * ldy + n] = f2bf_w(gelu_w(val(i, j, e, b), lut));
            }
        });
    }
}

/*
 * T <= 64 weight-streaming GEMM: block = 16 output columns, 8 waves splitting K
 * in interleaved 16-slices (U per step). Each step issues its activation loads,
 * then the next step's weight loads, then the MMAs, so waiting on activations
 * (older in the vmcnt queue) never drains the weight prefetch.
 */
/*
 * gridDim.y > 1 splits K across blocks as well: each block parks its partial
 * tile in ws, and the last block to arrive for a column tile (counted in cnt,
 * which it resets) sums the partials in block order, so results stay
 * deterministic and the whole GEMM is one graph node.
 */
__global__ void __launch_bounds__(256)
k_gemm_bf16_stream(const uint16_t *__restrict__ W, const uint16_t *__restrict__ X, int ldx,
                   float *__restrict__ Y, int ldy, int N, int K, int T, float beta,
                   float *__restrict__ ws, unsigned *__restrict__ cnt) {
    constexpr int KS = 8, U = 2, RF = 4;
    __shared__ float red[KS][RF * 16][16];
    __shared__ int is_last;
    const int wave = threadIdx.x >> 5;
    const int n0 = blockIdx.x * 16;
    const int nrf = (T + 15) / 16;
    const int ksplit = gridDim.y;
    const wbf16 *wp = reinterpret_cast<const wbf16 *>(W) + (size_t)n0 * K;
    const wbf16 *xp = reinterpret_cast<const wbf16 *>(X);
    const int GW = KS * ksplit;
    const int STEP = GW * 16 * U;

    wm::fragment<wm::accumulator, 16, 16, 16, float> acc[RF];
#pragma unroll
    for (int f = 0; f < RF; ++f)
        wm::fill_fragment(acc[f], 0.0f);

    typedef wm::fragment<wm::matrix_b, 16, 16, 16, wbf16, wm::col_major> fragb;
    typedef wm::fragment<wm::matrix_a, 16, 16, 16, wbf16, wm::row_major> fraga;
    fragb cur[U], nxt[U];
    const int kb0 = (blockIdx.y * KS + wave) * 16;
#pragma unroll
    for (int u = 0; u < U; ++u)
        if (kb0 + u * GW * 16 < K)
            wm::load_matrix_sync(cur[u], wp + kb0 + u * GW * 16, K);

    for (int kb = kb0; kb < K; kb += STEP) {
        fraga fa[U][RF];
#pragma unroll
        for (int u = 0; u < U; ++u) {
            const int k = kb + u * GW * 16;
#pragma unroll
            for (int f = 0; f < RF; ++f)
                if (k < K && f < nrf)
                    wm::load_matrix_sync(fa[u][f], xp + (size_t)f * 16 * ldx + k, ldx);
        }
#pragma unroll
        for (int u = 0; u < U; ++u) {
            const int k = kb + STEP + u * GW * 16;
            if (k < K)
                wm::load_matrix_sync(nxt[u], wp + k, K);
        }
#pragma unroll
        for (int u = 0; u < U; ++u) {
            if (kb + u * GW * 16 >= K)
                break;
#pragma unroll
            for (int f = 0; f < RF; ++f)
                if (f < nrf)
                    wm::mma_sync(acc[f], fa[u][f], cur[u], acc[f]);
        }
#pragma unroll
        for (int u = 0; u < U; ++u)
            cur[u] = nxt[u];
    }
#pragma unroll
    for (int f = 0; f < RF; ++f)
        wm::store_matrix_sync(&red[wave][f * 16][0], acc[f], 16, wm::mem_row_major);
    __syncthreads();

    if (ksplit == 1) {
        for (int idx = threadIdx.x; idx < RF * 16 * 16; idx += KS * 32) {
            const int r = idx / 16, c = idx % 16;
            if (r >= T)
                continue;
            float sum = red[0][r][c];
#pragma unroll
            for (int w = 1; w < KS; ++w)
                sum += red[w][r][c];
            float *y = Y + (size_t)r * ldy + n0 + c;
            *y = beta != 0.0f ? *y + sum : sum;
        }
        return;
    }

    /* ws layout: [ksplit][T][N] */
    for (int idx = threadIdx.x; idx < RF * 16 * 16; idx += KS * 32) {
        const int r = idx / 16, c = idx % 16;
        if (r >= T)
            continue;
        float sum = red[0][r][c];
#pragma unroll
        for (int w = 1; w < KS; ++w)
            sum += red[w][r][c];
        ws[((size_t)blockIdx.y * T + r) * N + n0 + c] = sum;
    }
    __threadfence();
    __syncthreads();
    if (threadIdx.x == 0) {
        const unsigned old = atomicAdd(&cnt[blockIdx.x], 1u);
        is_last = old == (unsigned)ksplit - 1;
    }
    __syncthreads();
    if (!is_last)
        return;
    __threadfence();
    for (int idx = threadIdx.x; idx < T * 16; idx += KS * 32) {
        const int r = idx / 16, c = idx % 16;
        float sum = 0.0f;
        for (int b = 0; b < ksplit; ++b)
            sum += __hip_atomic_load(&ws[((size_t)b * T + r) * N + n0 + c], __ATOMIC_RELAXED,
                                     __HIP_MEMORY_SCOPE_AGENT);
        float *y = Y + (size_t)r * ldy + n0 + c;
        *y = beta != 0.0f ? *y + sum : sum;
    }
    if (threadIdx.x == 0)
        cnt[blockIdx.x] = 0;
}

/*
 * Fragment-major weights for the T <= 64 path: tile (n16, k16) of W [N][K] is
 * stored as 256 contiguous bf16, column c's 16 k-values at offset c * 16, and
 * the K/16 tiles of a column block follow each other. A wave's B operand is
 * then one contiguous 512-byte read and a block streams one contiguous range.
 */
__global__ void k_pack_bf16(const uint16_t *W, uint16_t *P, int N, int K) {
    const int64_t i = (int64_t)blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= (int64_t)N * K)
        return;
    const int kk = (int)(i % 16), c = (int)((i / 16) % 16);
    const int64_t tile = i / 256;
    const int kt = (int)(tile % (K / 16)), nt = (int)(tile / (K / 16));
    P[i] = W[(int64_t)(nt * 16 + c) * K + kt * 16 + kk];
}

/*
 * k_pack_bf16's tiles in groups of G column tiles: tile (nt, kt) at
 * ((nt / G * K / 16 + kt) * G + nt % G) * 256, so the G tiles of a k16 step
 * are adjacent and a block that owns a group streams one contiguous range
 * (G = 1 is k_pack_bf16's order).
 */
template <int G>
__global__ void k_pack_bf16_grp(const uint16_t *W, uint16_t *P, int N, int K) {
    /* walks the tiles in k_pack_bf16's order, so W is read the same way */
    const int64_t i = (int64_t)blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= (int64_t)N * K)
        return;
    const int kk = (int)(i % 16), c = (int)((i / 16) % 16);
    const int64_t tile = i / 256;
    const int KT = K / 16, kt = (int)(tile % KT), nt = (int)(tile / KT);
    P[(((int64_t)(nt / G) * KT + kt) * G + nt % G) * 256 + c * 16 + kk] =
        W[(int64_t)(nt * 16 + c) * K + kt * 16 + kk];
}

/*
 * Same fragment-major order with one byte per weight: u = q + 128 for
 * q = rint(w / scale[n]) in [-127, 127], scale[n] = max_k |w[n][k]| / 127.
 */
__global__ void k_absmax_rows(const uint16_t *W, int K, float *scale) {
    __shared__ float red[256];
    const uint16_t *w = W + (size_t)blockIdx.x * K;
    float m = 0.f;
    for (int k = threadIdx.x; k < K; k += 256)
        m = fmaxf(m, fabsf(__uint_as_float((uint32_t)w[k] << 16)));
    red[threadIdx.x] = m;
    __syncthreads();
    for (int o = 128; o > 0; o >>= 1) {
        if ((int)threadIdx.x < o)
            red[threadIdx.x] = fmaxf(red[threadIdx.x], red[threadIdx.x + o]);
        __syncthreads();
    }
    if (threadIdx.x == 0)
        scale[blockIdx.x] = red[0] > 0.f ? red[0] / 127.f : 1.f;
}

__global__ void k_pack_i8(const uint16_t *W, const float *scale, uint8_t *P, int N, int K) {
    const int64_t i = (int64_t)blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= (int64_t)N * K)
        return;
    const int kk = (int)(i % 16), c = (int)((i / 16) % 16);
    const int64_t tile = i / 256;
    const int kt = (int)(tile % (K / 16)), nt = (int)(tile / (K / 16));
    const int n = nt * 16 + c;
    const float w = __uint_as_float((uint32_t)W[(int64_t)n * K + kt * 16 + kk] << 16);
    const float q = fminf(fmaxf(rintf(w / scale[n]), -127.f), 127.f);
    P[i] = (uint8_t)((int)q + 128);
}

__device__ __forceinline__ v16s ld_v16(const uint16_t *p) {
    const uint4 lo = reinterpret_cast<const uint4 *>(p)[0];
    const uint4 hi = reinterpret_cast<const uint4 *>(p)[1];
    v16s r;
    const uint32_t w[8] = { lo.x, lo.y, lo.z, lo.w, hi.x, hi.y, hi.z, hi.w };
#pragma unroll
    for (int i = 0; i < 8; ++i) {
        r[2 * i] = (short)(w[i] & 0xffffu);
        r[2 * i + 1] = (short)(w[i] >> 16);
    }
    return r;
}

/* ld_v16's 16 bf16 through non-temporal loads (global_load_b128 slc dlc on gfx11). */
__device__ __forceinline__ v16s ld_v16_nt(const uint16_t *p) {
    const v4u *q = reinterpret_cast<const v4u *>(p);
    return __builtin_bit_cast(v16s, __builtin_shufflevector(__builtin_nontemporal_load(q),
                                                            __builtin_nontemporal_load(q + 1), 0,
                                                            1, 2, 3, 4, 5, 6, 7));
}

/* Packed weight fragments: bf16 loads as is; int8 stays 16 bytes until the MMA. */
template <typename WT> struct wfrag;
template <> struct wfrag<uint16_t> {
    using raw = v16s;
    static __device__ __forceinline__ raw load(const uint16_t *p) { return ld_v16(p); }
    static __device__ __forceinline__ v16s bf16(raw r) { return r; }
};
template <> struct wfrag<uint8_t> {
    using raw = uint4;
    static __device__ __forceinline__ raw load(const uint8_t *p) {
        return *reinterpret_cast<const uint4 *>(p);
    }
    /*
     * Byte u becomes the f32 2^23 + u with one v_perm; subtracting 2^23 + 128
     * leaves u - 128 in [-127, 127], exact in f32 and in its bf16 upper half.
     */
    static __device__ __forceinline__ v16s bf16(raw r) {
        const uint32_t w[4] = { r.x, r.y, r.z, r.w };
        uint32_t o[8];
#pragma unroll
        for (int i = 0; i < 4; ++i)
#pragma unroll
            for (int h = 0; h < 2; ++h) {
                const float f0 =
                    __uint_as_float(__builtin_amdgcn_perm(0x4b000000u, w[i], 0x070c0c00u | 2 * h)) -
                    8388736.f;
                const float f1 = __uint_as_float(__builtin_amdgcn_perm(
                                     0x4b000000u, w[i], 0x070c0c00u | (2 * h + 1))) -
                                 8388736.f;
                o[2 * i + h] =
                    __builtin_amdgcn_perm(__float_as_uint(f1), __float_as_uint(f0), 0x07060302u);
            }
        v16s v;
#pragma unroll
        for (int i = 0; i < 8; ++i) {
            v[2 * i] = (short)(o[i] & 0xffffu);
            v[2 * i + 1] = (short)(o[i] >> 16);
        }
        return v;
    }
};

/*
 * Y[T][N] (+)= X[T][K] . W^T from packed W, T <= RF * 16. A block owns NF
 * adjacent 16-column tiles on KS waves taking interleaved k16 tiles; each
 * activation fragment feeds NF MMAs, and the next weight tiles are in flight
 * while the current ones are multiplied. Wave partials are summed in a fixed
 * order through LDS, one column tile at a time. int8 weights (WT = uint8_t)
 * are widened to bf16 in registers and the sum is scaled per column.
 *
 * Fused epilogues (beta must be 0), from the same sums the f32 store would
 * write: PK_SWIGLU takes W rows gate / up interleaved by 8 and writes bf16
 * silu(gate) * up to Y [T][N / 2] (k_silu_mul_bf16); PK_GEGLU the same with
 * gelu_tanh(gate) * up (k_geglu_cat_bf16). PK_ROPE takes q and k
 * rows of each 64-dim head reordered so tile g of the head holds dims
 * 8g..8g+7 and 32+8g..32+8g+7 (v rows as they are) and applies
 * k_qkv_store_d's RoPE / copies through pk_rope instead of writing Y;
 * PK_ROPE_TAB does k_qkv_rope_tab's for rp.hd-dim heads (vk_rope_rows_hd).
 * PK_F32 and PK_GELU(_LUT) add bias[n] (when non-NULL) to the sum first;
 * PK_GELU writes bf16 gelu_tanh(sum + bias) (k_bias_gelu_bf16).
 */
enum { PK_F32 = 0, PK_SWIGLU = 1, PK_ROPE = 2, PK_GELU = 3, PK_GELU_LUT = 4, PK_F16 = 5,
       PK_ROPE2D = 6, PK_GEGLU = 7, PK_ROPE_TAB = 8 };

__device__ __forceinline__ uint16_t f2h_w(float x) {
    const __half h = __float2half_rn(x);
    return *reinterpret_cast<const uint16_t *>(&h);
}

template <int KS, int RF, int NF, typename WT = uint16_t, int EPI = PK_F32, int G = 1>
__global__ void __launch_bounds__(KS * 32)
k_gemm_bf16_packed(const WT *__restrict__ P, const float *__restrict__ wscale,
                   const uint16_t *__restrict__ X, int ldx, void *__restrict__ Yv, int ldy, int N,
                   int K, int T, float beta, const float *__restrict__ bias, vk_rope_out rp) {
    using F = wfrag<WT>;
    constexpr int PH = KS > 4 ? 4 : KS;
    __shared__ float red[PH][RF * 16][17];
    const int wave = threadIdx.x >> 5, lane = threadIdx.x & 31;
    const int c = lane & 15, rowg = lane >> 4;
    const int nt0 = blockIdx.x * NF, KT = K / 16;
    /* G > 1: k_pack_bf16_grp's groups; NF divides G, so a block stays in its group */
    const WT *pb = P + ((size_t)(nt0 / G) * KT * G + nt0 % G) * 256 + c * 16;
    const size_t tile_stride = G == 1 ? (size_t)KT * 256 : 256;
    constexpr int KST = G * 256; /* between the k16 tiles of a column tile */
    const uint16_t *xr[RF];
#pragma unroll
    for (int f = 0; f < RF; ++f)
        xr[f] = X + (size_t)min(f * 16 + c, T - 1) * ldx;

    v8f acc[RF][NF];
#pragma unroll
    for (int f = 0; f < RF; ++f)
#pragma unroll
        for (int j = 0; j < NF; ++j)
            acc[f][j] = (v8f){};

    auto mma1 = [&](const v16s *a, const typename F::raw *b, int nrf) {
#pragma unroll
        for (int j = 0; j < NF; ++j) {
            const v16s bj = F::bf16(b[j]);
#pragma unroll
            for (int f = 0; f < RF; ++f)
                if (f < nrf)
                    acc[f][j] = __builtin_amdgcn_wmma_f32_16x16x16_bf16_w32(a[f], bj, acc[f][j]);
        }
    };
    constexpr int KU = sizeof(WT) == 1 ? 2 : 1;
    if constexpr (RF * NF * KU <= 8) {
        /*
         * Two register sets alternate (a copy between iterations would wait for
         * the prefetch), and every load is unconditional: rows are clamped and
         * a prefetch past the end re-reads the current tile. A load under a
         * branch makes the compiler wait for vmcnt(0) and drain the prefetch.
         * int8 steps take KU = 2 adjacent k16 tiles so a wave keeps as many
         * weight bytes in flight as with bf16.
         */
        const int KTU = KT / KU;
        typename F::raw b0[KU][NF], b1[KU][NF];
        v16s a0[KU][RF], a1[KU][RF];
        auto load = [&](typename F::raw(&b)[KU][NF], v16s(&a)[KU][RF], int ku) {
#pragma unroll
            for (int u = 0; u < KU; ++u) {
#pragma unroll
                for (int j = 0; j < NF; ++j)
                    b[u][j] = F::load(pb + j * tile_stride + (size_t)(ku * KU + u) * KST);
#pragma unroll
                for (int f = 0; f < RF; ++f)
                    a[u][f] = ld_v16(xr[f] + (ku * KU + u) * 16);
            }
        };
        auto mma = [&](const v16s(&a)[KU][RF], const typename F::raw(&b)[KU][NF]) {
#pragma unroll
            for (int u = 0; u < KU; ++u)
                mma1(a[u], b[u], RF);
        };
        if (wave < KTU) {
            load(b0, a0, wave);
            for (int kt = wave;; kt += 2 * KS) {
                const int k1 = kt + KS < KTU ? kt + KS : kt;
                load(b1, a1, k1);
                mma(a0, b0);
                if (kt + KS >= KTU)
                    break;
                load(b0, a0, k1 + KS < KTU ? k1 + KS : k1);
                mma(a1, b1);
                if (k1 + KS >= KTU)
                    break;
            }
        }
    } else {
        const int nrf = (T + 15) / 16;
        typename F::raw cur[NF];
        if (wave < KT) {
#pragma unroll
            for (int j = 0; j < NF; ++j)
                cur[j] = F::load(pb + j * tile_stride + (size_t)wave * KST);
        }
        for (int kt = wave; kt < KT; kt += KS) {
            v16s a[RF];
#pragma unroll
            for (int f = 0; f < RF; ++f)
                if (f < nrf)
                    a[f] = ld_v16(xr[f] + kt * 16);
            typename F::raw nxt[NF];
            if (kt + KS < KT) {
#pragma unroll
                for (int j = 0; j < NF; ++j)
                    nxt[j] = F::load(pb + j * tile_stride + (size_t)(kt + KS) * KST);
            }
            mma1(a, cur, nrf);
#pragma unroll
            for (int j = 0; j < NF; ++j)
                cur[j] = nxt[j];
        }
    }
    /* PH waves at a time through LDS; the sum stays red[0] + red[1] + ... in wave order */
    const bool pairs = EPI == PK_SWIGLU || EPI == PK_GEGLU ||
                       (EPI == PK_ROPE && nt0 < (rp.nq + rp.nkv) * 4) ||
                       (EPI == PK_ROPE_TAB && nt0 < (rp.nq + rp.nkv) * (rp.hd / 16));
    if (EPI != PK_F32 && pairs) {
        constexpr int NJ = (RF * 128 + KS * 32 - 1) / (KS * 32);
#pragma unroll
        for (int j = 0; j < NF; ++j) {
            float g[NJ], u[NJ];
#pragma unroll
            for (int p = 0; p < KS; p += PH) {
                if (j || p)
                    __syncthreads();
                if (wave >= p && wave < p + PH) {
#pragma unroll
                    for (int f = 0; f < RF; ++f)
#pragma unroll
                        for (int i = 0; i < 8; ++i)
                            red[wave - p][f * 16 + 2 * i + rowg][c] = acc[f][j][i];
                }
                __syncthreads();
#pragma unroll
                for (int n = 0; n < NJ; ++n) {
                    const int idx = threadIdx.x + n * KS * 32;
                    if (idx < T * 8) {
                        const int r = idx / 8, cc = idx % 8;
#pragma unroll
                        for (int w = 0; w < PH; ++w) {
                            const bool first = p == 0 && w == 0;
                            g[n] = first ? red[0][r][cc] : g[n] + red[w][r][cc];
                            u[n] = first ? red[0][r][cc + 8] : u[n] + red[w][r][cc + 8];
                        }
                    }
                }
            }
#pragma unroll
            for (int n = 0; n < NJ; ++n) {
                const int idx = threadIdx.x + n * KS * 32;
                if (idx < T * 8) {
                    const int r = idx / 8, cc = idx % 8;
                    float gv = g[n], uv = u[n];
                    if constexpr (sizeof(WT) == 1) {
                        gv *= wscale[(nt0 + j) * 16 + cc];
                        uv *= wscale[(nt0 + j) * 16 + cc + 8];
                    }
                    if constexpr (EPI == PK_SWIGLU) {
                        static_cast<uint16_t *>(Yv)[(size_t)r * ldy + (nt0 + j) * 8 + cc] =
                            f2bf_w(silu_w(gv) * uv);
                    } else if constexpr (EPI == PK_GEGLU) {
                        static_cast<uint16_t *>(Yv)[(size_t)r * ldy + (nt0 + j) * 8 + cc] =
                            f2bf_w(gelu_w(gv, 0) * uv);
                    } else if constexpr (EPI == PK_ROPE_TAB) {
                        const int tph = rp.hd / 16, hh = rp.hd / 2;
                        const int head = (nt0 + j) / tph, ic = (nt0 + j) % tph * 8 + cc;
                        const float *csr = rp.cs + ((size_t)r * hh + ic) * 2;
                        const float c = csr[0], sn = csr[1];
                        const float y0 = gv * c - uv * sn, y1 = gv * sn + uv * c;
                        float *xd;
                        uint16_t *xh;
                        if (head < rp.nq) {
                            const size_t o = (size_t)r * rp.q_ld + head * rp.hd + ic;
                            xd = rp.q + o;
                            xh = rp.q16 ? rp.q16 + o : NULL;
                        } else {
                            const size_t o = (size_t)r * rp.kv_ld + (head - rp.nq) * rp.hd + ic;
                            xd = rp.k + o;
                            xh = rp.k16 ? rp.k16 + o : NULL;
                        }
                        xd[0] = y0;
                        xd[hh] = y1;
                        if (xh) {
                            xh[0] = f2h_w(y0);
                            xh[hh] = f2h_w(y1);
                        }
                    } else {
                        const int head = (nt0 + j) / 4, ic = (nt0 + j) % 4 * 8 + cc;
                        const float theta_scale = rp.base; /* vk_gemm_packed_rope stores it there */
                        float theta = (float)rp.pos[r];
                        for (int kk = 0; kk < ic; ++kk)
                            theta *= theta_scale;
                        const float c = cosf(theta), sn = sinf(theta);
                        const float x0 = gv, x1 = uv;
                        const float y0 = x0 * c - x1 * sn, y1 = x0 * sn + x1 * c;
                        if (head < rp.nq) {
                            float *xd = rp.q + (size_t)r * rp.q_ld + head * 64;
                            xd[ic] = y0;
                            xd[ic + 32] = y1;
                        } else {
                            const size_t o = (size_t)r * rp.kv_ld + (head - rp.nq) * 64 + ic;
                            rp.k[o] = y0;
                            rp.k[o + 32] = y1;
                            if (rp.k16) {
                                rp.k16[o] = f2h_w(y0);
                                rp.k16[o + 32] = f2h_w(y1);
                            }
                        }
                    }
                }
            }
        }
        return;
    }
    float *Y = static_cast<float *>(Yv);
    constexpr int NI = (RF * 256 + KS * 32 - 1) / (KS * 32);
#pragma unroll
    for (int j = 0; j < NF; ++j) {
        float sum[NI];
#pragma unroll
        for (int p = 0; p < KS; p += PH) {
            if (j || p)
                __syncthreads();
            if (wave >= p && wave < p + PH) {
#pragma unroll
                for (int f = 0; f < RF; ++f)
#pragma unroll
                    for (int i = 0; i < 8; ++i)
                        red[wave - p][f * 16 + 2 * i + rowg][c] = acc[f][j][i];
            }
            __syncthreads();
#pragma unroll
            for (int n = 0; n < NI; ++n) {
                const int idx = threadIdx.x + n * KS * 32;
                if (idx < T * 16) {
                    const int r = idx / 16, cc = idx % 16;
#pragma unroll
                    for (int w = 0; w < PH; ++w)
                        sum[n] = p == 0 && w == 0 ? red[0][r][cc] : sum[n] + red[w][r][cc];
                }
            }
        }
#pragma unroll
        for (int n = 0; n < NI; ++n) {
            const int idx = threadIdx.x + n * KS * 32;
            if (idx < T * 16) {
                const int r = idx / 16, cc = idx % 16;
                float v = sum[n];
                if constexpr (sizeof(WT) == 1)
                    v *= wscale[(nt0 + j) * 16 + cc];
                if constexpr (EPI == PK_ROPE) {
                    const size_t o =
                        (size_t)r * rp.kv_ld + (nt0 + j - (rp.nq + rp.nkv) * 4) * 16 + cc;
                    rp.v[o] = v;
                    if (rp.v16)
                        rp.v16[o] = f2h_w(v);
                } else if constexpr (EPI == PK_ROPE_TAB) {
                    const int vc = (nt0 + j - (rp.nq + rp.nkv) * (rp.hd / 16)) * 16 + cc;
                    rp.v[(size_t)r * rp.kv_ld + vc] = v;
                    if (rp.vt16)
                        rp.vt16[(size_t)vc * rp.vt_ld + r] = f2h_w(v);
                } else {
                    const int col = (nt0 + j) * 16 + cc;
                    if (bias)
                        v += bias[col];
                    if constexpr (EPI == PK_GELU || EPI == PK_GELU_LUT) {
                        static_cast<uint16_t *>(Yv)[(size_t)r * ldy + col] =
                            f2bf_w(gelu_w(v, EPI == PK_GELU_LUT));
                    } else {
                        float *y = Y + (size_t)r * ldy + col;
                        *y = beta != 0.0f ? *y + v : v;
                    }
                }
            }
        }
    }
}

/* 16 bf16 of row p in k order, as ld_v16 reads them, from LDS (both lane halves alike). */
__device__ __forceinline__ v16s lds_v16n(const uint16_t *p) {
    const v4u a = reinterpret_cast<const v4u *>(p)[0];
    const v4u b = reinterpret_cast<const v4u *>(p)[1];
    return __builtin_bit_cast(v16s, __builtin_shufflevector(a, b, 0, 1, 2, 3, 4, 5, 6, 7));
}

/*
 * Y[T][N] (+)= X[T][K] . W^T from packed bf16 W for 64 < T <= RH * RF * 16
 * (the rows between the weight-streaming kernels and the tiled ones). A block
 * of NTB * KS waves owns NTB adjacent 16-column tiles and all T rows, or with
 * RH > 1 one RF * 16-row slice of them; a tile's sums do not depend on RF or
 * RH, since the K rotation follows the column group. X goes
 * through LDS 16 * KS * J columns at a time and feeds every wave, so
 * activations are read once per block instead of once per column tile; each
 * wave streams its tile's weights from memory into a ring of PF k16 tiles.
 * The KS waves of a tile take interleaved k16 tiles (wave ks gets kt = ks,
 * ks + KS, ...), and their sums are added to wave 0's in wave order, as
 * k_gemm_bf16_packed adds its KS waves'. Operands are in k order in both lane
 * halves, as there. Epilogues as k_gemm_bf16_packed's PK_F32 / PK_GELU.
 * NTW (RH = 1, weights no other call reads soon after): weights load
 * non-temporal, 2-17% faster per call at 82-160 rows (qkv 106 -> 89 us at
 * 148). Not with RH > 1, where the other row blocks read each weight again
 * from L2 (qkv and gate|up 10% and 4% slower at 226 rows), nor when another
 * call reads the same weights right after (SmolVLA's first 128 rows, then the
 * rest: +1.1 ms with 2 views).
 * grp0: the index of the call's first column group in the whole GEMM, when its
 * columns are split over several calls (P, Y and bias moved to that group), so
 * every group keeps its place in the K rotation and its sums.
 */
template <int RF, int NTB, int KS, int J, int PF, int EPI, int G = 1, int RH = 1, bool NTW = false>
__global__ void __launch_bounds__(NTB * KS * 32)
k_gemm_bf16_mid(const uint16_t *__restrict__ P, const uint16_t *__restrict__ X, int ldx,
                void *__restrict__ Yv, int ldy, int K, int T, float beta,
                const float *__restrict__ bias, int rot, int grp0) {
    /* J k16 tiles per chunk and wave, PF weight tiles in flight per wave */
    constexpr int NT = NTB * KS * 32, BK = 16 * KS * J, LDK = BK + 8, BM = RF * 16;
    constexpr int TPR = BK / 8, RPP = NT / TPR; /* threads per X row, rows per pass */
    constexpr int AV = (BM + RPP - 1) / RPP;
    constexpr int CU = PF / J; /* chunks per unrolled step */
    constexpr int PH = RF % 2 ? 1 : RF / 2; /* fragments per pass of the K-split sum */
    constexpr int XSF = BM * LDK;      /* floats for the two bf16 X buffers */
    constexpr int RDF = KS > 1 ? NTB * PH * 256 : 1;
    __shared__ __align__(16) float smem[XSF > RDF ? XSF : RDF];
    uint16_t *xs = reinterpret_cast<uint16_t *>(smem);

    /*
     * RH > 1: RH adjacent blocks share one group of column tiles, BM rows
     * each, so they stream the same weights at the same time (the second read
     * comes from L2) and the grid has RH times the blocks
     */
    const int grp = RH > 1 ? (int)blockIdx.x / RH : (int)blockIdx.x;
    if constexpr (RH > 1) {
        const int r0 = (int)blockIdx.x % RH * BM;
        if (r0 >= T)
            return;
        X += (size_t)r0 * ldx;
        Yv = static_cast<char *>(Yv) + (size_t)r0 * ldy * (EPI == PK_GELU ? 2 : 4);
        T = min(T - r0, BM);
    }
    const int tid = threadIdx.x, wave = tid >> 5, lane = tid & 31;
    const int ntl = wave % NTB, ks = wave / NTB, c = lane & 15, rowg = lane >> 4;
    const int nt = grp * NTB + ntl, KT = K / 16, nch = K / BK, ntw = KT / KS;
    const int nrf = (T + 15) / 16;
    /* G > 1: k_pack_bf16_grp's groups; with NTB = G a block streams one contiguous range */
    const uint16_t *pb = P + ((size_t)(nt / G) * KT * G + nt % G) * 256 + c * 16 + ks * G * 256;
    /*
     * rot: blocks start their k loop at different chunks, so concurrent blocks
     * do not read the same offset of column tiles a power of two apart
     */
    const int k0 = rot ? (int)(((unsigned)(grp0 + grp) * 7u) % (unsigned)nch) : 0;
    auto chunk = [&](int r) { return k0 + r < nch ? k0 + r : k0 + r - nch; };
    /* weight tile of the wave's position q (clamped at the end), relative to pb */
    auto wtile = [&](int q) {
        q = min(q, ntw - 1);
        return (size_t)(chunk(q / J) * J + q % J) * KS * G * 256;
    };

    const int lr = tid / TPR, lk = (tid % TPR) * 8;
    auto in_a = [&](int v) { return BM % RPP == 0 || v < AV - 1 || lr + RPP * v < BM; };
    const uint16_t *xg[AV];
#pragma unroll
    for (int v = 0; v < AV; ++v)
        xg[v] = X + (size_t)min(lr + RPP * v, T - 1) * ldx + lk;
    v4u ra[AV];
#pragma unroll
    for (int v = 0; v < AV; ++v)
        ra[v] = *reinterpret_cast<const v4u *>(xg[v] + k0 * BK);
    static_assert(!NTW || RH == 1, "row blocks share each weight through L2");
    auto ldw = [](const uint16_t *p) {
        if constexpr (NTW)
            return ld_v16_nt(p);
        else
            return ld_v16(p);
    };
    v16s b[PF];
#pragma unroll
    for (int u = 0; u < PF; ++u)
        b[u] = ldw(pb + wtile(u));

    v8f acc[RF];
#pragma unroll
    for (int f = 0; f < RF; ++f)
        acc[f] = (v8f){};
    /*
     * Per chunk: park X in LDS, then issue the next chunk's X before this
     * chunk's weight refills, so waiting on X never drains the weight ring.
     * Every load is unconditional (indices clamped at the end).
     */
    for (int ch0 = 0; ch0 < nch; ch0 += CU) {
#pragma unroll
        for (int cu = 0; cu < CU; ++cu) {
            const int ch = ch0 + cu;
            /* the two buffers alternate by chunk, across steps when CU is odd */
            uint16_t *xb = xs + (CU % 2 ? ch & 1 : cu & 1) * BM * LDK;
#pragma unroll
            for (int v = 0; v < AV; ++v)
                if (in_a(v))
                    *reinterpret_cast<v4u *>(xb + (lr + RPP * v) * LDK + lk) = ra[v];
            __syncthreads();
            const int cn = chunk(min(ch + 1, nch - 1));
#pragma unroll
            for (int v = 0; v < AV; ++v)
                ra[v] = *reinterpret_cast<const v4u *>(xg[v] + cn * BK);
#pragma unroll
            for (int j = 0; j < J; ++j) {
                const int u = cu * J + j, kk = (j * KS + ks) * 16;
#pragma unroll
                for (int f = 0; f < RF; ++f)
                    if (f < nrf)
                        acc[f] = __builtin_amdgcn_wmma_f32_16x16x16_bf16_w32(
                            lds_v16n(xb + (f * 16 + c) * LDK + kk), b[u], acc[f]);
                b[u] = ldw(pb + wtile(ch * J + j + PF));
            }
        }
    }
    if constexpr (KS > 1) {
        /* waves 1..KS-1's sums onto wave 0's, one wave and PH fragments at a time */
        float *red = smem + (size_t)ntl * PH * 256;
#pragma unroll
        for (int p = 0; p < RF; p += PH) {
#pragma unroll
            for (int w = 1; w < KS; ++w) {
                __syncthreads();
                if (ks == w) {
#pragma unroll
                    for (int f = 0; f < PH; ++f)
#pragma unroll
                        for (int e = 0; e < 8; ++e)
                            red[(f * 8 + e) * 32 + lane] = acc[p + f][e];
                }
                __syncthreads();
                if (ks == 0) {
#pragma unroll
                    for (int f = 0; f < PH; ++f)
#pragma unroll
                        for (int e = 0; e < 8; ++e)
                            acc[p + f][e] += red[(f * 8 + e) * 32 + lane];
                }
            }
        }
        if (ks)
            return;
    }
    const int col = nt * 16 + c;
    const float bv = bias ? bias[col] : 0.0f;
#pragma unroll
    for (int f = 0; f < RF; ++f) {
        if (f >= nrf)
            continue;
#pragma unroll
        for (int e = 0; e < 8; ++e) {
            const int row = f * 16 + 2 * e + rowg;
            if (row >= T)
                continue;
            float v = acc[f][e];
            if (bias)
                v += bv;
            if constexpr (EPI == PK_GELU || EPI == PK_GELU_LUT) {
                static_cast<uint16_t *>(Yv)[(size_t)row * ldy + col] =
                    f2bf_w(gelu_w(v, EPI == PK_GELU_LUT));
            } else {
                float *y = static_cast<float *>(Yv) + (size_t)row * ldy + col;
                *y = beta != 0.0f ? *y + v : v;
            }
        }
    }
}

/* ld_v16 in lds_v16's lane order (kx = 8 in lanes 16-31): global loads may swap by address. */
__device__ __forceinline__ v16s ld_v16_kx(const uint16_t *p, int kx) {
    const uint4 lo = *reinterpret_cast<const uint4 *>(p + kx);
    const uint4 hi = *reinterpret_cast<const uint4 *>(p + (kx ^ 8));
    v16s r;
    const uint32_t w[8] = { lo.x, lo.y, lo.z, lo.w, hi.x, hi.y, hi.z, hi.w };
#pragma unroll
    for (int i = 0; i < 8; ++i) {
        r[2 * i] = (short)(w[i] & 0xffffu);
        r[2 * i + 1] = (short)(w[i] >> 16);
    }
    return r;
}

/*
 * Y[T][N] (+)= X[T][K] . W^T from packed bf16 W for T in the hundreds to
 * thousands (the ViT GEMMs). A block of NW waves owns FM * 16 rows and
 * NW * FN 16-column tiles; each wave keeps its FM x FN tiles in registers. X
 * goes through LDS 64 columns at a time (double buffered, one barrier per
 * chunk) and feeds every wave; each wave streams its weight fragments from
 * memory into a ring two k16 tiles ahead, so weights do not take LDS
 * bandwidth. Rows past T read row T - 1 and are not stored. k runs from 0 up;
 * the operands are in k order in both lane halves, or with XO in rocWMMA's
 * lane order (lds_v16x / ld_v16_kx), where every output matches
 * k_gemm_bf16_tiled without the K rotation bitwise. Epilogues as
 * k_gemm_bf16_packed's PK_F32 / PK_GELU(_LUT), PK_F16: Y (fp16) = a + bias,
 * and PK_ROPE2D: Y (f32) = a + bias, then the first rope_cols columns as
 * k_rope2d_qk turns them with the [T][64] tables cs / sn.
 */
template <int FM, int FN, int NW, int EPI, int XO, typename WT = uint16_t>
__global__ void __launch_bounds__(NW * 32)
    k_gemm_bf16_wide(const WT *__restrict__ P, const uint16_t *__restrict__ X, int ldx,
                     void *__restrict__ Yv, int ldy, int K, int T, float beta,
                     const float *__restrict__ bias, const float *__restrict__ cs,
                     const float *__restrict__ sn, int rope_cols,
                     const float *__restrict__ wscale) {
    constexpr bool I8 = sizeof(WT) == 1;
    static_assert(!I8 || (!XO && EPI != PK_ROPE2D), "int8 weights: k-order lanes, no rope");
    using WR = std::conditional_t<I8, uint4, v16s>;
    constexpr int BK = 64, PD = 2, KC = BK / 16, LDK = BK + 8, NT = NW * 32, BM = FM * 16;
    constexpr int TPR = BK / 8, RPP = NT / TPR, AV = (BM + RPP - 1) / RPP;
    __shared__ __align__(16) uint16_t xs[2][BM * LDK];
    const int tid = threadIdx.x, wave = tid >> 5, lane = tid & 31, c = lane & 15,
              rowg = lane >> 4;
    const int r0 = blockIdx.x * BM, KT = K / 16, nch = K / BK, kx = (lane & 16) / 2;
    const int nt0 = (blockIdx.y * NW + wave) * FN;
    const WT *pb[FN];
#pragma unroll
    for (int j = 0; j < FN; ++j)
        pb[j] = P + (size_t)(nt0 + j) * KT * 256 + c * 16;
    auto ldw = [&](const WT *q) -> WR {
        if constexpr (I8)
            return wfrag<uint8_t>::load(q);
        else
            return XO ? ld_v16_kx(q, kx) : ld_v16(q);
    };
    const int lr = tid / TPR, lk = (tid % TPR) * 8;
    const uint16_t *xg[AV];
    v4u ra[AV];
#pragma unroll
    for (int v = 0; v < AV; ++v) {
        xg[v] = X + (size_t)min(r0 + lr + RPP * v, T - 1) * ldx + lk;
        ra[v] = *reinterpret_cast<const v4u *>(xg[v]);
    }
    WR b[PD][FN];
#pragma unroll
    for (int u = 0; u < PD; ++u)
#pragma unroll
        for (int j = 0; j < FN; ++j)
            b[u][j] = ldw(pb[j] + (size_t)u * 256);
    v8f acc[FM][FN];
#pragma unroll
    for (int i = 0; i < FM; ++i)
#pragma unroll
        for (int j = 0; j < FN; ++j)
            acc[i][j] = (v8f){};
    for (int ch = 0; ch < nch; ++ch) {
        uint16_t *xb = xs[ch & 1];
#pragma unroll
        for (int v = 0; v < AV; ++v)
            if (BM % RPP == 0 || lr + RPP * v < BM)
                *reinterpret_cast<v4u *>(xb + (lr + RPP * v) * LDK + lk) = ra[v];
        __syncthreads();
        const int cn = min(ch + 1, nch - 1);
#pragma unroll
        for (int v = 0; v < AV; ++v)
            ra[v] = *reinterpret_cast<const v4u *>(xg[v] + (size_t)cn * BK);
#pragma unroll
        for (int q = 0; q < KC; ++q) {
            const int kt = ch * KC + q, slot = q % PD;
            v16s a[FM];
#pragma unroll
            for (int i = 0; i < FM; ++i)
                a[i] = XO ? lds_v16x(xb + (i * 16 + c) * LDK + q * 16, lane)
                          : lds_v16n(xb + (i * 16 + c) * LDK + q * 16);
            if constexpr (I8) {
#pragma unroll
                for (int j = 0; j < FN; ++j) {
                    const v16s w = wfrag<uint8_t>::bf16(b[slot][j]);
#pragma unroll
                    for (int i = 0; i < FM; ++i)
                        acc[i][j] = __builtin_amdgcn_wmma_f32_16x16x16_bf16_w32(a[i], w, acc[i][j]);
                }
            } else {
#pragma unroll
                for (int i = 0; i < FM; ++i)
#pragma unroll
                    for (int j = 0; j < FN; ++j)
                        acc[i][j] = __builtin_amdgcn_wmma_f32_16x16x16_bf16_w32(a[i], b[slot][j],
                                                                               acc[i][j]);
            }
            const int kn = min(kt + PD, KT - 1);
#pragma unroll
            for (int j = 0; j < FN; ++j)
                b[slot][j] = ldw(pb[j] + (size_t)kn * 256);
        }
    }
    if constexpr (I8) {
#pragma unroll
        for (int j = 0; j < FN; ++j) {
            const float sc = wscale[(nt0 + j) * 16 + c];
#pragma unroll
            for (int i = 0; i < FM; ++i)
#pragma unroll
                for (int e = 0; e < 8; ++e)
                    acc[i][j][e] *= sc;
        }
    }
    if constexpr (EPI == PK_ROPE2D) {
        /* a wave's 4 tiles are one 64-wide head; the pair (d, d + 32) is tiles j, j + 2 of a lane */
        static_assert(FN == 4, "one head of 64 a wave");
        const int cw = nt0 * 16;
        float *Y = static_cast<float *>(Yv);
#pragma unroll
        for (int j = 0; j < 2; ++j) {
            const int d0 = j * 16 + c, d1 = d0 + 32;
            const float b0 = bias ? bias[cw + d0] : 0.0f, b1 = bias ? bias[cw + d1] : 0.0f;
#pragma unroll
            for (int i = 0; i < FM; ++i)
#pragma unroll
                for (int e = 0; e < 8; ++e) {
                    const int row = r0 + i * 16 + rowg + 2 * e;
                    if (row >= T)
                        continue;
                    const float x0 = bias ? acc[i][j][e] + b0 : acc[i][j][e];
                    const float x1 = bias ? acc[i][j + 2][e] + b1 : acc[i][j + 2][e];
                    float *y = Y + (size_t)row * ldy + cw;
                    if (cw < rope_cols) {
                        const float *cr = cs + (size_t)row * 64, *sr = sn + (size_t)row * 64;
                        y[d0] = __fadd_rn(__fmul_rn(x0, cr[d0]), __fmul_rn(-x1, sr[d0]));
                        y[d1] = __fadd_rn(__fmul_rn(x1, cr[d1]), __fmul_rn(x0, sr[d1]));
                    } else {
                        y[d0] = x0;
                        y[d1] = x1;
                    }
                }
        }
        return;
    }
#pragma unroll
    for (int j = 0; j < FN; ++j) {
        const int col = (nt0 + j) * 16 + c;
        const float bv = bias ? bias[col] : 0.0f;
#pragma unroll
        for (int i = 0; i < FM; ++i) {
            const int row0 = r0 + i * 16 + rowg;
            if constexpr (EPI == PK_GELU || EPI == PK_GELU_LUT) {
                uint16_t *y = static_cast<uint16_t *>(Yv) + col;
#pragma unroll
                for (int e = 0; e < 8; ++e)
                    if (row0 + 2 * e < T)
                        y[(size_t)(row0 + 2 * e) * ldy] = f2bf_w(
                            gelu_w(bias ? acc[i][j][e] + bv : acc[i][j][e], EPI == PK_GELU_LUT));
            } else if constexpr (EPI == PK_F16) {
                uint16_t *y = static_cast<uint16_t *>(Yv) + col;
#pragma unroll
                for (int e = 0; e < 8; ++e)
                    if (row0 + 2 * e < T)
                        y[(size_t)(row0 + 2 * e) * ldy] =
                            f2h_w(bias ? acc[i][j][e] + bv : acc[i][j][e]);
            } else {
                float *y = static_cast<float *>(Yv) + col;
                float old[8];
#pragma unroll
                for (int e = 0; e < 8; ++e)
                    old[e] = beta != 0.0f && row0 + 2 * e < T ? y[(size_t)(row0 + 2 * e) * ldy]
                                                             : 0.0f;
#pragma unroll
                for (int e = 0; e < 8; ++e) {
                    const float v = bias ? acc[i][j][e] + bv : acc[i][j][e];
                    if (row0 + 2 * e < T)
                        y[(size_t)(row0 + 2 * e) * ldy] = beta != 0.0f ? old[e] + v : v;
                }
            }
        }
    }
}

/* Split-K workspace for the streaming GEMM; sized on first use (before any capture). */
static float *g_ws;
static unsigned *g_cnt;
static size_t g_ws_elems, g_cnt_elems;

static int stream_ws(size_t elems, size_t tiles) {
    if (elems > g_ws_elems) {
        if (g_ws && hipFree(g_ws) != hipSuccess)
            return -1;
        g_ws = NULL;
        if (hipMalloc(&g_ws, elems * sizeof(float)) != hipSuccess)
            return -1;
        g_ws_elems = elems;
    }
    if (tiles > g_cnt_elems) {
        if (g_cnt && hipFree(g_cnt) != hipSuccess)
            return -1;
        g_cnt = NULL;
        if (hipMalloc(&g_cnt, tiles * sizeof(unsigned)) != hipSuccess ||
            hipMemset(g_cnt, 0, tiles * sizeof(unsigned)) != hipSuccess)
            return -1;
        g_cnt_elems = tiles;
    }
    return 0;
}

template <int RF, int NF, int KS>
static void launch_gemm(const uint16_t *W, const uint16_t *X, int ldx, float *Y, int ldy, int N,
                        int K, int T, float beta, hipStream_t s) {
    dim3 grid(N / (NF * 16), (T + RF * 16 - 1) / (RF * 16));
    k_gemm_bf16_wmma<RF, NF, KS><<<grid, KS * 32, 0, s>>>(W, X, ldx, Y, ldy, N, K, T, beta);
}

/*
 * Flash attention: each wave owns 16 queries of one head; the block shares a
 * BK-key tile of K and V converted to fp16 in LDS. Scores, the online softmax
 * and the 1/sum normalisation stay in f32 (exact expf).
 */
template <int WAVES>
__global__ void __launch_bounds__(WAVES * 32)
k_flash_attn(const float *__restrict__ q, int q_ld, const float *__restrict__ k, int k_ld,
             const float *__restrict__ v, int v_ld, const float *__restrict__ mask,
             uint16_t *__restrict__ out, int out_ld, int T, int S, int Hq, int Hkv, float scale,
             int64_t zq, int64_t zk, int64_t zo) {
    constexpr int D = 64, BK = 32, LD = D + 8;
    __shared__ __align__(16) wf16 sk[BK * LD];
    __shared__ __align__(16) wf16 sv[BK * LD];
    __shared__ __align__(16) wf16 sq[WAVES][16 * LD];
    __shared__ __align__(16) wf16 sp[WAVES][16 * BK];

    const int tid = threadIdx.x, wave = tid >> 5, lane = tid & 31;
    const int col = lane & 15, rowg = lane >> 4;
    const int h = blockIdx.y, hk = h / (Hq / Hkv);
    const int q0 = (blockIdx.x * WAVES + wave) * 16;
    q += blockIdx.z * zq + h * D;
    k += blockIdx.z * zk + hk * D;
    v += blockIdx.z * zk + hk * D;
    out += blockIdx.z * zo + h * D;

    for (int idx = lane; idx < 16 * D; idx += 32) {
        const int r = idx / D, d = idx % D;
        const int row = min(q0 + r, T - 1);
        sq[wave][r * LD + d] = (wf16)q[(size_t)row * q_ld + d];
    }
    __syncthreads();
    wm::fragment<wm::matrix_a, 16, 16, 16, wf16, wm::row_major> fq[D / 16];
#pragma unroll
    for (int i = 0; i < D / 16; ++i)
        wm::load_matrix_sync(fq[i], sq[wave] + i * 16, LD);

    wm::fragment<wm::accumulator, 16, 16, 16, float> fo[D / 16];
#pragma unroll
    for (int j = 0; j < D / 16; ++j)
        wm::fill_fragment(fo[j], 0.0f);
    float row_max[8], row_sum[8];
#pragma unroll
    for (int i = 0; i < 8; ++i) {
        row_max[i] = -INFINITY;
        row_sum[i] = 0.0f;
    }

    for (int k0 = 0; k0 < S; k0 += BK) {
        __syncthreads();
        for (int idx = tid; idx < BK * D; idx += WAVES * 32) {
            const int r = idx / D, d = idx % D, g = k0 + r;
            float kk = 0.0f, vv = 0.0f;
            if (g < S) {
                kk = k[(size_t)g * k_ld + d];
                vv = v[(size_t)g * v_ld + d];
            }
            sk[r * LD + d] = (wf16)kk;
            sv[r * LD + d] = (wf16)vv;
        }
        __syncthreads();

        wm::fragment<wm::accumulator, 16, 16, 16, float> fs[BK / 16];
#pragma unroll
        for (int t = 0; t < BK / 16; ++t) {
            wm::fill_fragment(fs[t], 0.0f);
#pragma unroll
            for (int i = 0; i < D / 16; ++i) {
                wm::fragment<wm::matrix_b, 16, 16, 16, wf16, wm::col_major> fk;
                wm::load_matrix_sync(fk, sk + t * 16 * LD + i * 16, LD);
                wm::mma_sync(fs[t], fq[i], fk, fs[t]);
            }
        }

        float alpha[8];
#pragma unroll
        for (int i = 0; i < 8; ++i) {
            const int prow = 2 * i + rowg;
            const int qrow = min(q0 + prow, T - 1);
            float sc[BK / 16];
            float mx = -INFINITY;
#pragma unroll
            for (int t = 0; t < BK / 16; ++t) {
                const int g = k0 + t * 16 + col;
                float val = -INFINITY;
                if (g < S) {
                    val = fs[t].x[i] * scale;
                    if (mask)
                        val += mask[(size_t)qrow * S + g];
                }
                sc[t] = val;
                mx = fmaxf(mx, val);
            }
#pragma unroll
            for (int o = 1; o < 16; o <<= 1)
                mx = fmaxf(mx, __shfl_xor(mx, o));
            const float nm = fmaxf(row_max[i], mx);
            const float ref = nm == -INFINITY ? 0.0f : nm;
            alpha[i] = expf(row_max[i] - ref);
            float ps = 0.0f;
#pragma unroll
            for (int t = 0; t < BK / 16; ++t) {
                const float p = expf(sc[t] - ref);
                ps += p;
                sp[wave][prow * BK + t * 16 + col] = (wf16)p;
            }
#pragma unroll
            for (int o = 1; o < 16; o <<= 1)
                ps += __shfl_xor(ps, o);
            row_sum[i] = row_sum[i] * alpha[i] + ps;
            row_max[i] = nm;
        }
#pragma unroll
        for (int j = 0; j < D / 16; ++j)
#pragma unroll
            for (int i = 0; i < 8; ++i)
                fo[j].x[i] *= alpha[i];

#pragma unroll
        for (int t = 0; t < BK / 16; ++t) {
            wm::fragment<wm::matrix_a, 16, 16, 16, wf16, wm::row_major> fp;
            wm::load_matrix_sync(fp, sp[wave] + t * 16, BK);
#pragma unroll
            for (int j = 0; j < D / 16; ++j) {
                wm::fragment<wm::matrix_b, 16, 16, 16, wf16, wm::row_major> fv;
                wm::load_matrix_sync(fv, sv + t * 16 * LD + j * 16, LD);
                wm::mma_sync(fo[j], fp, fv, fo[j]);
            }
        }
    }

#pragma unroll
    for (int i = 0; i < 8; ++i) {
        const int qrow = q0 + 2 * i + rowg;
        if (qrow >= T)
            continue;
        const float inv = row_sum[i] > 0.0f ? 1.0f / row_sum[i] : 0.0f;
#pragma unroll
        for (int j = 0; j < D / 16; ++j)
            out[(size_t)qrow * out_ld + j * 16 + col] = f2bf_w(fo[j].x[i] * inv);
    }
}
typedef _Float16 v16h __attribute__((ext_vector_type(16)));

/* lds_v16x for fp16 operands. */
__device__ __forceinline__ v16h lds_v16h(const wf16 *p, int lane) {
    return __builtin_bit_cast(v16h, lds_v16x(reinterpret_cast<const uint16_t *>(p), lane));
}

/* __shfl_xor(x, o) for o < 16 as a DPP row_xmask move (VALU, no LDS traffic). */
__device__ __forceinline__ float xor16(float x, int o) {
    const int v = __float_as_int(x);
    int r;
    switch (o) {
    case 1: r = __builtin_amdgcn_mov_dpp(v, 0x161, 0xf, 0xf, false); break;
    case 2: r = __builtin_amdgcn_mov_dpp(v, 0x162, 0xf, 0xf, false); break;
    case 4: r = __builtin_amdgcn_mov_dpp(v, 0x164, 0xf, 0xf, false); break;
    default: r = __builtin_amdgcn_mov_dpp(v, 0x168, 0xf, 0xf, false); break;
    }
    return __int_as_float(r);
}

/* Four f32 to fp16 (round to nearest), packed for one 8-byte LDS store. */
__device__ __forceinline__ uint2 f4_to_h4(float4 f) {
    const __half2 a = __floats2half2_rn(f.x, f.y), b = __floats2half2_rn(f.z, f.w);
    return make_uint2(*reinterpret_cast<const uint32_t *>(&a),
                      *reinterpret_cast<const uint32_t *>(&b));
}

/*
 * Unmasked flash attention for wide heads (D = DR rounded up to 16): Q tiles
 * live in LDS rather than registers so D = 256 fits, K/V tiles are staged as
 * fp16, scores / online softmax stay f32. Head h reads q, out at h * DR and
 * k, v at (h / hdiv) * DR; gridDim.z copies are offset by zq / zk / zo.
 * nsplit > 1 splits S across blocks (blockIdx.x = row block * nsplit + split):
 * each writes its unnormalised f32 O and (max, sum) per row to ws for
 * k_flash_combine. DR % 4 == 0 and 16-byte aligned k / v rows. CAUSAL: query row r
 * sees keys 0..r (nsplit 1).
 */
template <int D, int DR, int BK, int WAVES, bool CAUSAL = false>
__global__ void __launch_bounds__(WAVES * 32)
k_flash_attn_d(const float *__restrict__ q, int q_ld, const float *__restrict__ k, int k_ld,
               const float *__restrict__ v, int v_ld, uint16_t *__restrict__ out, int out_ld,
               int T, int S, int hdiv, float scale, int64_t zq, int64_t zk, int64_t zo,
               int nsplit, float *__restrict__ ws, int og) {
    constexpr int LD = D + 8, LDV = BK + 8;
    __shared__ __align__(16) wf16 sk[BK * LD];
    __shared__ __align__(16) wf16 svt[D * LDV]; /* V transposed: [d][key] */
    __shared__ __align__(16) wf16 sq[WAVES][16 * LD];
    __shared__ __align__(16) wf16 sp[WAVES][16 * BK];

    const int tid = threadIdx.x, wave = tid >> 5, lane = tid & 31;
    const int col = lane & 15, rowg = lane >> 4;
    const int h = blockIdx.y, hk = h / hdiv;
    const int rb = blockIdx.x / nsplit, sp_i = blockIdx.x % nsplit;
    const int q0 = (rb * WAVES + wave) * 16;
    const int s_per = ((S + nsplit - 1) / nsplit + BK - 1) / BK * BK;
    const int s_beg = sp_i * s_per;
    const int s_end = CAUSAL ? min(S, (rb + 1) * WAVES * 16) : min(S, s_beg + s_per);
    q += blockIdx.z * zq + h * DR;
    k += blockIdx.z * zk + hk * DR;
    v += blockIdx.z * zk + hk * DR;
    out += blockIdx.z * zo + h * DR;

    /* constant trip counts so every load of a batch is in flight before the first wait */
    constexpr int QIT = 16 * D / 4 / 32, QB = QIT % 8 == 0 ? 8 : QIT;
    static_assert((16 * D / 4) % 32 == 0 && QIT % QB == 0, "q staging");
    for (int it0 = 0; it0 < QIT; it0 += QB) {
        float4 qq[QB];
#pragma unroll
        for (int u = 0; u < QB; ++u) {
            const int idx = lane + (it0 + u) * 32;
            const int r = idx / (D / 4), d = idx % (D / 4) * 4;
            const int row = min(q0 + r, T - 1);
            qq[u] = d < DR ? *reinterpret_cast<const float4 *>(q + (size_t)row * q_ld + d)
                           : make_float4(0.f, 0.f, 0.f, 0.f);
        }
#pragma unroll
        for (int u = 0; u < QB; ++u) {
            const int idx = lane + (it0 + u) * 32;
            const int r = idx / (D / 4), d = idx % (D / 4) * 4;
            *reinterpret_cast<uint2 *>(sq[wave] + r * LD + d) = f4_to_h4(qq[u]);
        }
    }

    v8f fo[D / 16];
#pragma unroll
    for (int j = 0; j < D / 16; ++j)
        fo[j] = (v8f){};
    float row_max[8], row_sum[8];
#pragma unroll
    for (int i = 0; i < 8; ++i) {
        row_max[i] = -INFINITY;
        row_sum[i] = 0.0f;
    }

    /*
     * lanes walk keys fastest: the transposed V stores of 16 lanes are then
     * 32 contiguous bytes and the K stores hit distinct banks (d-fastest was
     * an 8-way conflict on svt). With few chunks per thread (PF) the next
     * tile is loaded into registers during this tile's MMAs.
     */
    static_assert(BK % 16 == 0, "k/v staging");
    constexpr int NT = WAVES * 32, KVC = BK * D / 4 / NT;
    constexpr bool PF = (BK * D / 4) % NT == 0 && KVC <= 6;
    float4 pk[PF ? KVC : 1], pv[PF ? KVC : 1];
    auto kv_load = [&](int kb, int idx, float4 &kk, float4 &vv) {
        const int r = idx % BK, d = idx / BK * 4, g = kb + r;
        kk = make_float4(0.f, 0.f, 0.f, 0.f);
        vv = kk;
        if (g < s_end && d < DR) {
            kk = *reinterpret_cast<const float4 *>(k + (size_t)g * k_ld + d);
            vv = *reinterpret_cast<const float4 *>(v + (size_t)g * v_ld + d);
        }
    };
    auto kv_store = [&](int idx, float4 kk, float4 vv) {
        const int r = idx % BK, d = idx / BK * 4;
        *reinterpret_cast<uint2 *>(sk + r * LD + d) = f4_to_h4(kk);
        svt[(d + 0) * LDV + r] = (wf16)vv.x;
        svt[(d + 1) * LDV + r] = (wf16)vv.y;
        svt[(d + 2) * LDV + r] = (wf16)vv.z;
        svt[(d + 3) * LDV + r] = (wf16)vv.w;
    };
    if constexpr (PF) {
        if (s_beg < s_end) {
#pragma unroll
            for (int c = 0; c < KVC; ++c)
                kv_load(s_beg, tid + c * NT, pk[c], pv[c]);
        }
    }

    for (int k0 = s_beg; k0 < s_end; k0 += BK) {
        __syncthreads();
        if constexpr (PF) {
#pragma unroll
            for (int c = 0; c < KVC; ++c)
                kv_store(tid + c * NT, pk[c], pv[c]);
        } else {
            for (int idx = tid; idx < BK * D / 4; idx += NT) {
                float4 kk, vv;
                kv_load(k0, idx, kk, vv);
                kv_store(idx, kk, vv);
            }
        }
        __syncthreads();
        if constexpr (PF) {
            if (k0 + BK < s_end) {
#pragma unroll
                for (int c = 0; c < KVC; ++c)
                    kv_load(k0 + BK, tid + c * NT, pk[c], pv[c]);
            }
        }

        v8f fs[BK / 16];
#pragma unroll
        for (int t = 0; t < BK / 16; ++t)
            fs[t] = (v8f){};
#pragma unroll
        for (int i = 0; i < D / 16; ++i) {
            const v16h fq = lds_v16h(sq[wave] + col * LD + i * 16, lane);
#pragma unroll
            for (int t = 0; t < BK / 16; ++t) {
                const v16h fk = lds_v16h(sk + (t * 16 + col) * LD + i * 16, lane);
                fs[t] = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32(fq, fk, fs[t]);
            }
        }

        float alpha[8];
#pragma unroll
        for (int i = 0; i < 8; ++i) {
            const int prow = 2 * i + rowg;
            float sc[BK / 16];
            float mx = -INFINITY;
#pragma unroll
            for (int t = 0; t < BK / 16; ++t) {
                const int g = k0 + t * 16 + col;
                sc[t] = g < s_end && (!CAUSAL || g <= q0 + prow) ? fs[t][i] * scale : -INFINITY;
                mx = fmaxf(mx, sc[t]);
            }
#pragma unroll
            for (int o = 1; o < 16; o <<= 1)
                mx = fmaxf(mx, xor16(mx, o));
            const float nm = fmaxf(row_max[i], mx);
            const float ref = nm == -INFINITY ? 0.0f : nm;
            alpha[i] = expf(row_max[i] - ref);
            float ps = 0.0f;
#pragma unroll
            for (int t = 0; t < BK / 16; ++t) {
                const float p = expf(sc[t] - ref);
                ps += p;
                sp[wave][prow * BK + t * 16 + col] = (wf16)p;
            }
#pragma unroll
            for (int o = 1; o < 16; o <<= 1)
                ps += xor16(ps, o);
            row_sum[i] = row_sum[i] * alpha[i] + ps;
            row_max[i] = nm;
        }
#pragma unroll
        for (int j = 0; j < D / 16; ++j)
#pragma unroll
            for (int i = 0; i < 8; ++i)
                fo[j][i] *= alpha[i];

#pragma unroll
        for (int t = 0; t < BK / 16; ++t) {
            const v16h fp = lds_v16h(sp[wave] + col * BK + t * 16, lane);
#pragma unroll
            for (int j = 0; j < D / 16; ++j) {
                const v16h fv = lds_v16h(svt + (j * 16 + col) * LDV + t * 16, lane);
                fo[j] = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32(fp, fv, fo[j]);
            }
        }
    }

#pragma unroll
    for (int i = 0; i < 8; ++i) {
        const int qrow = q0 + 2 * i + rowg;
        if (qrow >= T)
            continue;
        if (nsplit > 1) {
            /* ws: [nsplit][T][DR] partial O, then [nsplit][T][2] (max, sum) */
            float *po = ws + ((size_t)sp_i * T + qrow) * DR;
#pragma unroll
            for (int j = 0; j < D / 16; ++j)
                if (j * 16 + col < DR)
                    po[j * 16 + col] = fo[j][i];
            if (col == 0) {
                float *ml = ws + (size_t)nsplit * T * DR + ((size_t)sp_i * T + qrow) * 2;
                ml[0] = row_max[i];
                ml[1] = row_sum[i];
            }
            continue;
        }
        const float inv = row_sum[i] > 0.0f ? 1.0f / row_sum[i] : 0.0f;
        uint16_t *o = out + (size_t)(qrow / og) * out_ld + (qrow % og) * DR;
#pragma unroll
        for (int j = 0; j < D / 16; ++j)
            if (j * 16 + col < DR)
                o[j * 16 + col] = f2bf_w(fo[j][i] * inv);
    }
}

/*
 * 16 contiguous fp16 (32 bytes) as a WMMA operand, lanes 16-31 in the same k
 * order as 0-15. A and B must agree: mixing with lds_v16's swapped upper half
 * pairs the wrong k values.
 */
__device__ __forceinline__ v16h ld_v16h(const uint16_t *p) {
    const v4u a = reinterpret_cast<const v4u *>(p)[0];
    const v4u b = reinterpret_cast<const v4u *>(p)[1];
    return __builtin_bit_cast(v16h, __builtin_shufflevector(a, b, 0, 1, 2, 3, 4, 5, 6, 7));
}

/* The first keep halves of an 8-half chunk, the rest zeroed. */
__device__ __forceinline__ v4u keep_halves(v4u v, int keep) {
#pragma unroll
    for (int w = 0; w < 4; ++w)
        v[w] &= 2 * w + 1 < keep ? 0xffffffffu : 2 * w < keep ? 0x0000ffffu : 0u;
    return v;
}

/*
 * Head dim 256, one shared fp16 KV head with V stored transposed: q16 [T][q_ld],
 * k16 [S][k_ld], vt16 [256][vt_ld]. Columns S..vt_ld of vt16 are zeroed when
 * staged: masked keys have p = 0, but the WMMA sum still changes in the last
 * bit with the V values they meet, so stale columns would leak in. The
 * block stages each BK-key K tile and V^T tile in LDS with plain 16-byte
 * copies, the next tile prefetched into registers during the MMAs. Q is staged
 * once in LDS. RG = 2: waves work in pairs on 16 query rows; both compute the
 * full scores and softmax (same result), each accumulates half of the 256
 * output columns, so a wave's O is 64 VGPRs. RG = 1: one wave per 16 rows
 * accumulates all 256 columns (128 VGPRs of O) and computes each score once.
 * Both give identical sums, so the launcher picks RG by speed alone.
 * nsplit / ws / og as k_flash_attn_d.
 */
template <int BK, int WAVES, int RG = 2>
__global__ void __launch_bounds__(WAVES * 32)
k_flash_attn_kvt(const uint16_t *__restrict__ q16, int q_ld, const uint16_t *__restrict__ k16,
                 int k_ld, const uint16_t *__restrict__ vt16, int vt_ld,
                 uint16_t *__restrict__ out, int out_ld, int T, int S, float scale, int nsplit,
                 float *__restrict__ ws, int og) {
    constexpr int D = 256, DW = D / RG, NT = WAVES * 32, LDK = D + 8, LDV = BK + 8, LDP = BK + 8;
    constexpr int KC = BK * D / 8 / NT, VC = D * BK / 8 / NT; /* 16-byte chunks per thread */
    static_assert(WAVES % RG == 0 && KC * NT == BK * D / 8 && VC * NT == D * BK / 8, "staging");
    constexpr int QR = WAVES / RG * 16; /* query rows per block */
    __shared__ __align__(16) uint16_t sq[QR * LDK];
    __shared__ __align__(16) uint16_t sk[BK * LDK];
    __shared__ __align__(16) uint16_t sv[D * LDV];
    __shared__ __align__(16) wf16 sp[WAVES][16 * LDP];

    const int tid = threadIdx.x, wave = tid >> 5, lane = tid & 31;
    const int col = lane & 15, rowg = lane >> 4, half = RG == 2 ? wave & 1 : 0;
    const int rb = blockIdx.x / nsplit, sp_i = blockIdx.x % nsplit;
    const int q0 = (rb * (WAVES / RG) + wave / RG) * 16;
    const int s_per = ((S + nsplit - 1) / nsplit + BK - 1) / BK * BK;
    const int s_beg = sp_i * s_per, s_end = min(S, s_beg + s_per);

    for (int idx = tid; idx < QR * D / 8; idx += NT) {
        const int r = idx / (D / 8), d = idx % (D / 8) * 8;
        *reinterpret_cast<v4u *>(sq + r * LDK + d) = *reinterpret_cast<const v4u *>(
            q16 + (size_t)min(rb * QR + r, T - 1) * q_ld + d);
    }
    const uint16_t *sqw = sq + (wave / RG * 16 + col) * LDK;

    v4u rk[KC], rv[VC];
    auto load = [&](int k0) {
#pragma unroll
        for (int c = 0; c < KC; ++c) {
            const int idx = tid + c * NT, r = idx / (D / 8), d = idx % (D / 8) * 8;
            rk[c] = *reinterpret_cast<const v4u *>(k16 + (size_t)min(k0 + r, S - 1) * k_ld + d);
        }
#pragma unroll
        for (int c = 0; c < VC; ++c) {
            const int idx = tid + c * NT, d = idx / (BK / 8), kk = idx % (BK / 8) * 8;
            rv[c] = *reinterpret_cast<const v4u *>(vt16 + (size_t)d * vt_ld + k0 + kk);
            if (k0 + kk + 8 > s_end)
                rv[c] = keep_halves(rv[c], s_end - k0 - kk);
        }
    };

    v8f fo[DW / 16];
#pragma unroll
    for (int j = 0; j < DW / 16; ++j)
        fo[j] = (v8f){};
    float row_max[8], row_sum[8];
#pragma unroll
    for (int i = 0; i < 8; ++i) {
        row_max[i] = -INFINITY;
        row_sum[i] = 0.0f;
    }

    if (s_beg < s_end)
        load(s_beg);
    for (int k0 = s_beg; k0 < s_end; k0 += BK) {
        __syncthreads();
#pragma unroll
        for (int c = 0; c < KC; ++c) {
            const int idx = tid + c * NT, r = idx / (D / 8), d = idx % (D / 8) * 8;
            *reinterpret_cast<v4u *>(sk + r * LDK + d) = rk[c];
        }
#pragma unroll
        for (int c = 0; c < VC; ++c) {
            const int idx = tid + c * NT, d = idx / (BK / 8), kk = idx % (BK / 8) * 8;
            *reinterpret_cast<v4u *>(sv + d * LDV + kk) = rv[c];
        }
        __syncthreads();
        if (k0 + BK < s_end)
            load(k0 + BK);

        v8f fs[BK / 16];
#pragma unroll
        for (int t = 0; t < BK / 16; ++t)
            fs[t] = (v8f){};
#pragma unroll
        for (int i = 0; i < D / 16; ++i)
#pragma unroll
            for (int t = 0; t < BK / 16; ++t)
                fs[t] = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32(
                    ld_v16h(sqw + i * 16), ld_v16h(sk + (t * 16 + col) * LDK + i * 16), fs[t]);

        float alpha[8];
#pragma unroll
        for (int i = 0; i < 8; ++i) {
            const int prow = 2 * i + rowg;
            float sc[BK / 16];
            float mx = -INFINITY;
#pragma unroll
            for (int t = 0; t < BK / 16; ++t) {
                const int g = k0 + t * 16 + col;
                sc[t] = g < s_end ? fs[t][i] * scale : -INFINITY;
                mx = fmaxf(mx, sc[t]);
            }
#pragma unroll
            for (int o = 1; o < 16; o <<= 1)
                mx = fmaxf(mx, xor16(mx, o));
            const float nm = fmaxf(row_max[i], mx);
            const float ref = nm == -INFINITY ? 0.0f : nm;
            alpha[i] = expf(row_max[i] - ref);
            float ps = 0.0f;
#pragma unroll
            for (int t = 0; t < BK / 16; ++t) {
                const float p = expf(sc[t] - ref);
                ps += p;
                sp[wave][prow * LDP + t * 16 + col] = (wf16)p;
            }
#pragma unroll
            for (int o = 1; o < 16; o <<= 1)
                ps += xor16(ps, o);
            row_sum[i] = row_sum[i] * alpha[i] + ps;
            row_max[i] = nm;
        }
#pragma unroll
        for (int j = 0; j < DW / 16; ++j)
#pragma unroll
            for (int i = 0; i < 8; ++i)
                fo[j][i] *= alpha[i];

#pragma unroll
        for (int t = 0; t < BK / 16; ++t) {
            const v16h fp =
                ld_v16h(reinterpret_cast<const uint16_t *>(sp[wave] + col * LDP + t * 16));
#pragma unroll
            for (int j = 0; j < DW / 16; ++j)
                fo[j] = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32(
                    fp, ld_v16h(sv + (half * DW + j * 16 + col) * LDV + t * 16), fo[j]);
        }
    }

#pragma unroll
    for (int i = 0; i < 8; ++i) {
        const int qrow = q0 + 2 * i + rowg;
        if (qrow >= T)
            continue;
        if (nsplit > 1) {
            float *po = ws + ((size_t)sp_i * T + qrow) * D + half * DW;
#pragma unroll
            for (int j = 0; j < DW / 16; ++j)
                po[j * 16 + col] = fo[j][i];
            if (col == 0 && half == 0) {
                float *ml = ws + (size_t)nsplit * T * D + ((size_t)sp_i * T + qrow) * 2;
                ml[0] = row_max[i];
                ml[1] = row_sum[i];
            }
            continue;
        }
        const float inv = row_sum[i] > 0.0f ? 1.0f / row_sum[i] : 0.0f;
        uint16_t *o = out + (size_t)(qrow / og) * out_ld + (qrow % og) * D + half * DW;
#pragma unroll
        for (int j = 0; j < DW / 16; ++j)
            o[j * 16 + col] = f2bf_w(fo[j][i] * inv);
    }
}

/* Merges the nsplit partial softmax blocks of k_flash_attn_d; one block per row. */
__global__ void k_flash_combine(const float *__restrict__ ws, uint16_t *__restrict__ out,
                                int out_ld, int og, int T, int DR, int nsplit) {
    const int row = blockIdx.x;
    out += (size_t)(row / og) * out_ld + (row % og) * DR;
    const float *ml = ws + (size_t)nsplit * T * DR;
    float M = -INFINITY;
    for (int s = 0; s < nsplit; ++s)
        M = fmaxf(M, ml[((size_t)s * T + row) * 2]);
    const float ref = M == -INFINITY ? 0.0f : M;
    float L = 0.0f;
    for (int s = 0; s < nsplit; ++s) {
        const float *p = ml + ((size_t)s * T + row) * 2;
        L += p[1] * expf(p[0] - ref);
    }
    const float inv = L > 0.0f ? 1.0f / L : 0.0f;
    __shared__ float wsh[64];
    for (int s = threadIdx.x; s < nsplit; s += blockDim.x)
        wsh[s] = expf(ml[((size_t)s * T + row) * 2] - ref);
    __syncthreads();
    /* DR % 4 == 0 */
    for (int d = threadIdx.x * 4; d < DR; d += blockDim.x * 4) {
        float4 o = make_float4(0.f, 0.f, 0.f, 0.f);
        for (int s = 0; s < nsplit; ++s) {
            const float w = wsh[s];
            const float4 p = *reinterpret_cast<const float4 *>(ws + ((size_t)s * T + row) * DR + d);
            o.x += p.x * w; o.y += p.y * w; o.z += p.z * w; o.w += p.w * w;
        }
        out[d + 0] = f2bf_w(o.x * inv);
        out[d + 1] = f2bf_w(o.y * inv);
        out[d + 2] = f2bf_w(o.z * inv);
        out[d + 3] = f2bf_w(o.w * inv);
    }
}

/*
 * Unmasked flash attention on fp16 inputs, head dim 64: each wave owns 16
 * queries of one head; the block stages 64-key K tiles and transposed V tiles
 * in LDS, the next tile's global reads in flight during this tile's MMAs. One
 * LDS buffer (37 KB) lets three blocks share a WGP; double buffering fits two
 * and was 8% slower. The operands keep rocWMMA's lane order (lds_v16):
 * ld_v16h's plain order changes the rounding of the odd rows.
 */
template <int WAVES>
__global__ void __launch_bounds__(WAVES * 32)
k_flash_attn16(const uint16_t *__restrict__ q, int q_ld, const uint16_t *__restrict__ k, int k_ld,
               const uint16_t *__restrict__ v, int v_ld, uint16_t *__restrict__ out, int out_ld,
               int T, int S, float scale, int64_t zq, int64_t zk, int64_t zo) {
    constexpr int D = 64, BK = 64, LD = D + 8, LDV = BK + 8, LDP = BK + 8, NT = WAVES * 32;
    constexpr int KC = BK * D / 8 / NT; /* 16-byte chunks per thread per matrix */
    static_assert(KC * NT == BK * D / 8, "staging");
    __shared__ __align__(16) uint16_t sk[BK * LD];
    __shared__ __align__(16) uint16_t svt[D * LDV]; /* V transposed: [d][key] */
    __shared__ __align__(16) wf16 sp[WAVES][16 * LDP];

    const int tid = threadIdx.x, wave = tid >> 5, lane = tid & 31;
    const int col = lane & 15, rowg = lane >> 4;
    const int h = blockIdx.y;
    const int q0 = (blockIdx.x * WAVES + wave) * 16;
    q += blockIdx.z * zq + h * D;
    k += blockIdx.z * zk + h * D;
    v += blockIdx.z * zk + h * D;
    out += blockIdx.z * zo + h * D;

    const int qb = min(q0, T - 16);
    v16h fq[D / 16];
#pragma unroll
    for (int i = 0; i < D / 16; ++i)
        fq[i] = __builtin_bit_cast(v16h, lds_v16(q + (size_t)(qb + col) * q_ld + i * 16, lane));

    v8f fo[D / 16];
#pragma unroll
    for (int j = 0; j < D / 16; ++j)
        fo[j] = (v8f){};
    float row_max[8], row_sum[8];
#pragma unroll
    for (int i = 0; i < 8; ++i) {
        row_max[i] = -INFINITY;
        row_sum[i] = 0.0f;
    }

    /*
     * K: 8 lanes per 128-byte key row. V: lanes walk keys fastest, so each of
     * the 8 transposed 2-byte stores per chunk covers 64 contiguous bytes.
     */
    v4u rk[KC], rv[KC];
    auto fetch = [&](int k0) {
#pragma unroll
        for (int c = 0; c < KC; ++c) {
            const int idx = tid + c * NT;
            rk[c] = *reinterpret_cast<const v4u *>(
                k + (size_t)min(k0 + (idx >> 3), S - 1) * k_ld + (idx & 7) * 8);
            rv[c] = *reinterpret_cast<const v4u *>(
                v + (size_t)min(k0 + idx % BK, S - 1) * v_ld + idx / BK * 8);
        }
    };
    fetch(0);
    const int nt = (S + BK - 1) / BK;
    for (int t = 0; t < nt; ++t) {
        const int k0 = t * BK;
        if (t)
            __syncthreads();
#pragma unroll
        for (int c = 0; c < KC; ++c) {
            const int idx = tid + c * NT;
            *reinterpret_cast<v4u *>(&sk[(idx >> 3) * LD + (idx & 7) * 8]) = rk[c];
            uint16_t *vt = &svt[idx / BK * 8 * LDV + idx % BK];
#pragma unroll
            for (int e = 0; e < 4; ++e) {
                vt[(2 * e) * LDV] = (uint16_t)rv[c][e];
                vt[(2 * e + 1) * LDV] = (uint16_t)(rv[c][e] >> 16);
            }
        }
        __syncthreads();
        if (t + 1 < nt)
            fetch(k0 + BK);

        v8f fs[BK / 16];
#pragma unroll
        for (int c = 0; c < BK / 16; ++c) {
            fs[c] = (v8f){};
#pragma unroll
            for (int i = 0; i < D / 16; ++i)
                fs[c] = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32(
                    fq[i],
                    lds_v16h(reinterpret_cast<const wf16 *>(sk) + (c * 16 + col) * LD + i * 16, lane),
                    fs[c]);
        }

        float alpha[8];
#pragma unroll
        for (int i = 0; i < 8; ++i) {
            const int prow = 2 * i + rowg;
            float sc[BK / 16];
            float mx = -INFINITY;
#pragma unroll
            for (int c = 0; c < BK / 16; ++c) {
                const int g = k0 + c * 16 + col;
                sc[c] = g < S ? fs[c][i] * scale : -INFINITY;
                mx = fmaxf(mx, sc[c]);
            }
#pragma unroll
            for (int o = 1; o < 16; o <<= 1)
                mx = fmaxf(mx, xor16(mx, o));
            const float nm = fmaxf(row_max[i], mx);
            alpha[i] = expf(row_max[i] - nm);
            float ps = 0.0f;
#pragma unroll
            for (int c = 0; c < BK / 16; ++c) {
                const float p = expf(sc[c] - nm);
                ps += p;
                sp[wave][prow * LDP + c * 16 + col] = (wf16)p;
            }
#pragma unroll
            for (int o = 1; o < 16; o <<= 1)
                ps += xor16(ps, o);
            row_sum[i] = row_sum[i] * alpha[i] + ps;
            row_max[i] = nm;
        }
#pragma unroll
        for (int j = 0; j < D / 16; ++j)
#pragma unroll
            for (int i = 0; i < 8; ++i)
                fo[j][i] *= alpha[i];

#pragma unroll
        for (int c = 0; c < BK / 16; ++c) {
            const v16h fp = lds_v16h(sp[wave] + col * LDP + c * 16, lane);
#pragma unroll
            for (int j = 0; j < D / 16; ++j)
                fo[j] = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32(
                    fp,
                    lds_v16h(reinterpret_cast<const wf16 *>(svt) + (j * 16 + col) * LDV + c * 16, lane),
                    fo[j]);
        }
    }

    if (q0 >= T)
        return;
#pragma unroll
    for (int i = 0; i < 8; ++i) {
        const int qrow = q0 + 2 * i + rowg;
        const float inv = 1.0f / row_sum[i];
#pragma unroll
        for (int j = 0; j < D / 16; ++j)
            out[(size_t)qrow * out_ld + j * 16 + col] = f2bf_w(fo[j][i] * inv);
    }
}

/*
 * Short-query attention over an fp16 K/V cache [S][Hkv*64] (row stride kv_ld).
 * A block owns 16 queries of one head; its 4 waves take interleaved 16-key
 * tiles straight from global memory and merge (max, sum, O) through LDS.
 * Reads up to 15 rows past S, which must be finite (they are masked to 0).
 */
template <int NW, bool MASK>
__global__ void __launch_bounds__(NW * 32)
k_attn_kv16(const float *__restrict__ q, int q_ld, const uint16_t *__restrict__ k16,
            const uint16_t *__restrict__ v16, int kv_ld, const float *__restrict__ mask,
            uint16_t *__restrict__ out, int out_ld, int T, int S, int Hq, int Hkv, float scale) {
    constexpr int D = 64, LD = D + 8, LDV = 16 + 8;
    constexpr int LOOP_B = NW * (16 * 16 + D * LDV) * 2, MERGE_B = NW * 16 * (D + 1) * 4;
    __shared__ __align__(16) wf16 sq[16 * LD];
    __shared__ __align__(16) unsigned char smem[LOOP_B > MERGE_B ? LOOP_B : MERGE_B];
    __shared__ float sm[NW][16], sl[NW][16];
    /* per wave: P tile and transposed V tile in the loop, partial O in the merge */
    wf16 *sp = reinterpret_cast<wf16 *>(smem) + (threadIdx.x >> 5) * (16 * 16 + D * LDV);
    wf16 *svt = sp + 16 * 16;
    float (*so)[16][D + 1] = reinterpret_cast<float (*)[16][D + 1]>(smem);

    const int tid = threadIdx.x, wave = tid >> 5, lane = tid & 31;
    const int col = lane & 15, rowg = lane >> 4;
    const int h = blockIdx.y, hk = h / (Hq / Hkv);
    const int q0 = blockIdx.x * 16;
    const uint16_t *kp = k16 + hk * D;
    const uint16_t *vp = v16 + hk * D;

    int qrow[8];
#pragma unroll
    for (int i = 0; i < 8; ++i)
        qrow[i] = min(q0 + 2 * i + rowg, T - 1);

    /*
     * Registers for one key tile: K as this lane's 8 dims of key `col` per
     * fragment, V as 8 dims x 4 of key `col` (lanes 16-31 take dims 8..15 of
     * each 16), and the 8 mask values. Two sets alternate so the next tile's
     * loads are in flight during the current tile's math (one set made the
     * compiler copy registers and wait on them every iteration), the first
     * ones already during the Q staging. Loads are unconditional (a wave past
     * its last tile reloads it) so no branch makes the compiler wait early.
     */
    struct tile_regs {
        v4u k[D / 16], v[D / 16];
        float m[8];
    };
    auto fetch = [&](tile_regs &t, int k0) {
        const uint16_t *kk = kp + (size_t)(k0 + col) * kv_ld + (lane & 16) / 2;
        const uint16_t *vv = vp + (size_t)(k0 + col) * kv_ld + (lane & 16) / 2;
#pragma unroll
        for (int i = 0; i < D / 16; ++i) {
            t.k[i] = *reinterpret_cast<const v4u *>(kk + i * 16);
            t.v[i] = *reinterpret_cast<const v4u *>(vv + i * 16);
        }
        const int g = min(k0 + col, S - 1);
#pragma unroll
        for (int i = 0; i < 8; ++i)
            t.m[i] = MASK ? mask[(size_t)qrow[i] * S + g] : 0.0f;
    };
    tile_regs ta, tb;
    fetch(ta, wave * 16 < S ? wave * 16 : 0);

    for (int idx = tid; idx < 16 * D / 4; idx += NW * 32) {
        const int r = idx / (D / 4), d = idx % (D / 4) * 4;
        const int row = min(q0 + r, T - 1);
        *reinterpret_cast<uint2 *>(sq + r * LD + d) =
            f4_to_h4(*reinterpret_cast<const float4 *>(q + (size_t)row * q_ld + h * D + d));
    }
    __syncthreads();
    v16h fq[D / 16];
#pragma unroll
    for (int i = 0; i < D / 16; ++i)
        fq[i] = lds_v16h(sq + col * LD + i * 16, lane);

    v8f fo[D / 16];
#pragma unroll
    for (int j = 0; j < D / 16; ++j)
        fo[j] = (v8f){};
    float row_max[8], row_sum[8];
#pragma unroll
    for (int i = 0; i < 8; ++i) {
        row_max[i] = -INFINITY;
        row_sum[i] = 0.0f;
    }

    auto step = [&](const tile_regs &t, int k0) {
        v16h fk[D / 16];
#pragma unroll
        for (int i = 0; i < D / 16; ++i) {
            fk[i] = __builtin_bit_cast(v16h, x16_v16(t.k[i]));
            const uint16_t *e = reinterpret_cast<const uint16_t *>(&t.v[i]);
#pragma unroll
            for (int u = 0; u < 8; ++u)
                reinterpret_cast<uint16_t *>(svt)[(i * 16 + (lane & 16) / 2 + u) * LDV + col] = e[u];
        }
        const float *mk = t.m;

        v8f fs = (v8f){};
#pragma unroll
        for (int i = 0; i < D / 16; ++i)
            fs = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32(fq[i], fk[i], fs);

        const int g = k0 + col;
        float alpha[8];
#pragma unroll
        for (int i = 0; i < 8; ++i) {
            const int prow = 2 * i + rowg;
            float val = -INFINITY;
            if (g < S) {
                val = fs[i] * scale;
                if (MASK)
                    val += mk[i];
            }
            float mx = val;
#pragma unroll
            for (int o = 1; o < 16; o <<= 1)
                mx = fmaxf(mx, xor16(mx, o));
            const float nm = fmaxf(row_max[i], mx);
            const float ref = nm == -INFINITY ? 0.0f : nm;
            alpha[i] = expf(row_max[i] - ref);
            const float p = expf(val - ref);
            sp[prow * 16 + col] = (wf16)p;
            float ps = p;
#pragma unroll
            for (int o = 1; o < 16; o <<= 1)
                ps += xor16(ps, o);
            row_sum[i] = row_sum[i] * alpha[i] + ps;
            row_max[i] = nm;
        }
#pragma unroll
        for (int j = 0; j < D / 16; ++j)
#pragma unroll
            for (int i = 0; i < 8; ++i)
                fo[j][i] *= alpha[i];
        const v16h fp = lds_v16h(sp + col * 16, lane);
#pragma unroll
        for (int j = 0; j < D / 16; ++j)
            fo[j] = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32(
                fp, lds_v16h(svt + (j * 16 + col) * LDV, lane), fo[j]);
    };
    for (int k0 = wave * 16; k0 < S; k0 += 2 * NW * 16) {
        const int k1 = k0 + NW * 16, k2 = k1 + NW * 16;
        fetch(tb, k1 < S ? k1 : k0);
        step(ta, k0);
        if (k1 >= S)
            break;
        fetch(ta, k2 < S ? k2 : k1);
        step(tb, k1);
    }

    __syncthreads(); /* so aliases the other waves' loop buffers */
#pragma unroll
    for (int i = 0; i < 8; ++i) {
        const int prow = 2 * i + rowg;
#pragma unroll
        for (int j = 0; j < D / 16; ++j)
            so[wave][prow][j * 16 + col] = fo[j][i];
        if (col == 0) {
            sm[wave][prow] = row_max[i];
            sl[wave][prow] = row_sum[i];
        }
    }
    __syncthreads();
    /* per (wave, row) merge weight: se = expf(sm - M), M the row's max over waves */
    __shared__ float se[NW][16];
    __shared__ int mfin[16];
    if (tid < NW * 16) {
        const int w = tid / 16, r = tid % 16;
        float M = -INFINITY;
#pragma unroll
        for (int x = 0; x < NW; ++x)
            M = fmaxf(M, sm[x][r]);
        se[w][r] = M != -INFINITY && sm[w][r] != -INFINITY ? expf(sm[w][r] - M) : 0.0f;
        if (w == 0)
            mfin[r] = M != -INFINITY;
    }
    __syncthreads();
    for (int idx = tid; idx < 16 * D; idx += NW * 32) {
        const int r = idx / D, d = idx % D;
        const int qr = q0 + r;
        if (qr >= T)
            continue;
        float num = 0.0f, den = 0.0f;
        if (mfin[r]) {
#pragma unroll
            for (int w = 0; w < NW; ++w) {
                if (sm[w][r] == -INFINITY)
                    continue;
                const float e = se[w][r];
                num += e * so[w][r][d];
                den += e * sl[w][r];
            }
        }
        out[(size_t)qr * out_ld + h * D + d] = f2bf_w(den > 0.0f ? num / den : 0.0f);
    }
}
#endif /* VLA_HAVE_WMMA */

__global__ void k_f32_to_f16_2d(const float *src, int src_ld, uint16_t *dst, int dst_ld,
                                int rows, int cols) {
    const int r = blockIdx.y;
    for (int c = blockIdx.x * blockDim.x + threadIdx.x; c < cols; c += gridDim.x * blockDim.x) {
        const __half hv = __float2half_rn(src[(size_t)r * src_ld + c]);
        dst[(size_t)r * dst_ld + c] = *reinterpret_cast<const uint16_t *>(&hv);
    }
    (void)rows;
}

extern "C" void vk_f32_to_f16_2d(const float *src, int src_ld, uint16_t *dst, int dst_ld,
                                 int rows, int cols, hipStream_t s) {
    if (rows <= 0)
        return;
    dim3 grid((cols + 255) / 256, rows);
    k_f32_to_f16_2d<<<grid, 256, 0, s>>>(src, src_ld, dst, dst_ld, rows, cols);
}

extern "C" int vk_attn_kv16(const float *q, int q_ld, const uint16_t *k16, const uint16_t *v16,
                            int kv_ld, const float *mask, uint16_t *out, int out_ld, int T, int S,
                            int Hq, int Hkv, float scale, hipStream_t s) {
#if VLA_HAVE_WMMA
    dim3 grid((T + 15) / 16, Hq);
    /* the loop is latency-bound; 8 waves measured best on gfx1151 for S ~ 100-250 */
    static int nw_env = -1;
    if (nw_env < 0) {
        const char *e = getenv("VLA_HIP_ATTN_WAVES");
        nw_env = e ? atoi(e) : 0;
    }
    const int tiles = (S + 15) / 16;
    const int nw = nw_env ? nw_env : (tiles > 4 ? 8 : 4);
#define KV16(W, M) k_attn_kv16<W, M><<<grid, W * 32, 0, s>>>(q, q_ld, k16, v16, kv_ld, mask, out, \
                                                         out_ld, T, S, Hq, Hkv, scale)
    if (nw >= 12) {
        if (mask) KV16(12, true); else KV16(12, false);
    } else if (nw >= 8) {
        if (mask) KV16(8, true); else KV16(8, false);
    } else {
        if (mask) KV16(4, true); else KV16(4, false);
    }
#undef KV16
    return hipGetLastError() == hipSuccess ? 0 : -1;
#else
    (void)q; (void)q_ld; (void)k16; (void)v16; (void)kv_ld; (void)mask; (void)out; (void)out_ld;
    (void)T; (void)S; (void)Hq; (void)Hkv; (void)scale; (void)s;
    return -1;
#endif
}

extern "C" int vk_gemm_bf16_ldw(const uint16_t *W, int ldw, const uint16_t *X, int ldx, void *Yv,
                                int ldy, int N, int K, int T, float beta, const float *bias,
                                int epi, hipStream_t s) {
#if VLA_HAVE_WMMA
    if (N % 16 || K % 16 || T <= 0 || ldw < K)
        return -1;
    const int tiled_ok = K % 32 == 0 && ldx % 8 == 0 && ldw % 8 == 0 &&
                         ((uintptr_t)X & 15) == 0 && ((uintptr_t)W & 15) == 0;
    static int force_skinny = -1;
    if (force_skinny < 0) {
        const char *e = getenv("VLA_HIP_GEMM_SKINNY");
        force_skinny = e && *e && e[0] != '0';
    }
    const int tiled = T > 64 && tiled_ok && !force_skinny;
    if ((bias || epi != VK_EPI_F32 || ldw != K) && !tiled)
        return -1;
    float *Y = static_cast<float *>(Yv);
    if (T <= 64 && force_skinny)
        launch_gemm<4, 1, 8>(W, X, ldx, Y, ldy, N, K, T, beta, s);
    else if (T <= 64) {
        /* aim for >= 160 blocks; every wave keeps at least one 16-wide K slice */
        const int tiles = N / 16;
        static int ks_env = -1;
        if (ks_env < 0) {
            const char *e = getenv("VLA_HIP_KSPLIT");
            ks_env = e ? atoi(e) : 0;
        }
        /* split-K measured slower at every denoise shape; keep it opt-in */
        int ksplit = ks_env > 0 ? ks_env : 1;
        ksplit = min(ksplit, max(1, K / 128));
        if (ksplit > 1 && stream_ws((size_t)ksplit * T * N, (size_t)tiles))
            ksplit = 1;
        k_gemm_bf16_stream<<<dim3(tiles, ksplit), 256, 0, s>>>(W, X, ldx, Y, ldy, N, K, T, beta,
                                                               g_ws, g_cnt);
    }
    else if (tiled) {
        static int tcfg = -1;
        if (tcfg < 0) {
            const char *e = getenv("VLA_HIP_TILED_CFG");
            tcfg = e ? atoi(e) : 0;
        }
        /* gfx1151 measurements (tests/test_kernels --bench-shape, 3 repeats): the
         * tile config does not change the k order unless rot is set */
        int cfg = tcfg;
        if (epi == VK_EPI_GEGLU_IL16) {
            /* needs wave tiles with gate / up fragment pairs (WN % 32 == 0); 96x256
             * with 48x64 waves and one LDS buffer: 2.06 vs 2.10 ms with two and
             * 2.55 ms for 128x128 at the pi05 prefix (562 x 32768 x 2048) */
            if (N % 32)
                return -1;
            cfg = tcfg >= 15 ? tcfg : 30;
        } else if (cfg == 0 && ldw != K) {
            /* padded rows (pi05 prefix, T = 525-712): 64x64 BK 64 with 32x32 waves
             * and one LDS buffer for K=16384 (5-11% faster than two buffers);
             * N=2048 one buffer, 96x128 up to T=576 and 64x128 BK 64 above (14-28%
             * faster than 64x64 BK 64); 64x64 for N=2560; 128x128 for the wide shapes */
            cfg = K > 4096 ? (K % 64 == 0 ? 31 : 3)
                  : N <= 2048 && K % 64 == 0 ? (T <= 576 ? 29 : 27) : N <= 4096 ? 11 : 3;
        } else if (cfg == 0 && T >= 512) {
            /* power-of-two K: 128x64 / BK 64 for K=16384, 64x64 for N>=8192;
             * vision shapes (N <= 4352): 64x64 BK 64. SmolVLA's tower (K = 768;
             * fc2 K = 3072, N = 768) takes one-LDS-buffer tiles, 13-17% faster
             * at T = 1024-3072: 96x128 for N >= 2304 from T = 2048, else 64x64;
             * fc2 128x128 at T <= 1024 (one round of blocks), else 64x128 */
            if (K >= 8192 && K % 64 == 0)
                cfg = 6;
            else if (K == 768)
                cfg = N >= 2304 && T >= 2048 ? 29 : 24;
            else if (K == 3072 && N <= 1024)
                cfg = T <= 1024 ? 26 : 27;
            else if (K % 64 == 0 && N <= 4352)
                cfg = 5;
            else
                cfg = K >= 2048 || N >= 8192 ? 4 : 3;
        }
#define TILED(BM, BN, WM, WN, BK, ...)                                                    \
    k_gemm_bf16_tiled<BM, BN, WM, WN, BK, ##__VA_ARGS__>                                  \
        <<<dim3((T + BM - 1) / BM, (N + BN - 1) / BN), (BM / WM) * (BN / WN) * 32, 0, s>>>( \
            W, X, ldx, Yv, ldy, N, K, T, beta, bias, epi, rot, ldw)
        static int krot = -2;
        if (krot == -2) {
            const char *e = getenv("VLA_HIP_KROT");
            krot = e ? atoi(e) : -1;
        }
        /* power-of-two row strides put concurrent blocks on the same channels */
        const int rot = krot >= 0 ? krot : ldw == K && K >= 2048 && (K & (K - 1)) == 0;
        const int bk64 = K % 64 == 0;
        if (cfg == 1 || cfg == 0)
            TILED(64, 128, 32, 32, 32);
        else if (cfg == 4)
            TILED(64, 64, 32, 16, 32);
        else if (cfg == 2)
            TILED(128, 64, 32, 32, 32);
        else if (cfg == 5 && bk64)
            TILED(64, 64, 32, 16, 64);
        else if (cfg == 6 && bk64)
            TILED(128, 64, 32, 32, 64);
        else if (cfg == 7 && bk64)
            TILED(64, 128, 32, 32, 64);
        else if (cfg == 8)
            TILED(96, 96, 48, 48, 32);
        else if (cfg == 9 && bk64)
            TILED(96, 96, 48, 48, 64);
        else if (cfg == 10)
            TILED(128, 128, 64, 64, 32);
        else if (cfg == 11)
            TILED(64, 64, 32, 32, 32);
        else if (cfg == 12)
            TILED(128, 64, 64, 32, 32);
        else if (cfg == 13 && bk64)
            TILED(64, 64, 32, 32, 64);
        else if (cfg == 14)
            TILED(64, 128, 32, 64, 32);
        else if (cfg == 15)
            TILED(96, 128, 48, 32, 32);
        else if (cfg == 16)
            TILED(192, 128, 64, 32, 32);
        else if (cfg == 17)
            TILED(96, 128, 32, 32, 32);
        else if (cfg == 18)
            TILED(96, 256, 48, 64, 32);
        else if (cfg == 19 && bk64)
            TILED(96, 64, 48, 32, 64);
        else if (cfg == 20)
            TILED(128, 256, 64, 64, 32);
        else if (cfg == 21)
            TILED(64, 256, 64, 64, 32);
        else if (cfg == 22)
            TILED(96, 192, 48, 64, 32);
        else if (cfg == 23)
            TILED(96, 256, 96, 32, 32);
        else if (cfg == 24 && bk64)
            TILED(64, 64, 32, 16, 64, 0);
        else if (cfg == 26 && bk64)
            TILED(128, 128, 64, 32, 64, 0);
        else if (cfg == 27 && bk64)
            TILED(64, 128, 32, 32, 64, 0);
        else if (cfg == 29)
            TILED(96, 128, 32, 32, 32, 0);
        else if (cfg == 30)
            TILED(96, 256, 48, 64, 32, 0);
        else if (cfg == 31 && bk64)
            TILED(64, 64, 32, 32, 64, 0);
        else
            TILED(128, 128, 64, 32, 32);
#undef TILED
    } else if (T <= 128)
        launch_gemm<8, 1, 4>(W, X, ldx, Y, ldy, N, K, T, beta, s);
    else if (T <= 192)
        launch_gemm<12, 1, 4>(W, X, ldx, Y, ldy, N, K, T, beta, s);
    else if (N % 32 == 0)
        launch_gemm<4, 2, 4>(W, X, ldx, Y, ldy, N, K, T, beta, s);
    else
        launch_gemm<8, 1, 4>(W, X, ldx, Y, ldy, N, K, T, beta, s);
    return hipGetLastError() == hipSuccess ? 0 : -1;
#else
    (void)W; (void)ldw; (void)X; (void)ldx; (void)Yv; (void)ldy; (void)N; (void)K; (void)T;
    (void)beta; (void)bias; (void)epi; (void)s;
    return -1;
#endif
}

extern "C" int vk_gemm_bf16_ex(const uint16_t *W, const uint16_t *X, int ldx, void *Yv, int ldy,
                               int N, int K, int T, float beta, const float *bias, int epi,
                               hipStream_t s) {
    return vk_gemm_bf16_ldw(W, K, X, ldx, Yv, ldy, N, K, T, beta, bias, epi, s);
}

extern "C" int vk_gemm_bf16(const uint16_t *W, const uint16_t *X, int ldx, float *Y, int ldy,
                            int N, int K, int T, float beta, hipStream_t s) {
    return vk_gemm_bf16_ex(W, X, ldx, Y, ldy, N, K, T, beta, NULL, VK_EPI_F32, s);
}

extern "C" int vk_have_wmma(void) { return VLA_HAVE_WMMA; }

extern "C" int vk_pack_bf16(const uint16_t *W, uint16_t *P, int N, int K, hipStream_t s) {
#if VLA_HAVE_WMMA
    if (N % 16 || K % 16)
        return -1;
    const int64_t n = (int64_t)N * K;
    k_pack_bf16<<<(unsigned)((n + 255) / 256), 256, 0, s>>>(W, P, N, K);
    return hipGetLastError() == hipSuccess ? 0 : -1;
#else
    (void)W; (void)P; (void)N; (void)K; (void)s;
    return -1;
#endif
}

extern "C" int vk_pack_bf16_grp(const uint16_t *W, uint16_t *P, int N, int K, hipStream_t s) {
#if VLA_HAVE_WMMA
    if (N % (16 * VK_PACK_GROUP) || K % 16)
        return -1;
    const int64_t n = (int64_t)N * K;
    k_pack_bf16_grp<VK_PACK_GROUP><<<(unsigned)((n + 255) / 256), 256, 0, s>>>(W, P, N, K);
    return hipGetLastError() == hipSuccess ? 0 : -1;
#else
    (void)W; (void)P; (void)N; (void)K; (void)s;
    return -1;
#endif
}

extern "C" int vk_quant_pack_i8(const uint16_t *W, uint8_t *P, float *scale, int N, int K,
                                hipStream_t s) {
#if VLA_HAVE_WMMA
    if (N % 16 || K % 16)
        return -1;
    const int64_t n = (int64_t)N * K;
    k_absmax_rows<<<N, 256, 0, s>>>(W, K, scale);
    k_pack_i8<<<(unsigned)((n + 255) / 256), 256, 0, s>>>(W, scale, P, N, K);
    return hipGetLastError() == hipSuccess ? 0 : -1;
#else
    (void)W; (void)P; (void)scale; (void)N; (void)K; (void)s;
    return -1;
#endif
}

#if VLA_HAVE_WMMA
template <typename WT, int EPI, int G = 1>
static void launch_packed(const WT *P, const float *wscale, const uint16_t *X, int ldx, void *Y,
                          int ldy, int N, int K, int T, float beta, const float *bias, int cfg,
                          hipStream_t s) {
    const int nt = N / 16;
#define PK(KS, RF, NF) \
    k_gemm_bf16_packed<KS, RF, NF, WT, EPI, G><<<(unsigned)(nt / NF), KS * 32, 0, s>>>( \
        P, wscale, X, ldx, Y, ldy, N, K, T, beta, bias, vk_rope_out{})
    if (T > 128) {
        PK(4, 12, 1);
    } else if (T > 64) {
        /* two column tiles per block halve activation traffic; worth it once >= 50 blocks remain */
        if (nt >= 100 && nt % 2 == 0 && cfg != 1) PK(4, 8, 2);
        else PK(4, 8, 1);
    } else {
        if constexpr (EPI == PK_F32) {
            if (cfg == 1 && nt % 2 == 0) { PK(8, 4, 2); return; }
            if (cfg == 2 && nt % 2 == 0) { PK(4, 4, 2); return; }
            if (cfg == 3) { PK(4, 4, 1); return; }
            /* bf16, N = 1024 (pi0.5's o / down): two column tiles per block, 23.5 -> 23.0 us
             * at K = 2048 and 43.3 -> 41.9 at K = 4096; slower at N = 768 / 1536 and int8 */
            if (cfg == 0 && sizeof(WT) == 2 && nt == 64) { PK(8, 4, 2); return; }
        }
        /* T <= 48 (the DiTs' 40 / 41 rows): three row fragments, the rows past 48 are never
         * stored; int8 o / down 20.2 -> 14.7 / 65.8 -> 48.1 us at 41 rows, bf16 1-4% */
        if (cfg == 0 && T <= 48) { PK(8, 3, 1); return; }
        PK(8, 4, 1);
    }
#undef PK
}

template <typename WT, int G = 1>
static int gemm_packed(const WT *P, const float *wscale, const uint16_t *X, int ldx, void *Y,
                       int ldy, int N, int K, int T, float beta, const float *bias, int epi,
                       hipStream_t s) {
    if (N % (16 * G) || K % (16 * (int)sizeof(WT)) || T <= 0 || T > 192 || ldx % 8 ||
        ((uintptr_t)X & 15))
        return -1;
    if (epi != VK_EPI_F32 && (beta != 0.0f || (epi != VK_EPI_GELU_BF16 && epi != VK_EPI_GELU_BF16_LUT)))
        return -1;
    static int cfg = -1;
    if (cfg < 0) {
        const char *e = getenv("VLA_HIP_PACKED_CFG");
        cfg = e ? atoi(e) : 0;
    }
    /* VLA_HIP_PACKED_CFG picks a variant for tuning; 0 is the measured default */
    if (epi == VK_EPI_GELU_BF16)
        launch_packed<WT, PK_GELU, G>(P, wscale, X, ldx, Y, ldy, N, K, T, beta, bias, cfg, s);
    else if (epi == VK_EPI_GELU_BF16_LUT)
        launch_packed<WT, PK_GELU_LUT, G>(P, wscale, X, ldx, Y, ldy, N, K, T, beta, bias, cfg, s);
    else
        launch_packed<WT, PK_F32, G>(P, wscale, X, ldx, Y, ldy, N, K, T, beta, bias, cfg, s);
    return hipGetLastError() == hipSuccess ? 0 : -1;
}
#endif

extern "C" int vk_gemm_packed_ex(const void *P, const float *scale, const uint16_t *X, int ldx,
                                 void *Y, int ldy, int N, int K, int T, float beta,
                                 const float *bias, int epi, hipStream_t s) {
#if VLA_HAVE_WMMA
    if (scale)
        return gemm_packed(static_cast<const uint8_t *>(P), scale, X, ldx, Y, ldy, N, K, T, beta,
                           bias, epi, s);
    return gemm_packed(static_cast<const uint16_t *>(P), (const float *)NULL, X, ldx, Y, ldy, N, K,
                       T, beta, bias, epi, s);
#else
    (void)P; (void)scale; (void)X; (void)ldx; (void)Y; (void)ldy; (void)N; (void)K; (void)T;
    (void)beta; (void)bias; (void)epi; (void)s;
    return -1;
#endif
}

extern "C" int vk_gemm_packed_ex_grp(const uint16_t *P, const uint16_t *X, int ldx, void *Y,
                                     int ldy, int N, int K, int T, float beta, const float *bias,
                                     int epi, hipStream_t s) {
#if VLA_HAVE_WMMA
    return gemm_packed<uint16_t, VK_PACK_GROUP>(P, (const float *)NULL, X, ldx, Y, ldy, N, K, T,
                                                beta, bias, epi, s);
#else
    (void)P; (void)X; (void)ldx; (void)Y; (void)ldy; (void)N; (void)K; (void)T; (void)beta;
    (void)bias; (void)epi; (void)s;
    return -1;
#endif
}

#if VLA_HAVE_WMMA
template <int RF, int EPI, int G = 1, int RH = 1>
static void launch_mid(const uint16_t *P, const uint16_t *X, int ldx, void *Y, int ldy, int N,
                       int K, int T, float beta, const float *bias, int cfg, int stream,
                       int grp0, hipStream_t s) {
    const int nt = N / 16;
    static int krot = -2;
    if (krot == -2) {
        const char *e = getenv("VLA_HIP_MID_ROT");
        krot = e ? atoi(e) : -1;
    }
    /* column tiles are K * 32 bytes apart: rotate when that is a power of two */
    const int rot = krot >= 0 ? krot : (K & (K - 1)) == 0;
#define MID(NTB, KS, J, PF, NTW) \
    k_gemm_bf16_mid<RF, NTB, KS, J, PF, EPI, G, RH, NTW> \
        <<<(unsigned)(nt / NTB * RH), NTB * KS * 32, 0, s>>>(P, X, ldx, Y, ldy, K, T, beta, \
                                                              bias, rot, grp0)
    if constexpr (RH == 1 && G == VK_PACK_GROUP)
        if (stream) {
            if (cfg == 2)
                MID(4, 2, 2, 4, true);
            else
                MID(4, 2, 1, 4, true);
            return;
        }
    if constexpr (RH == 1) /* gemm_mid gives row-split grids 32-k chunks */
        if (cfg == 2) {
            MID(4, 2, 2, 4, false);
            return;
        }
    MID(4, 2, 1, 4, false);
#undef MID
}

template <int RF, int G = 1, int RH = 1>
static void launch_mid_epi(const uint16_t *P, const uint16_t *X, int ldx, void *Y, int ldy, int N,
                           int K, int T, float beta, const float *bias, int epi, int cfg,
                           int stream, int grp0, hipStream_t s) {
    if (epi == VK_EPI_GELU_BF16)
        launch_mid<RF, PK_GELU, G, RH>(P, X, ldx, Y, ldy, N, K, T, beta, bias, cfg, stream, grp0, s);
    else
        launch_mid<RF, PK_F32, G, RH>(P, X, ldx, Y, ldy, N, K, T, beta, bias, cfg, stream, grp0, s);
}

template <int G>
static int gemm_mid(const uint16_t *P, const uint16_t *X, int ldx, void *Y, int ldy, int N, int K,
                    int T, float beta, const float *bias, int epi, int stream, hipStream_t s) {
    if (T <= 64 || T > 384 || N % 128 || K % 128 || ldx % 8 || ((uintptr_t)X & 15))
        return -1;
    if (epi != VK_EPI_F32 && (beta != 0.0f || epi != VK_EPI_GELU_BF16))
        return -1;
    static int env = -1;
    if (env < 0) {
        const char *e = getenv("VLA_HIP_MID_CFG");
        env = e ? atoi(e) : 0;
    }
    /*
     * 4 column tiles x 2-way K split per block (twice the blocks of 8 x 1:
     * 335 vs 445 us on 148 x 12288 x 2048); 64 k per chunk (half the barriers)
     * for the widest and the longest-K shapes: 312 vs 338 us there, 226 vs
     * 284 us on 148 x 2048 x 8192, 2-6% slower elsewhere. VLA_HIP_MID_CFG 1 / 2
     * forces either.
     */
    const int cfg = env == 1 || env == 2 ? env : N >= 12288 || K >= 8192 ? 2 : 1;
    if (T <= 128)
        launch_mid_epi<8, G>(P, X, ldx, Y, ldy, N, K, T, beta, bias, epi, cfg, stream, 0, s);
    else if (T <= 160)
        launch_mid_epi<10, G>(P, X, ldx, Y, ldy, N, K, T, beta, bias, epi, cfg, stream, 0, s);
    else if (T <= 192)
        launch_mid_epi<12, G>(P, X, ldx, Y, ldy, N, K, T, beta, bias, epi, cfg, stream, 0, s);
    else {
        /*
         * two 128-row blocks per column group in one grid (VLA-JEPA's 226
         * rows: 848 vs 886 us an LM layer for one 256-row block, whose
         * registers leave 3 blocks per WGP), 32-k chunks: 64-k ones took
         * gate|up 415 vs 388 us. Below 192 rows the second block's few rows
         * would stream the weights for little work (GR00T's 148: qkv 153 vs 95).
         * 4096 columns (VLA-JEPA's qkv) go in two calls of 2560 and 1536: 155 us
         * in one grid of 128 blocks, 82 + 56 in two (cold weights, K = 2048)
         */
        /*
         * N = 2048 (o and down at 226 rows) in 96 blocks of five fragments
         * (RF 5, RH 3) instead of 64 of eight. A block's LDS is 12.8 KB, so
         * five fit per WGP; with 20 KB blocks only three did, and the 64 blocks
         * of eight ran 60 at once, then four more. o 79 -> 69 us, down 218 ->
         * 192 (medians of three alternating runs, cold weights). gate|up and
         * qkv keep 8 x 2 (within 1%). Three 80-row blocks cover 240 rows.
         */
        /*
         * 257-384 rows: two blocks of ceil(T / 32) fragments (144-192 rows) per
         * column group in one grid, so the weights are read once. Callers used
         * to split these rows in two calls (257 = 144 + 113), each streaming
         * every weight from DRAM: Xiaomi-Robotics-1's 257-token prompt took
         * 96.6 ms of prefix against 70.5 at 256 rows; 73.4 here. Three 128-row
         * blocks (RH 3) gave 81.7: the third block streams the weights for few
         * rows.
         */
        if (T > 256) {
            const int rf = (T + 31) / 32;
            if (rf <= 9)
                launch_mid_epi<9, G, 2>(P, X, ldx, Y, ldy, N, K, T, beta, bias, epi, 1, 0, 0, s);
            else if (rf == 10)
                launch_mid_epi<10, G, 2>(P, X, ldx, Y, ldy, N, K, T, beta, bias, epi, 1, 0, 0, s);
            else if (rf == 11)
                launch_mid_epi<11, G, 2>(P, X, ldx, Y, ldy, N, K, T, beta, bias, epi, 1, 0, 0, s);
            else
                launch_mid_epi<12, G, 2>(P, X, ldx, Y, ldy, N, K, T, beta, bias, epi, 1, 0, 0, s);
            return hipGetLastError() == hipSuccess ? 0 : -1;
        }
        if (N == 2048 && T <= 240) {
            launch_mid_epi<5, G, 3>(P, X, ldx, Y, ldy, N, K, T, beta, bias, epi, 1, 0, 0, s);
            return hipGetLastError() == hipSuccess ? 0 : -1;
        }
        const int n1 = N == 4096 ? 2560 : N;
        launch_mid_epi<8, G, 2>(P, X, ldx, Y, ldy, n1, K, T, beta, bias, epi, 1, 0, 0, s);
        if (n1 < N)
            launch_mid_epi<8, G, 2>(P + (size_t)n1 / 16 * (K / 16) * 256, X, ldx,
                                    static_cast<char *>(Y) + (size_t)n1 * (epi == VK_EPI_F32 ? 4 : 2),
                                    ldy, N - n1, K, T, beta, bias ? bias + n1 : NULL, epi, 1, 0,
                                    n1 / 64, s);
    }
    return hipGetLastError() == hipSuccess ? 0 : -1;
}
#endif

extern "C" int vk_gemm_packed_mid(const uint16_t *P, const uint16_t *X, int ldx, void *Y, int ldy,
                                  int N, int K, int T, float beta, const float *bias, int epi,
                                  hipStream_t s) {
#if VLA_HAVE_WMMA
    return gemm_mid<1>(P, X, ldx, Y, ldy, N, K, T, beta, bias, epi, 0, s);
#else
    (void)P; (void)X; (void)ldx; (void)Y; (void)ldy; (void)N; (void)K; (void)T; (void)beta;
    (void)bias; (void)epi; (void)s;
    return -1;
#endif
}

extern "C" int vk_gemm_packed_mid_grp(const uint16_t *P, const uint16_t *X, int ldx, void *Y,
                                      int ldy, int N, int K, int T, float beta, const float *bias,
                                      int epi, int stream, hipStream_t s) {
#if VLA_HAVE_WMMA
    return gemm_mid<VK_PACK_GROUP>(P, X, ldx, Y, ldy, N, K, T, beta, bias, epi, stream, s);
#else
    (void)P; (void)X; (void)ldx; (void)Y; (void)ldy; (void)N; (void)K; (void)T; (void)beta;
    (void)bias; (void)epi; (void)stream; (void)s;
    return -1;
#endif
}

#if VLA_HAVE_WMMA
template <int RF, int NTB, int PF>
static void launch_packed_mid(const uint16_t *P, const uint16_t *X, int ldx, float *Y, int ldy,
                              int N, int K, int T, float beta, hipStream_t s) {
    k_gemm_bf16_mid<RF, NTB, 4, 1, PF, PK_F32><<<(unsigned)(N / 16 / NTB), NTB * 4 * 32, 0, s>>>(
        P, X, ldx, Y, ldy, K, T, beta, NULL, 0, 0);
}

template <int RF>
static void launch_packed_mid_ntb(const uint16_t *P, const uint16_t *X, int ldx, float *Y,
                                  int ldy, int N, int K, int T, float beta, int ntb, int pf,
                                  hipStream_t s) {
#define PMID(NTB, PF) launch_packed_mid<RF, NTB, PF>(P, X, ldx, Y, ldy, N, K, T, beta, s)
    if (ntb == 4)
        pf == 5 ? PMID(4, 5) : PMID(4, 4);
    else if (ntb == 2)
        pf == 5 ? PMID(2, 5) : PMID(2, 4);
    else
        pf == 5 ? PMID(1, 5) : PMID(1, 4);
#undef PMID
}
#endif

extern "C" int vk_gemm_bf16_packed_mid(const uint16_t *P, const uint16_t *X, int ldx, float *Y,
                                       int ldy, int N, int K, int T, float beta, hipStream_t s) {
#if VLA_HAVE_WMMA
    const int nt = N / 16, nch = K / 64;
    if (T <= 64 || T > 192 || N % 16 || K % 64 || ldx % 8 || ((uintptr_t)X & 15))
        return -1;
    /* one unrolled step of the main loop takes PF chunks (J = 1): PF must divide their count */
    const int pf = nch % 5 == 0 ? 5 : nch % 4 == 0 ? 4 : 0;
    if (!pf)
        return -1;
    static int env = -1;
    if (env < 0) {
        const char *e = getenv("VLA_HIP_PMID_NTB");
        env = e ? atoi(e) : 0;
    }
    /* fewer, wider blocks only pay off on wide outputs (SmolVLA gate|up, 320 tiles) */
    int ntb = env == 1 || env == 2 || env == 4 ? env : nt >= 256 ? 4 : 2;
    while (nt % ntb)
        ntb /= 2;
    if (T <= 128)
        launch_packed_mid_ntb<8>(P, X, ldx, Y, ldy, N, K, T, beta, ntb, pf, s);
    else
        launch_packed_mid_ntb<12>(P, X, ldx, Y, ldy, N, K, T, beta, ntb, pf, s);
    return hipGetLastError() == hipSuccess ? 0 : -1;
#else
    (void)P; (void)X; (void)ldx; (void)Y; (void)ldy; (void)N; (void)K; (void)T; (void)beta;
    (void)s;
    return -1;
#endif
}

#if VLA_HAVE_WMMA
template <int FM, int FN, int EPI, int XO, typename WT = uint16_t>
static void launch_wide(const WT *P, const uint16_t *X, int ldx, void *Y, int ldy, int N,
                        int K, int T, float beta, const float *bias, hipStream_t s,
                        const float *cs = nullptr, const float *sn = nullptr, int rope_cols = 0,
                        const float *wscale = nullptr) {
    constexpr int NW = 4;
    const dim3 grid((unsigned)((T + FM * 16 - 1) / (FM * 16)), (unsigned)(N / (NW * FN * 16)));
    k_gemm_bf16_wide<FM, FN, NW, EPI, XO, WT><<<grid, NW * 32, 0, s>>>(
        P, X, ldx, Y, ldy, K, T, beta, bias, cs, sn, rope_cols, wscale);
}

/* launch_wide_cfg on vk_quant_pack_i8 weights (k-order lanes only) */
template <int EPI>
static void launch_wide_i8(const uint8_t *P, const float *scale, const uint16_t *X, int ldx,
                           void *Y, int ldy, int N, int K, int T, float beta, const float *bias,
                           int cfg, hipStream_t s) {
    if (cfg == 0)
        launch_wide<4, 4, EPI, 0>(P, X, ldx, Y, ldy, N, K, T, beta, bias, s, nullptr, nullptr, 0, scale);
    else if (cfg == 1)
        launch_wide<4, 2, EPI, 0>(P, X, ldx, Y, ldy, N, K, T, beta, bias, s, nullptr, nullptr, 0, scale);
    else if (cfg == 3)
        launch_wide<4, 1, EPI, 0>(P, X, ldx, Y, ldy, N, K, T, beta, bias, s, nullptr, nullptr, 0, scale);
    else
        launch_wide<2, 2, EPI, 0>(P, X, ldx, Y, ldy, N, K, T, beta, bias, s, nullptr, nullptr, 0, scale);
}

template <int EPI, int XO>
static void launch_wide_cfg(const uint16_t *P, const uint16_t *X, int ldx, void *Y, int ldy,
                            int N, int K, int T, float beta, const float *bias, int cfg,
                            hipStream_t s) {
    if (cfg == 0)
        launch_wide<4, 4, EPI, XO>(P, X, ldx, Y, ldy, N, K, T, beta, bias, s);
    else if (cfg == 1)
        launch_wide<4, 2, EPI, XO>(P, X, ldx, Y, ldy, N, K, T, beta, bias, s);
    else if (cfg == 3)
        launch_wide<4, 1, EPI, XO>(P, X, ldx, Y, ldy, N, K, T, beta, bias, s);
    else
        launch_wide<2, 2, EPI, XO>(P, X, ldx, Y, ldy, N, K, T, beta, bias, s);
}

template <int XO>
static void launch_wide_epi(const uint16_t *P, const uint16_t *X, int ldx, void *Y, int ldy,
                            int N, int K, int T, float beta, const float *bias, int epi, int cfg,
                            hipStream_t s) {
    if (epi == VK_EPI_GELU_BF16)
        launch_wide_cfg<PK_GELU, XO>(P, X, ldx, Y, ldy, N, K, T, beta, bias, cfg, s);
    else if (epi == VK_EPI_GELU_BF16_LUT)
        launch_wide_cfg<PK_GELU_LUT, XO>(P, X, ldx, Y, ldy, N, K, T, beta, bias, cfg, s);
    else if (epi == VK_EPI_F16)
        launch_wide_cfg<PK_F16, XO>(P, X, ldx, Y, ldy, N, K, T, beta, bias, cfg, s);
    else
        launch_wide_cfg<PK_F32, XO>(P, X, ldx, Y, ldy, N, K, T, beta, bias, cfg, s);
}
#endif

extern "C" int vk_gemm_packed_wide(const uint16_t *P, const uint16_t *X, int ldx, void *Y,
                                   int ldy, int N, int K, int T, float beta, const float *bias,
                                   int epi, int xo, hipStream_t s) {
#if VLA_HAVE_WMMA
    if (T < 1 || N < 128 || N % 128 || K < 64 || K % 64 || ldx % 8 || ((uintptr_t)X & 15))
        return -1;
    const int other = epi == VK_EPI_GELU_BF16 || epi == VK_EPI_GELU_BF16_LUT || epi == VK_EPI_F16;
    if (epi != VK_EPI_F32 && (!other || beta != 0.0f))
        return -1;
    static int env = -1;
    if (env < 0) {
        const char *e = getenv("VLA_HIP_WIDE_CFG");
        env = e ? atoi(e) : 0;
    }
    /*
     * Waves of 64 x 64 (cfg 0), 64 x 32 (1) or 32 x 32 (2) outputs, 4 per
     * block. Sustained on GR00T's ViT shapes at 512 rows: 3072 x 1024 93 / 105
     * / 104 us, 4096 x 1024 122 / 131 us for 1 / 0, 1024 x 4096 129 us for 2
     * vs 134-146; at 256 rows 1 or 2 wins every shape. With xo (4
     * v_permlanex16 per X fragment) 2 was fastest over a SmolVLA ViT layer in
     * the engine at 1024, 2048 and 3072 rows (408 vs 446-554 us, 899 vs
     * 944-952, 1362 vs 1467-1648), and on pi0.5's fc1 (4352 x 1152) at 512
     * and 768 rows (159 vs 202 / 241 us, 236 vs 270 / 352); pi0.5's
     * 1152-wide o / fc2 there take 1 (fc2 141-144 vs 147 us, 201-209 vs 228).
     * Up to 256 rows (one view of GR00T's and VLA-JEPA's ViT), the 1024-wide
     * outputs (patch embedding, o, fc2) in waves of 64 x 16 (cfg 3): medians
     * over the ViT's 24 layers in the engine 27.3 -> 23.2 us (o) and 85.7 ->
     * 74.4 (fc2). Measured there, fc1 (GELU, bf16 out) stays fastest in waves
     * of 64 x 32 (69.0 us; 32 x 64 79.1, though 14% faster than it with f32
     * output on cold weights in test_kernels). At 512 and 768 rows the picks
     * above stay fastest. VLA_HIP_WIDE_CFG 1-4 forces cfg 0-3.
     */
    int cfg = env >= 1 && env <= 4    ? env - 1
              : xo                    ? (N <= 1152 && T < 1024 ? 1 : 2)
              : T <= 256 && N <= 1024 ? 3
              : N <= 1024             ? 2
              : N < 4096 && T >= 512  ? 0
                                      : 1;
    if (cfg == 0 && N % 256)
        cfg = 1;
    if (xo)
        launch_wide_epi<1>(P, X, ldx, Y, ldy, N, K, T, beta, bias, epi, cfg, s);
    else
        launch_wide_epi<0>(P, X, ldx, Y, ldy, N, K, T, beta, bias, epi, cfg, s);
    return hipGetLastError() == hipSuccess ? 0 : -1;
#else
    (void)P; (void)X; (void)ldx; (void)Y; (void)ldy; (void)N; (void)K; (void)T; (void)beta;
    (void)bias; (void)epi; (void)xo; (void)s;
    return -1;
#endif
}

extern "C" int vk_gemm_i8_wide(const uint8_t *P, const float *scale, const uint16_t *X, int ldx,
                               void *Y, int ldy, int N, int K, int T, float beta,
                               const float *bias, int epi, hipStream_t s) {
#if VLA_HAVE_WMMA
    if (T < 1 || N < 128 || N % 128 || K < 64 || K % 64 || ldx % 8 || ((uintptr_t)X & 15) ||
        !scale)
        return -1;
    const int other = epi == VK_EPI_GELU_BF16 || epi == VK_EPI_GELU_BF16_LUT || epi == VK_EPI_F16;
    if (epi != VK_EPI_F32 && (!other || beta != 0.0f))
        return -1;
    /* vk_gemm_packed_wide's picks without xo */
    int cfg = T <= 256 && N <= 1024 ? 3 : N <= 1024 ? 2 : N < 4096 && T >= 512 ? 0 : 1;
    if (cfg == 0 && N % 256)
        cfg = 1;
    if (epi == VK_EPI_GELU_BF16)
        launch_wide_i8<PK_GELU>(P, scale, X, ldx, Y, ldy, N, K, T, beta, bias, cfg, s);
    else if (epi == VK_EPI_GELU_BF16_LUT)
        launch_wide_i8<PK_GELU_LUT>(P, scale, X, ldx, Y, ldy, N, K, T, beta, bias, cfg, s);
    else if (epi == VK_EPI_F16)
        launch_wide_i8<PK_F16>(P, scale, X, ldx, Y, ldy, N, K, T, beta, bias, cfg, s);
    else
        launch_wide_i8<PK_F32>(P, scale, X, ldx, Y, ldy, N, K, T, beta, bias, cfg, s);
    return hipGetLastError() == hipSuccess ? 0 : -1;
#else
    (void)P; (void)scale; (void)X; (void)ldx; (void)Y; (void)ldy; (void)N; (void)K; (void)T;
    (void)beta; (void)bias; (void)epi; (void)s;
    return -1;
#endif
}

extern "C" int vk_gemm_packed_wide_rope2d(const uint16_t *P, const uint16_t *X, int ldx, float *Y,
                                          int ldy, int N, int K, int T, const float *bias,
                                          const float *cs, const float *sn, int rope_cols,
                                          hipStream_t s) {
#if VLA_HAVE_WMMA
    /* only where vk_gemm_packed_wide picks 64 x 64 waves (cfg 0), so the sums are its own */
    static int env = -1;
    if (env < 0) {
        const char *e = getenv("VLA_HIP_WIDE_CFG");
        env = e ? atoi(e) : 0;
    }
    if (env || T < 512 || N >= 4096 || N % 256 || K < 64 || K % 64 || ldx % 8 ||
        ((uintptr_t)X & 15) || rope_cols % 64)
        return -1;
    launch_wide<4, 4, PK_ROPE2D, 0>(P, X, ldx, Y, ldy, N, K, T, 0.0f, bias, s, cs, sn, rope_cols);
    return hipGetLastError() == hipSuccess ? 0 : -1;
#else
    (void)P; (void)X; (void)ldx; (void)Y; (void)ldy; (void)N; (void)K; (void)T; (void)bias;
    (void)cs; (void)sn; (void)rope_cols; (void)s;
    return -1;
#endif
}

extern "C" int vk_gemm_bf16_packed(const uint16_t *P, const uint16_t *X, int ldx, float *Y,
                                   int ldy, int N, int K, int T, float beta, hipStream_t s) {
#if VLA_HAVE_WMMA
    return gemm_packed(P, (const float *)NULL, X, ldx, Y, ldy, N, K, T, beta, NULL, VK_EPI_F32, s);
#else
    (void)P; (void)X; (void)ldx; (void)Y; (void)ldy; (void)N; (void)K; (void)T; (void)beta;
    (void)s;
    return -1;
#endif
}

extern "C" int vk_gemm_i8_packed(const uint8_t *P, const float *scale, const uint16_t *X, int ldx,
                                 float *Y, int ldy, int N, int K, int T, float beta,
                                 hipStream_t s) {
#if VLA_HAVE_WMMA
    return gemm_packed(P, scale, X, ldx, Y, ldy, N, K, T, beta, NULL, VK_EPI_F32, s);
#else
    (void)P; (void)scale; (void)X; (void)ldx; (void)Y; (void)ldy; (void)N; (void)K; (void)T;
    (void)beta; (void)s;
    return -1;
#endif
}

#if VLA_HAVE_WMMA
template <int EPI>
static int gemm_packed_glu(const void *P, const float *scale, const uint16_t *X, int ldx,
                           uint16_t *Y, int ldy, int N, int K, int T, hipStream_t s) {
    if (N % 16 || K % (scale ? 32 : 16) || T <= 0 || T > 64 || ldx % 8 || ((uintptr_t)X & 15))
        return -1;
    const unsigned blocks = (unsigned)(N / 16);
    if (scale)
        k_gemm_bf16_packed<8, 4, 1, uint8_t, EPI><<<blocks, 256, 0, s>>>(
            static_cast<const uint8_t *>(P), scale, X, ldx, Y, ldy, N, K, T, 0.0f, NULL,
            vk_rope_out{});
    else
        k_gemm_bf16_packed<8, 4, 1, uint16_t, EPI><<<blocks, 256, 0, s>>>(
            static_cast<const uint16_t *>(P), (const float *)NULL, X, ldx, Y, ldy, N, K, T, 0.0f,
            NULL, vk_rope_out{});
    return hipGetLastError() == hipSuccess ? 0 : -1;
}
#endif

extern "C" int vk_gemm_packed_swiglu(const void *P, const float *scale, const uint16_t *X, int ldx,
                                     uint16_t *Y, int ldy, int N, int K, int T, hipStream_t s) {
#if VLA_HAVE_WMMA
    return gemm_packed_glu<PK_SWIGLU>(P, scale, X, ldx, Y, ldy, N, K, T, s);
#else
    (void)P; (void)scale; (void)X; (void)ldx; (void)Y; (void)ldy; (void)N; (void)K; (void)T;
    (void)s;
    return -1;
#endif
}

extern "C" int vk_gemm_packed_geglu(const void *P, const float *scale, const uint16_t *X, int ldx,
                                    uint16_t *Y, int ldy, int N, int K, int T, hipStream_t s) {
#if VLA_HAVE_WMMA
    return gemm_packed_glu<PK_GEGLU>(P, scale, X, ldx, Y, ldy, N, K, T, s);
#else
    (void)P; (void)scale; (void)X; (void)ldx; (void)Y; (void)ldy; (void)N; (void)K; (void)T;
    (void)s;
    return -1;
#endif
}

extern "C" int vk_gemm_packed_rope_tab(const void *P, const float *scale, const uint16_t *X,
                                       int ldx, int K, int T, const vk_rope_out *o, hipStream_t s) {
#if VLA_HAVE_WMMA
    const int N = (o->nq + 2 * o->nkv) * o->hd;
    if (o->hd % 16 || !o->cs || K % (scale ? 32 : 16) || T <= 0 || T > 64 || ldx % 8 ||
        ((uintptr_t)X & 15))
        return -1;
    const unsigned blocks = (unsigned)(N / 16);
    if (scale)
        k_gemm_bf16_packed<8, 4, 1, uint8_t, PK_ROPE_TAB><<<blocks, 256, 0, s>>>(
            static_cast<const uint8_t *>(P), scale, X, ldx, NULL, 0, N, K, T, 0.0f, NULL, *o);
    else
        k_gemm_bf16_packed<8, 4, 1, uint16_t, PK_ROPE_TAB><<<blocks, 256, 0, s>>>(
            static_cast<const uint16_t *>(P), (const float *)NULL, X, ldx, NULL, 0, N, K, T, 0.0f,
            NULL, *o);
    return hipGetLastError() == hipSuccess ? 0 : -1;
#else
    (void)P; (void)scale; (void)X; (void)ldx; (void)K; (void)T; (void)o; (void)s;
    return -1;
#endif
}

extern "C" int vk_gemm_packed_rope(const void *P, const float *scale, const uint16_t *X, int ldx,
                                   int K, int T, const vk_rope_out *o, hipStream_t s) {
#if VLA_HAVE_WMMA
    const int N = (o->nq + 2 * o->nkv) * 64;
    if (K % (scale ? 32 : 16) || T <= 0 || T > 64 || ldx % 8 || ((uintptr_t)X & 15))
        return -1;
    const unsigned blocks = (unsigned)(N / 16);
    vk_rope_out rp = *o;
    rp.base = powf(o->base, -2.0f / (float)64); /* the kernel gets theta_scale here */
    if (scale)
        k_gemm_bf16_packed<8, 4, 1, uint8_t, PK_ROPE><<<blocks, 256, 0, s>>>(
            static_cast<const uint8_t *>(P), scale, X, ldx, NULL, 0, N, K, T, 0.0f, NULL, rp);
    else
        k_gemm_bf16_packed<8, 4, 1, uint16_t, PK_ROPE><<<blocks, 256, 0, s>>>(
            static_cast<const uint16_t *>(P), (const float *)NULL, X, ldx, NULL, 0, N, K, T, 0.0f,
            NULL, rp);
    return hipGetLastError() == hipSuccess ? 0 : -1;
#else
    (void)P; (void)scale; (void)X; (void)ldx; (void)K; (void)T; (void)o; (void)s;
    return -1;
#endif
}

extern "C" int vk_flash_attn(const float *q, int q_ld, const float *k, int k_ld, const float *v,
                             int v_ld, const float *mask, uint16_t *out, int out_ld, int T,
                             int S, int Hq, int Hkv, float scale, int batch, int64_t zq,
                             int64_t zk, int64_t zo, hipStream_t s) {
#if VLA_HAVE_WMMA
    if (T >= 256) {
        dim3 grid((T + 63) / 64, Hq, batch);
        k_flash_attn<4><<<grid, 128, 0, s>>>(q, q_ld, k, k_ld, v, v_ld, mask, out, out_ld, T, S,
                                             Hq, Hkv, scale, zq, zk, zo);
    } else {
        dim3 grid((T + 15) / 16, Hq, batch);
        k_flash_attn<1><<<grid, 32, 0, s>>>(q, q_ld, k, k_ld, v, v_ld, mask, out, out_ld, T, S,
                                            Hq, Hkv, scale, zq, zk, zo);
    }
    return hipGetLastError() == hipSuccess ? 0 : -1;
#else
    (void)q; (void)q_ld; (void)k; (void)k_ld; (void)v; (void)v_ld; (void)mask; (void)out;
    (void)out_ld; (void)T; (void)S; (void)Hq; (void)Hkv; (void)scale; (void)batch; (void)zq;
    (void)zk; (void)zo; (void)s;
    return -1;
#endif
}

extern "C" int vk_flash_attn_wide(const float *q, int q_ld, const float *k, int k_ld,
                                  const float *v, int v_ld, uint16_t *out, int out_ld, int T,
                                  int S, int Hq, int Hkv, int head_dim, float scale, int batch,
                                  int64_t zq, int64_t zk, int64_t zo, int og, float *ws,
                                  size_t ws_floats, hipStream_t s) {
#if VLA_HAVE_WMMA
    if (og < 1 || (og > 1 && Hq != 1))
        return -1;
    if (Hkv < 1 || Hq % Hkv || q_ld % 4 || k_ld % 4 || v_ld % 4 || ((uintptr_t)q & 15) ||
        ((uintptr_t)k & 15) || ((uintptr_t)v & 15))
        return -1;
    const int hdiv = Hq / Hkv;
    static int split_env = -1;
    if (split_env < 0) {
        const char *e = getenv("VLA_HIP_ATTN_SPLIT");
        split_env = e ? atoi(e) : 0;
    }
    /* split S until the grid has ~2 blocks per CU; only for a single head and batch */
    auto pick_split = [&](int blocks, int bk) {
        int ns = split_env > 0 ? split_env : 1;
        if (split_env <= 0 && Hq == 1 && batch == 1 && blocks < 80)
            ns = (80 + blocks - 1) / blocks;
        ns = min(min(ns, 64), max(1, S / (2 * bk))); /* 64: k_flash_combine weights */
        if (Hq != 1 || batch != 1 || !ws || (size_t)ns * T * (head_dim + 2) > ws_floats)
            ns = 1;
        return ns;
    };
    int ns = 1;
    if (head_dim == 256) {
        const int blocks = (T + 63) / 64;
        ns = pick_split(blocks, 16);
        dim3 grid(blocks * ns, Hq, batch);
        k_flash_attn_d<256, 256, 16, 4><<<grid, 128, 0, s>>>(q, q_ld, k, k_ld, v, v_ld, out,
                                                            out_ld, T, S, hdiv, scale, zq, zk, zo,
                                                            ns, ws, og);
    } else if (head_dim == 64) {
        const int blocks = (T + 63) / 64;
        ns = pick_split(blocks, 32);
        dim3 grid(blocks * ns, Hq, batch);
        k_flash_attn_d<64, 64, 32, 4><<<grid, 128, 0, s>>>(q, q_ld, k, k_ld, v, v_ld, out, out_ld,
                                                           T, S, hdiv, scale, zq, zk, zo, ns, ws,
                                                           og);
    } else if (head_dim == 72) {
        const int blocks = (T + 63) / 64;
        ns = pick_split(blocks, 32);
        dim3 grid(blocks * ns, Hq, batch);
        k_flash_attn_d<80, 72, 32, 4><<<grid, 128, 0, s>>>(q, q_ld, k, k_ld, v, v_ld, out, out_ld,
                                                           T, S, hdiv, scale, zq, zk, zo, ns, ws,
                                                           og);
    } else {
        return -1;
    }
    if (ns > 1)
        k_flash_combine<<<T, 64, 0, s>>>(ws, out, out_ld, og, T, head_dim, ns);
    return hipGetLastError() == hipSuccess ? 0 : -1;
#else
    (void)q; (void)q_ld; (void)k; (void)k_ld; (void)v; (void)v_ld; (void)out; (void)out_ld;
    (void)T; (void)S; (void)Hq; (void)Hkv; (void)head_dim; (void)scale; (void)batch; (void)zq;
    (void)zk; (void)zo; (void)og; (void)ws; (void)ws_floats; (void)s;
    return -1;
#endif
}

extern "C" int vk_flash_attn_causal(const float *q, int q_ld, const float *k, int k_ld,
                                    const float *v, int v_ld, uint16_t *out, int out_ld, int T,
                                    int Hq, int Hkv, int head_dim, float scale, hipStream_t s) {
#if VLA_HAVE_WMMA
    if (head_dim != 128 || Hkv < 1 || Hq % Hkv || q_ld % 4 || k_ld % 4 || v_ld % 4 ||
        ((uintptr_t)q & 15) || ((uintptr_t)k & 15) || ((uintptr_t)v & 15))
        return -1;
    dim3 grid((T + 63) / 64, Hq, 1);
    k_flash_attn_d<128, 128, 32, 4, true><<<grid, 128, 0, s>>>(q, q_ld, k, k_ld, v, v_ld, out,
                                                               out_ld, T, T, Hq / Hkv, scale, 0,
                                                               0, 0, 1, NULL, 1);
    return hipGetLastError() == hipSuccess ? 0 : -1;
#else
    (void)q; (void)q_ld; (void)k; (void)k_ld; (void)v; (void)v_ld; (void)out; (void)out_ld;
    (void)T; (void)Hq; (void)Hkv; (void)head_dim; (void)scale; (void)s;
    return -1;
#endif
}

extern "C" int vk_flash_attn_kvt(const uint16_t *q, int q_ld, const uint16_t *k16, int k_ld,
                                 const uint16_t *vt16, int vt_ld, uint16_t *out, int out_ld,
                                 int T, int S, float scale, int og, float *ws, size_t ws_floats,
                                 hipStream_t s) {
#if VLA_HAVE_WMMA
    if (T <= 0 || S <= 0 || og < 1 || q_ld % 8 || k_ld % 8 || vt_ld % 8 ||
        (((uintptr_t)q | (uintptr_t)k16 | (uintptr_t)vt16) & 15))
        return -1;
    static int bk = -1, split_env, waves, pair_env;
    if (bk < 0) {
        const char *e = getenv("VLA_HIP_KVT_BK");
        bk = e ? atoi(e) : 16;
        e = getenv("VLA_HIP_KVT_PAIR");
        pair_env = e ? atoi(e) : 0;
        e = getenv("VLA_HIP_KVT_SPLIT");
        split_env = e ? atoi(e) : 0;
        e = getenv("VLA_HIP_KVT_WAVES");
        waves = e ? atoi(e) : 4;
    }
    if (vt_ld < (S + bk - 1) / bk * bk)
        return -1;
    const int rt = (T + 15) / 16;
    /* split S up to ~36 blocks (measured best for the 400 x 612 denoise shape) */
    const int nb = (rt + waves / 2 - 1) / (waves / 2);
    int ns = split_env > 0 ? split_env : (36 + nb - 1) / nb;
    ns = min(min(ns, 64), max(1, S / (2 * bk)));
    if (!ws || (size_t)ns * T * 258 > ws_floats)
        ns = 1;
#define KVT(BK, W, RG)                                                                      \
    k_flash_attn_kvt<BK, W, RG><<<dim3((rt + W / RG - 1) / (W / RG) * ns), W * 32, 0, s>>>( \
        q, q_ld, k16, k_ld, vt16, vt_ld, out, out_ld, T, S, scale, ns, ws, og)
    /*
     * Unsplit (prefix): RG = 1 does a third less WMMA work, but its block takes
     * 57.6 KB of LDS, so a WGP holds two (three for RG = 2). Take it when it
     * needs fewer rounds of blocks: prefix 190 vs 207 us at 13 prompt tokens,
     * 205 vs 265 at 50, 648 vs 672 with 3 views at 200; RG = 2 at 144 and 200
     * tokens (320 / 350 vs 331 / 373 us).
     */
    int rg = 2;
    if (ns == 1 && bk == 16 && waves == 4 && !pair_env) {
        static int s1 = 0, s2 = 0;
        if (!s1) {
            int dev = 0, mp = 0, lds = 0;
            hipFuncAttributes a1, a2;
            s1 = -1; /* RG = 2 unless the device query works */
            if (hipGetDevice(&dev) == hipSuccess &&
                hipDeviceGetAttribute(&mp, hipDeviceAttributeMultiprocessorCount, dev) ==
                    hipSuccess &&
                hipDeviceGetAttribute(&lds, hipDeviceAttributeMaxSharedMemoryPerMultiprocessor,
                                      dev) == hipSuccess &&
                hipFuncGetAttributes(&a1, reinterpret_cast<const void *>(
                                              k_flash_attn_kvt<16, 4, 1>)) == hipSuccess &&
                hipFuncGetAttributes(&a2, reinterpret_cast<const void *>(
                                              k_flash_attn_kvt<16, 4, 2>)) == hipSuccess &&
                mp > 0 && a1.sharedSizeBytes && a2.sharedSizeBytes) {
                /* RDNA WGP mode: one HIP multiprocessor is a WGP with two CUs' LDS */
                s1 = mp * max(1, (int)(2 * (size_t)lds / a1.sharedSizeBytes));
                s2 = mp * max(1, (int)(2 * (size_t)lds / a2.sharedSizeBytes));
            }
        }
        const int b1 = (rt + 3) / 4, b2 = (rt + 1) / 2;
        if (s1 > 0 && (b1 + s1 - 1) / s1 < (b2 + s2 - 1) / s2)
            rg = 1;
    }
    if (rg == 1) KVT(16, 4, 1);
    else if (bk == 16 && waves == 8) KVT(16, 8, 2);
    else if (bk == 16) KVT(16, 4, 2);
    else if (bk == 32 && waves == 2) KVT(32, 2, 2);
    else KVT(32, 4, 2);
#undef KVT
    if (ns > 1)
        k_flash_combine<<<T, 64, 0, s>>>(ws, out, out_ld, og, T, 256, ns);
    return hipGetLastError() == hipSuccess ? 0 : -1;
#else
    (void)q; (void)q_ld; (void)k16; (void)k_ld; (void)vt16; (void)vt_ld; (void)out; (void)out_ld;
    (void)T; (void)S; (void)scale; (void)og; (void)ws; (void)ws_floats; (void)s;
    return -1;
#endif
}

extern "C" int vk_flash_attn16(const uint16_t *q, int q_ld, const uint16_t *k, int k_ld,
                               const uint16_t *v, int v_ld, uint16_t *out, int out_ld, int T,
                               int S, int heads, float scale, int batch, int64_t zq, int64_t zk,
                               int64_t zo, hipStream_t s) {
#if VLA_HAVE_WMMA
    if (T % 16 || T <= 0 || S <= 0 || q_ld % 8 || k_ld % 8 || v_ld % 8 || zq % 8 || zk % 8 ||
        (((uintptr_t)q | (uintptr_t)k | (uintptr_t)v) & 15))
        return -1;
    static int nw_env = -1;
    if (nw_env < 0) {
        const char *e = getenv("VLA_HIP_FA_WAVES");
        nw_env = e ? atoi(e) : 0;
    }
    if (nw_env == 4) {
        dim3 grid((T + 63) / 64, heads, batch);
        k_flash_attn16<4><<<grid, 128, 0, s>>>(q, q_ld, k, k_ld, v, v_ld, out, out_ld, T, S,
                                               scale, zq, zk, zo);
    } else {
        dim3 grid((T + 127) / 128, heads, batch);
        k_flash_attn16<8><<<grid, 256, 0, s>>>(q, q_ld, k, k_ld, v, v_ld, out, out_ld, T, S,
                                               scale, zq, zk, zo);
    }
    return hipGetLastError() == hipSuccess ? 0 : -1;
#else
    (void)q; (void)q_ld; (void)k; (void)k_ld; (void)v; (void)v_ld; (void)out; (void)out_ld;
    (void)T; (void)S; (void)heads; (void)scale; (void)batch; (void)zq; (void)zk; (void)zo;
    (void)s;
    return -1;
#endif
}

/* ------------------------------------------------------------------------ */

/*
 * Y[T][N] (+)= X[T][K] . W[N][K]^T in f32; (16 TM) x (16 TN) tile, TM x TN per
 * thread (rows ty + 16 i: a thread's rows contiguous instead was 1.4x slower).
 * Every output is one fmaf chain over k = 0..K-1, whatever the tile.
 */
template <int TM, int TN>
__global__ void __launch_bounds__(256)
k_gemm_f32(const float *__restrict__ W, const float *__restrict__ X, int ldx,
           float *__restrict__ Y, int ldy, int N, int K, int T, float beta) {
    constexpr int BM = 16 * TM, BN = 16 * TN, BK = 16;
    __shared__ float xs[BK][BM + 4];
    __shared__ float ws[BK][BN + 4];
    const int tx = threadIdx.x % 16, ty = threadIdx.x / 16;
    const int r0 = blockIdx.y * BM, n0 = blockIdx.x * BN;
    float acc[TM][TN] = {};
    for (int k0 = 0; k0 < K; k0 += BK) {
        for (int idx = threadIdx.x; idx < BM * BK; idx += 256) {
            const int r = idx / BK, kk = idx % BK;
            const int gr = r0 + r, gk = k0 + kk;
            xs[kk][r] = gr < T && gk < K ? X[(size_t)gr * ldx + gk] : 0.0f;
        }
        for (int idx = threadIdx.x; idx < BN * BK; idx += 256) {
            const int r = idx / BK, kk = idx % BK;
            const int gn = n0 + r, gk = k0 + kk;
            ws[kk][r] = gn < N && gk < K ? W[(size_t)gn * K + gk] : 0.0f;
        }
        __syncthreads();
#pragma unroll
        for (int kk = 0; kk < BK; ++kk) {
            float a[TM], b[TN];
#pragma unroll
            for (int i = 0; i < TM; ++i)
                a[i] = xs[kk][ty + 16 * i];
#pragma unroll
            for (int j = 0; j < TN; ++j)
                b[j] = ws[kk][tx + 16 * j];
#pragma unroll
            for (int i = 0; i < TM; ++i)
#pragma unroll
                for (int j = 0; j < TN; ++j)
                    acc[i][j] = fmaf(a[i], b[j], acc[i][j]);
        }
        __syncthreads();
    }
#pragma unroll
    for (int i = 0; i < TM; ++i) {
        const int row = r0 + ty + 16 * i;
        if (row >= T)
            continue;
#pragma unroll
        for (int j = 0; j < TN; ++j) {
            const int n = n0 + tx + 16 * j;
            if (n >= N)
                continue;
            float *y = Y + (size_t)row * ldy + n;
            *y = beta != 0.0f ? *y + acc[i][j] : acc[i][j];
        }
    }
}

/*
 * Short-T f32 GEMM. A block stages RB rows of X in LDS (F32_KC columns at a
 * time); each of its 8 waves owns CPW output columns, lanes stride K so W
 * reads coalesce, and a fixed shuffle tree reduces. blockIdx.y splits the
 * columns so there are enough blocks; K-looping tiled kernels are
 * latency-bound at T ~ 50-180. F32_KC is a multiple of the wave, so each
 * lane's k sequence (and FMA order) does not depend on the chunking.
 */
#define F32_KC 1024
template <int RB, int CPW>
__global__ void __launch_bounds__(256)
k_gemm_f32_rows(const float *__restrict__ W, const float *__restrict__ X, int ldx,
                float *__restrict__ Y, int ldy, int N, int K, int T, float beta,
                const float *__restrict__ bias, int epi, float dt) {
    extern __shared__ float xs[]; /* [RB][min(K, F32_KC)] */
    constexpr int WAVES = 256 / VLA_WAVE;
    const int lane = threadIdx.x % VLA_WAVE, wave = threadIdx.x / VLA_WAVE;
    const int t0 = blockIdx.x * RB, KC = K < F32_KC ? K : F32_KC;
    const int nb = (blockIdx.y * WAVES + wave) * CPW;
    float acc[CPW][RB] = {};
    for (int k0 = 0; k0 < K; k0 += KC) {
        const int kc = K - k0 < KC ? K - k0 : KC;
        if (k0)
            __syncthreads();
        for (int i = threadIdx.x; i < RB * kc; i += 256) {
            const int r = i / kc, k = i % kc;
            xs[r * KC + k] = t0 + r < T ? X[(size_t)(t0 + r) * ldx + k0 + k] : 0.0f;
        }
        __syncthreads();
        /* unrolled so several k steps' W loads are in flight; each lane's FMA order is unchanged */
#pragma unroll 4
        for (int k = lane; k < kc; k += VLA_WAVE) {
            float xv[RB];
#pragma unroll
            for (int r = 0; r < RB; ++r)
                xv[r] = xs[r * KC + k];
#pragma unroll
            for (int c = 0; c < CPW; ++c) {
                const float wk = nb + c < N ? W[(size_t)(nb + c) * K + k0 + k] : 0.0f;
#pragma unroll
                for (int r = 0; r < RB; ++r)
                    acc[c][r] = fmaf(xv[r], wk, acc[c][r]);
            }
        }
    }
#pragma unroll
    for (int c = 0; c < CPW; ++c)
#pragma unroll
        for (int r = 0; r < RB; ++r)
            for (int o = VLA_WAVE / 2; o > 0; o >>= 1)
                acc[c][r] += __shfl_xor(acc[c][r], o);
    static_assert(CPW * RB <= VLA_WAVE, "one output per lane");
    const int c = lane / RB, r = lane % RB;
    if (lane < CPW * RB && nb + c < N && t0 + r < T) {
        float v = 0.0f;
#pragma unroll
        for (int cc = 0; cc < CPW; ++cc)
#pragma unroll
            for (int rr = 0; rr < RB; ++rr)
                if (cc == c && rr == r)
                    v = acc[cc][rr];
        float *y = Y + (size_t)(t0 + r) * ldy + nb + c;
        /* same expressions as k_bias, k_bias_silu and k_euler on the stored sum */
        switch (epi) {
        case VK_F32_BIAS: *y = v + bias[nb + c]; break;
        case VK_F32_BIAS_SILU: *y = silu_w(v + bias[nb + c]); break;
        case VK_F32_EULER: *y = *y + (v + bias[nb + c]) * dt; break;
        case VK_F32_BIAS_RELU: {
            const float a = v + bias[nb + c];
            *y = a > 0.0f ? a : 0.0f;
        } break;
        default: *y = beta != 0.0f ? *y + v : v;
        }
    }
}

static bool f32_rows_ok(int K, int T) {
    return T <= 256 && K <= 1024 && 8 * 4 <= VLA_WAVE;
}

static int gemm_f32_rows(const float *W, const float *X, int ldx, float *Y, int ldy, int N, int K,
                         int T, float beta, const float *bias, int epi, float dt, hipStream_t s) {
    constexpr int RB = 8, CPW = 4;
    const int cols_per_block = (256 / VLA_WAVE) * CPW;
    dim3 grid((T + RB - 1) / RB, (N + cols_per_block - 1) / cols_per_block);
    const size_t lds = (size_t)RB * (K < F32_KC ? K : F32_KC) * sizeof(float);
    k_gemm_f32_rows<RB, CPW><<<grid, 256, lds, s>>>(W, X, ldx, Y, ldy, N, K, T, beta, bias, epi,
                                                   dt);
    return hipGetLastError() == hipSuccess ? 0 : -1;
}

extern "C" int vk_gemm_f32(const float *W, const float *X, int ldx, float *Y, int ldy, int N,
                           int K, int T, float beta, hipStream_t s) {
    if (f32_rows_ok(K, T))
        return gemm_f32_rows(W, X, ldx, Y, ldy, N, K, T, beta, NULL, VK_F32_STORE, 0.0f, s);
    /* 8x8 per thread: 1.26x the 4x4 tile on the SigLIP patch embedding (3072 x 768 x 768) */
    dim3 grid((N + 127) / 128, (T + 127) / 128);
    k_gemm_f32<8, 8><<<grid, 256, 0, s>>>(W, X, ldx, Y, ldy, N, K, T, beta);
    return hipGetLastError() == hipSuccess ? 0 : -1;
}

/*
 * vk_gemm_f32 on 64 x 64 tiles, or 32 x 32 when those still leave CUs idle:
 * each output still sums k in order, so the bits are the 128 x 128 tile's;
 * for N of a few hundred over hundreds of rows.
 */
extern "C" int vk_gemm_f32_t64(const float *W, const float *X, int ldx, float *Y, int ldy, int N,
                               int K, int T, float beta, hipStream_t s) {
    if (((N + 63) / 64) * ((T + 63) / 64) >= 96) {
        k_gemm_f32<4, 4><<<dim3((N + 63) / 64, (T + 63) / 64), 256, 0, s>>>(W, X, ldx, Y, ldy, N,
                                                                            K, T, beta);
    } else {
        k_gemm_f32<2, 2><<<dim3((N + 31) / 32, (T + 31) / 32), 256, 0, s>>>(W, X, ldx, Y, ldy, N,
                                                                            K, T, beta);
    }
    return hipGetLastError() == hipSuccess ? 0 : -1;
}

extern "C" int vk_gemm_f32_epi(const float *W, const float *X, int ldx, float *Y, int ldy, int N,
                               int K, int T, const float *bias, int epi, float dt, hipStream_t s) {
    if (!f32_rows_ok(K, T))
        return -1;
    return gemm_f32_rows(W, X, ldx, Y, ldy, N, K, T, 0.0f, bias, epi, dt, s);
}

extern "C" int vk_gemm_f32_epi_wide(const float *W, const float *X, int ldx, float *Y, int ldy,
                                    int N, int K, int T, const float *bias, int epi, float dt,
                                    hipStream_t s) {
    if (T > 256 || 8 * 4 > VLA_WAVE)
        return -1;
    return gemm_f32_rows(W, X, ldx, Y, ldy, N, K, T, 0.0f, bias, epi, dt, s);
}

/*
 * k_gemm_f32_rows on weights in lane-quad order (vk_f32_pack_quad). Its lane l
 * sums k = l, l + 32, l + 64, ... in order, four bytes a load; here each
 * column's weights are 128-k blocks of [lane][4], Wq[n][q][l][i] =
 * W[n][128 q + l + 32 i], so one 16-byte load gives a lane its next four k and
 * a wave reads 512 contiguous bytes. X goes through LDS in the same order.
 * Each lane's FMA sequence and the shuffle tree are k_gemm_f32_rows', so the
 * sums are the same bit for bit.
 */
#define F32Q_KC 1024
template <int RB, int CPW>
__global__ void __launch_bounds__(256)
k_gemm_f32q_rows(const float *__restrict__ Wq, const float *__restrict__ X, int ldx,
                 float *__restrict__ Y, int ldy, int N, int K, int T,
                 const float *__restrict__ bias, int epi, float dt) {
    constexpr int UNR = 4; /* 128-k blocks whose weight loads go out together */
    static_assert(CPW * RB <= VLA_WAVE, "one output per lane");
    extern __shared__ v4f xs4[]; /* [RB][min(Kp, F32Q_KC) / 4], X in quad order */
    constexpr int WAVES = 256 / VLA_WAVE;
    const int lane = threadIdx.x % VLA_WAVE, wave = threadIdx.x / VLA_WAVE;
    const int Kp = (K + 127) / 128 * 128, KC = Kp < F32Q_KC ? Kp : F32Q_KC, KQ = KC / 4;
    const int t0 = blockIdx.x * RB;
    const int nb = (blockIdx.y * WAVES + wave) * CPW;
    float acc[CPW][RB] = {};
    for (int k0 = 0; k0 < Kp; k0 += KC) {
        const int kc = Kp - k0 < KC ? Kp - k0 : KC;
        if (k0)
            __syncthreads();
        for (int r = 0; r < RB; ++r)
            for (int j = threadIdx.x; j < kc / 4; j += 256) {
                /* quad j = 32 q + l holds k = 128 q + l + 32 i */
                const int k = k0 + (j >> 5) * 128 + (j & 31);
                v4f v;
#pragma unroll
                for (int i = 0; i < 4; ++i)
                    v[i] = t0 + r < T && k + 32 * i < K ? X[(size_t)(t0 + r) * ldx + k + 32 * i]
                                                        : 0.0f;
                xs4[r * KQ + j] = v;
            }
        __syncthreads();
        for (int qb = 0; qb < kc; qb += 128 * UNR) {
            v4f w[UNR][CPW];
#pragma unroll
            for (int u = 0; u < UNR; ++u)
#pragma unroll
                for (int c = 0; c < CPW; ++c)
                    w[u][c] = qb + 128 * u < kc && nb + c < N
                                  ? *reinterpret_cast<const v4f *>(
                                        Wq + (size_t)(nb + c) * Kp + k0 + qb + 128 * u + 4 * lane)
                                  : v4f{0.f, 0.f, 0.f, 0.f};
#pragma unroll
            for (int u = 0; u < UNR; ++u) {
                if (qb + 128 * u >= kc)
                    break;
                const int kl = k0 + qb + 128 * u + lane;
                const bool full = k0 + qb + 128 * (u + 1) <= K;
#pragma unroll
                for (int r = 0; r < RB; ++r) {
                    const v4f x = xs4[r * KQ + (qb >> 2) + 32 * u + lane];
#pragma unroll
                    for (int c = 0; c < CPW; ++c)
#pragma unroll
                        for (int i = 0; i < 4; ++i)
                            if (full || kl + 32 * i < K)
                                acc[c][r] = fmaf(x[i], w[u][c][i], acc[c][r]);
                }
            }
        }
    }
#pragma unroll
    for (int c = 0; c < CPW; ++c)
#pragma unroll
        for (int r = 0; r < RB; ++r)
            for (int o = VLA_WAVE / 2; o > 0; o >>= 1)
                acc[c][r] += __shfl_xor(acc[c][r], o);
    const int c = lane / RB, r = lane % RB;
    if (lane < CPW * RB && nb + c < N && t0 + r < T) {
        float v = 0.0f;
#pragma unroll
        for (int cc = 0; cc < CPW; ++cc)
#pragma unroll
            for (int rr = 0; rr < RB; ++rr)
                if (cc == c && rr == r)
                    v = acc[cc][rr];
        float *y = Y + (size_t)(t0 + r) * ldy + nb + c;
        /* k_gemm_f32_rows' epilogue */
        switch (epi) {
        case VK_F32_BIAS: *y = v + bias[nb + c]; break;
        case VK_F32_BIAS_SILU: *y = silu_w(v + bias[nb + c]); break;
        case VK_F32_EULER: *y = *y + (v + bias[nb + c]) * dt; break;
        case VK_F32_BIAS_RELU: {
            const float a = v + bias[nb + c];
            *y = a > 0.0f ? a : 0.0f;
        } break;
        default: *y = v;
        }
    }
}

__global__ void k_f32_pack_quad(const float *__restrict__ W, float *__restrict__ Wq, int N, int K,
                                int Kp) {
    const size_t i = (size_t)blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= (size_t)N * Kp)
        return;
    const int n = (int)(i / Kp), j = (int)(i % Kp);
    const int k = (j & ~127) + ((j >> 2) & 31) + 32 * (j & 3);
    Wq[i] = k < K ? W[(size_t)n * K + k] : 0.0f;
}

extern "C" size_t vk_f32_quad_elems(int N, int K) { return (size_t)N * ((K + 127) / 128 * 128); }

extern "C" int vk_f32_pack_quad(const float *W, float *Wq, int N, int K, hipStream_t s) {
    const int Kp = (K + 127) / 128 * 128;
    const size_t n = (size_t)N * Kp;
    k_f32_pack_quad<<<(unsigned)((n + 255) / 256), 256, 0, s>>>(W, Wq, N, K, Kp);
    return hipGetLastError() == hipSuccess ? 0 : -1;
}

template <int RB, int CPW>
static int launch_f32q_rows(const float *Wq, const float *X, int ldx, float *Y, int ldy, int N,
                            int K, int T, const float *bias, int epi, float dt, hipStream_t s) {
    const int cols_per_block = (256 / VLA_WAVE) * CPW;
    const int Kp = (K + 127) / 128 * 128;
    dim3 grid((T + RB - 1) / RB, (N + cols_per_block - 1) / cols_per_block);
    const size_t lds = (size_t)RB * (Kp < F32Q_KC ? Kp : F32Q_KC) * sizeof(float);
    k_gemm_f32q_rows<RB, CPW><<<grid, 256, lds, s>>>(Wq, X, ldx, Y, ldy, N, K, T, bias, epi, dt);
    return hipGetLastError() == hipSuccess ? 0 : -1;
}

extern "C" int vk_gemm_f32q_epi(const float *Wq, const float *X, int ldx, float *Y, int ldy,
                                int N, int K, int T, const float *bias, int epi, float dt,
                                hipStream_t s) {
    if (T > 256 || 4 * 4 > VLA_WAVE)
        return -1;
    /* one row a block up to 8 rows (more blocks), else 4: 1536 x 3072 at 40 rows 281 -> 144 us */
    return T <= 8 ? launch_f32q_rows<1, 4>(Wq, X, ldx, Y, ldy, N, K, T, bias, epi, dt, s)
                  : launch_f32q_rows<4, 2>(Wq, X, ldx, Y, ldy, N, K, T, bias, epi, dt, s);
}
