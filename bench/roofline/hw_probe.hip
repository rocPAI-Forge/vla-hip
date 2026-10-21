/*
 * Measured roofline ceilings for the local GPU: DRAM / MALL / L2 read
 * bandwidth, write and copy bandwidth, LDS bandwidth, WMMA and FP32 peaks,
 * launch overhead (stream and hipGraph). Prints one "key value unit" line per
 * ceiling; --json prints the same set as a JSON object for roofline.py.
 *
 *   hipcc -O3 --offload-arch=gfx1151 -o hw_probe hw_probe.hip
 */
#include <hip/hip_runtime.h>
#include <hip/hip_fp16.h>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <algorithm>
#include <string>
#include <vector>

#define CK(x)                                                                  \
    do {                                                                       \
        hipError_t e_ = (x);                                                   \
        if (e_ != hipSuccess) {                                                \
            fprintf(stderr, "%s:%d %s\n", __FILE__, __LINE__, hipGetErrorString(e_)); \
            exit(1);                                                           \
        }                                                                      \
    } while (0)

typedef short v16s __attribute__((ext_vector_type(16)));
typedef _Float16 v16h __attribute__((ext_vector_type(16)));
typedef float v8f __attribute__((ext_vector_type(8)));
typedef int v4i __attribute__((ext_vector_type(4)));
typedef int v8i __attribute__((ext_vector_type(8)));

/* ---- bandwidth ---------------------------------------------------------- */

__global__ void k_read(const uint4 *__restrict__ p, size_t n, int reps, unsigned *out) {
    unsigned acc = 0;
    const size_t stride = (size_t)gridDim.x * blockDim.x;
    /* per-rep rotated start so loads cannot be hoisted across reps */
    const bool pow2 = (n & (n - 1)) == 0;
    const size_t span = pow2 ? (n > 8 * stride ? n : 8 * stride) : n;
    for (int r = 0; r < reps; ++r) {
        const size_t rot = ((size_t)r * 4099u * 64u) % n;
        for (size_t i = blockIdx.x * (size_t)blockDim.x + threadIdx.x; i < span; i += stride) {
            size_t j = i + rot;
            j = pow2 ? (j & (n - 1)) : (j >= n ? j - n : j);
            const uint4 v = p[j];
            acc += (v.x ^ v.y) + (v.z ^ v.w) * (unsigned)(r + 1);
        }
    }
    if (acc == 0x9e3779b9u)
        out[0] = acc;
}

__global__ void k_write(uint4 *__restrict__ p, size_t n) {
    const size_t stride = (size_t)gridDim.x * blockDim.x;
    for (size_t i = blockIdx.x * (size_t)blockDim.x + threadIdx.x; i < n; i += stride)
        p[i] = make_uint4((unsigned)i, 0, 0, 0);
}

__global__ void k_copy(const uint4 *__restrict__ a, uint4 *__restrict__ b, size_t n) {
    const size_t stride = (size_t)gridDim.x * blockDim.x;
    for (size_t i = blockIdx.x * (size_t)blockDim.x + threadIdx.x; i < n; i += stride)
        b[i] = a[i];
}

__global__ void k_lds(int reps, float *out) {
    __shared__ float4 s[256 * 4];
    const int t = threadIdx.x;
    for (int i = t; i < 256 * 4; i += blockDim.x)
        s[i] = make_float4((float)i, 0.f, 0.f, 0.f);
    __syncthreads();
    float4 acc = make_float4(0.f, 0.f, 0.f, 0.f);
    int idx = t;
    for (int r = 0; r < reps; ++r) {
#pragma unroll
        for (int u = 0; u < 4; ++u) {
            const float4 v = s[(idx + u * 256) & 1023];
            acc.x += v.x; acc.y += v.y; acc.z += v.z; acc.w += v.w;
        }
        idx = (idx + 32) & 1023;
    }
    if (acc.x == -1.f)
        out[0] = acc.x + acc.y + acc.z + acc.w;
}

/* ---- compute peaks (register-only, 8 independent accumulators per wave) -- */

constexpr int CH = 8;

__global__ void k_wmma_bf16(int iters, float *out) {
    v16s a, b;
    for (int i = 0; i < 16; ++i) {
        a[i] = (short)(0x3f80 + threadIdx.x + i);
        b[i] = (short)(0x3f80 - i);
    }
    v8f c[CH];
    for (int j = 0; j < CH; ++j)
        c[j] = (v8f){};
    for (int it = 0; it < iters; ++it)
#pragma unroll
        for (int j = 0; j < CH; ++j)
            c[j] = __builtin_amdgcn_wmma_f32_16x16x16_bf16_w32(a, b, c[j]);
    float s = 0.f;
    for (int j = 0; j < CH; ++j)
        s += c[j][0];
    if (s == -1.f)
        out[0] = s;
}

/*
 * Same issue pattern with random bf16 operands cycled over 4 register sets:
 * high-toggle data draws more power, so this is the sustained real-weight
 * ceiling once the package reaches its power limit.
 */
__global__ void k_wmma_bf16_rand(int iters, float *out) {
    v16s a[4], b[4];
    unsigned h = threadIdx.x * 2654435761u + blockIdx.x * 40503u + 1u;
    for (int r = 0; r < 4; ++r)
        for (int i = 0; i < 16; ++i) {
            h ^= h << 13; h ^= h >> 17; h ^= h << 5;
            a[r][i] = (short)(0x3c00 | (h & 0x80ff));
            h ^= h << 13; h ^= h >> 17; h ^= h << 5;
            b[r][i] = (short)(0x3c00 | (h & 0x80ff));
        }
    v8f c[CH];
    for (int j = 0; j < CH; ++j)
        c[j] = (v8f){};
    for (int it = 0; it < iters; it += 4)
#pragma unroll
        for (int r = 0; r < 4; ++r)
#pragma unroll
            for (int j = 0; j < CH; ++j)
                c[j] = __builtin_amdgcn_wmma_f32_16x16x16_bf16_w32(a[r], b[(r + j) & 3], c[j]);
    float s = 0.f;
    for (int j = 0; j < CH; ++j)
        s += c[j][0];
    if (s == -1.f)
        out[0] = s;
}

__global__ void k_wmma_f16(int iters, float *out) {
    v16h a, b;
    for (int i = 0; i < 16; ++i) {
        a[i] = (_Float16)(1.f + 0.001f * (threadIdx.x + i));
        b[i] = (_Float16)(1.f - 0.001f * i);
    }
    v8f c[CH];
    for (int j = 0; j < CH; ++j)
        c[j] = (v8f){};
    for (int it = 0; it < iters; ++it)
#pragma unroll
        for (int j = 0; j < CH; ++j)
            c[j] = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32(a, b, c[j]);
    float s = 0.f;
    for (int j = 0; j < CH; ++j)
        s += c[j][0];
    if (s == -1.f)
        out[0] = s;
}

__global__ void k_wmma_f16acc(int iters, float *out) {
    v16h a, b, c[CH];
    for (int i = 0; i < 16; ++i) {
        a[i] = (_Float16)(0.001f * (threadIdx.x + i));
        b[i] = (_Float16)(0.001f * i);
    }
    for (int j = 0; j < CH; ++j)
        c[j] = (v16h){};
    for (int it = 0; it < iters; ++it)
#pragma unroll
        for (int j = 0; j < CH; ++j)
            c[j] = __builtin_amdgcn_wmma_f16_16x16x16_f16_w32(a, b, c[j], false);
    float s = 0.f;
    for (int j = 0; j < CH; ++j)
        s += (float)c[j][0];
    if (s == -1.f)
        out[0] = s;
}

__global__ void k_wmma_iu8(int iters, float *out) {
    v4i a, b;
    for (int i = 0; i < 4; ++i) {
        a[i] = 0x01010101 * (int)(threadIdx.x + i);
        b[i] = 0x01010101 * i;
    }
    v8i c[CH];
    for (int j = 0; j < CH; ++j)
        c[j] = (v8i){};
    for (int it = 0; it < iters; ++it)
#pragma unroll
        for (int j = 0; j < CH; ++j)
            c[j] = __builtin_amdgcn_wmma_i32_16x16x16_iu8_w32(true, a, true, b, c[j], false);
    int s = 0;
    for (int j = 0; j < CH; ++j)
        s += c[j][0];
    if (s == -1)
        out[0] = (float)s;
}

__global__ void k_fma_f32(int iters, float *out) {
    float x[CH];
    const float m = 1.0000001f, a = 1e-7f;
    for (int j = 0; j < CH; ++j)
        x[j] = threadIdx.x + j;
    for (int it = 0; it < iters; ++it)
#pragma unroll
        for (int j = 0; j < CH; ++j)
            x[j] = fmaf(x[j], m, a);
    float s = 0.f;
    for (int j = 0; j < CH; ++j)
        s += x[j];
    if (s == -1.f)
        out[0] = s;
}

__global__ void k_empty() {}

/* ---- host --------------------------------------------------------------- */

struct Res {
    std::string key, unit;
    double val;
};
static std::vector<Res> g_res;
static void put(const char *key, double v, const char *unit) { g_res.push_back({key, unit, v}); }

template <class F>
static float time_ms(F f, int reps) {
    hipEvent_t a, b;
    CK(hipEventCreate(&a));
    CK(hipEventCreate(&b));
    f();
    CK(hipDeviceSynchronize());
    std::vector<float> t;
    for (int r = 0; r < reps; ++r) {
        CK(hipEventRecord(a));
        f();
        CK(hipEventRecord(b));
        CK(hipEventSynchronize(b));
        float ms;
        CK(hipEventElapsedTime(&ms, a, b));
        t.push_back(ms);
    }
    std::sort(t.begin(), t.end());
    CK(hipEventDestroy(a));
    CK(hipEventDestroy(b));
    return t[t.size() / 2];
}

int main(int argc, char **argv) {
    const bool json = argc > 1 && !strcmp(argv[1], "--json");
    hipDeviceProp_t pr;
    CK(hipGetDeviceProperties(&pr, 0));
    /* RDNA in WGP mode reports WGPs (2 CUs each) as multiProcessorCount */
    const int cu = pr.multiProcessorCount;
    unsigned *dout;
    float *fout;
    CK(hipMalloc(&dout, 64));
    CK(hipMalloc(&fout, 64));

    /* read bandwidth vs footprint: L2 (2 MB), MALL (32 MB), DRAM */
    const size_t big = (size_t)1 << 30;
    uint4 *pa, *pb;
    CK(hipMalloc(&pa, big));
    CK(hipMalloc(&pb, big));
    CK(hipMemset(pa, 1, big));
    CK(hipMemset(pb, 0, big));
    struct { const char *key; size_t bytes; } rd[] = {
        { "read_bw_1MB", (size_t)1 << 20 },   { "read_bw_4MB", (size_t)4 << 20 },
        { "read_bw_8MB", (size_t)8 << 20 },   { "read_bw_16MB", (size_t)16 << 20 },
        { "read_bw_24MB", (size_t)24 << 20 }, { "read_bw_64MB", (size_t)64 << 20 },
        { "read_bw_1GB", big },
    };
    for (auto &r : rd) {
        const size_t n = r.bytes / 16;
        const int grid = cu * 32;
        const size_t stride = (size_t)grid * 256;
        const bool pow2 = (n & (n - 1)) == 0;
        const size_t span = pow2 ? std::max(n, 8 * stride) : n;
        const int reps = (int)std::max<size_t>(1, ((size_t)2 << 30) / (span * 16));
        const float ms = time_ms([&] { k_read<<<grid, 256>>>(pa, n, reps, dout); }, 7);
        put(r.key, (double)span * 16 * reps / (ms * 1e-3) / 1e9, "GB/s");
    }
    {
        const size_t n = big / 16;
        float ms = time_ms([&] { k_write<<<cu * 32, 256>>>(pb, n); }, 7);
        put("write_bw_1GB", (double)big / (ms * 1e-3) / 1e9, "GB/s");
        ms = time_ms([&] { k_copy<<<cu * 32, 256>>>(pa, pb, n); }, 7);
        put("copy_bw_1GB", 2.0 * big / (ms * 1e-3) / 1e9, "GB/s");
    }
    CK(hipFree(pa));
    CK(hipFree(pb));

    /* LDS: each thread reads one float4 per ds_read_b128 */
    {
        const int reps = 4096, grid = cu * 8, blk = 256;
        const float ms = time_ms([&] { k_lds<<<grid, blk>>>(reps, fout); }, 7);
        put("lds_bw", (double)grid * blk * reps * 4 * 16 / (ms * 1e-3) / 1e12, "TB/s");
    }

    /* compute peaks: 4 waves / block, 2 blocks / CU slot x 8 */
    {
        const int grid = cu * 16, blk = 128, it = 4096;
        const double waves = (double)grid * blk / 32;
        const double mm = waves * it * CH * 16.0 * 16 * 16 * 2;
        float ms = time_ms([&] { k_wmma_bf16<<<grid, blk>>>(it, fout); }, 7);
        put("wmma_bf16_f32acc", mm / (ms * 1e-3) / 1e12, "TFLOP/s");
        /* ~2 s of back-to-back launches so the clock settles at the power limit */
        const int itl = it * 16;
        for (int w = 0; w < 20; ++w) k_wmma_bf16_rand<<<grid, blk>>>(itl, fout);
        ms = time_ms([&] { k_wmma_bf16_rand<<<grid, blk>>>(itl, fout); }, 20);
        put("wmma_bf16_rand_sustained", mm * 16 / (ms * 1e-3) / 1e12, "TFLOP/s");
        ms = time_ms([&] { k_wmma_f16<<<grid, blk>>>(it, fout); }, 7);
        put("wmma_f16_f32acc", mm / (ms * 1e-3) / 1e12, "TFLOP/s");
        ms = time_ms([&] { k_wmma_f16acc<<<grid, blk>>>(it, fout); }, 7);
        put("wmma_f16_f16acc", mm / (ms * 1e-3) / 1e12, "TFLOP/s");
        ms = time_ms([&] { k_wmma_iu8<<<grid, blk>>>(it, fout); }, 7);
        put("wmma_iu8_i32acc", mm / (ms * 1e-3) / 1e12, "TOP/s");
        const int it2 = 16384;
        ms = time_ms([&] { k_fma_f32<<<grid * 4, 256>>>(it2, fout); }, 7);
        put("fma_f32", (double)grid * 4 * 256 * it2 * CH * 2 / (ms * 1e-3) / 1e12, "TFLOP/s");
    }

    /* launch overhead: back-to-back empty kernels, stream vs graph replay */
    {
        const int n = 2000;
        float ms = time_ms([&] { for (int i = 0; i < n; ++i) k_empty<<<1, 32>>>(); }, 5);
        put("launch_stream", ms * 1e3 / n, "us/kernel");
        hipStream_t s;
        CK(hipStreamCreate(&s));
        hipGraph_t g;
        hipGraphExec_t ge;
        CK(hipStreamBeginCapture(s, hipStreamCaptureModeGlobal));
        for (int i = 0; i < n; ++i)
            k_empty<<<1, 32, 0, s>>>();
        CK(hipStreamEndCapture(s, &g));
        CK(hipGraphInstantiate(&ge, g, nullptr, nullptr, 0));
        ms = time_ms([&] { CK(hipGraphLaunch(ge, 0)); }, 5);
        put("launch_graph", ms * 1e3 / n, "us/kernel");
        CK(hipGraphExecDestroy(ge));
        CK(hipGraphDestroy(g));
        CK(hipStreamDestroy(s));
    }

    if (json) {
        printf("{\n  \"device\": \"%s\",\n  \"arch\": \"%s\",\n  \"mp_count\": %d,\n  \"max_sclk_mhz\": %d",
               pr.name, pr.gcnArchName, cu, pr.clockRate / 1000);
        for (auto &r : g_res)
            printf(",\n  \"%s\": %.4g", r.key.c_str(), r.val);
        printf("\n}\n");
    } else {
        printf("device %s (%s) mp_count=%d max_sclk=%d MHz\n", pr.name, pr.gcnArchName, cu,
               pr.clockRate / 1000);
        for (auto &r : g_res)
            printf("%-18s %10.3f %s\n", r.key.c_str(), r.val, r.unit.c_str());
    }
    return 0;
}
