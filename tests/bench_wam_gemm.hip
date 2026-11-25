// Times wam_gemm on LingBot-VA's GEMM shapes with random bf16 operands.
//   make HIP_ARCH=gfx1151 tests/bench_wam_gemm && ./tests/bench_wam_gemm
#include <hip/hip_runtime.h>

#include <cstdio>
#include <cstdlib>
#include <vector>

#include "wam.h"

int main() {
    struct Shape { int T, K, N; const char *what; };
    const Shape shapes[] = {
        {32, 3072, 3072, "action q/k/v/o"},  {32, 3072, 14336, "action ffn up"},
        {32, 14336, 3072, "action ffn down"}, {256, 3072, 3072, "video q/k/v/o"},
        {256, 3072, 14336, "video ffn up"},   {256, 14336, 3072, "video ffn down"},
    };
    /* NW weight copies (> 256 MB together) rotated per call, so weights come from DRAM
     * as in the model rather than from the 32 MB MALL */
    const int NW = 4;
    size_t maxw = (size_t)14400 * 3072, maxx = (size_t)256 * 14400;
    std::vector<uint16_t> h(maxw);
    srand(1);
    for (auto &v : h) v = (uint16_t)(0x3c00 + (rand() & 0x3ff) - 0x200) ^ (uint16_t)((rand() & 1) << 15);
    uint16_t *Wr[NW], *X, *B, *Y;
    for (int i = 0; i < NW; i++) {
        (void)hipMalloc(&Wr[i], maxw * 2);
        (void)hipMemcpy(Wr[i], h.data(), maxw * 2, hipMemcpyHostToDevice);
    }
    (void)hipMalloc(&X, maxx * 2);
    (void)hipMalloc(&B, 14336 * 2);
    (void)hipMalloc(&Y, (size_t)256 * 14336 * 2);
    (void)hipMemcpy(X, h.data(), maxx * 2, hipMemcpyHostToDevice);
    (void)hipMemcpy(B, h.data(), 14336 * 2, hipMemcpyHostToDevice);
    hipEvent_t a, b;
    (void)hipEventCreate(&a);
    (void)hipEventCreate(&b);
    for (const Shape &s : shapes) {
        for (int i = 0; i < 3; i++) wam_gemm(Wr[i % NW], X, B, Y, s.T, s.K, s.N, 0, 0);
        const int reps = 20;
        (void)hipEventRecord(a, 0);
        for (int i = 0; i < reps; i++) wam_gemm(Wr[i % NW], X, B, Y, s.T, s.K, s.N, 0, 0);
        (void)hipEventRecord(b, 0);
        (void)hipEventSynchronize(b);
        float ms;
        (void)hipEventElapsedTime(&ms, a, b);
        double us = ms * 1e3 / reps;
        double gb = (double)s.N * s.K * 2 / (us * 1e3);
        double tf = 2.0 * s.T * s.N * s.K / (us * 1e6);
        printf("%-16s T %3d K %5d N %5d  %8.1f us  %6.1f GB/s weights  %5.1f TFLOP/s\n", s.what, s.T,
               s.K, s.N, us, gb, tf);
        if (s.K > 8192) { /* the same with rows padded by 64 elements */
            const int ld = s.K + 64;
            hipEventRecord(a, 0);
            for (int i = 0; i < reps; i++)
                wam_gemm_ld(Wr[i % NW], ld, X, ld, B, Y, s.N, s.T, s.K, s.N, 0, 0);
            hipEventRecord(b, 0);
            hipEventSynchronize(b);
            hipEventElapsedTime(&ms, a, b);
            printf("%-16s   padded rows (ld %d)       %8.1f us\n", "", ld, ms * 1e3 / reps);
        }
    }
    return 0;
}
