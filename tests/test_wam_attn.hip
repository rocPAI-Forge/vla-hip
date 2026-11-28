// wam_attention_fused against wam_attention: bitwise on random data, and their times.
//   make HIP_ARCH=gfx1151 tests/test_wam_attn && ./tests/test_wam_attn
#include <hip/hip_runtime.h>

#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <vector>

#include "wam.h"

static uint16_t bf(float f) {
    uint32_t u;
    memcpy(&u, &f, 4);
    u += 0x7fff + ((u >> 16) & 1);
    return (uint16_t)(u >> 16);
}

static float rnd() {
    float s = 0;
    for (int i = 0; i < 4; i++) s += rand() / (float)RAND_MAX - 0.5f;
    return s * 1.7f;
}

template <class T>
static T *dev(size_t n) {
    T *p;
    if (hipMalloc(&p, n * sizeof(T)) != hipSuccess) exit(2);
    return p;
}

int main() {
    const int D = 3072, H = 24;
    struct C { int N, L; float qs; } cases[] = {
        {128, 2160, 1.f}, {128, 2160, 4.f}, {128, 512, 1.f}, {128, 513, 1.f}, {128, 300, 2.f},
        {128, 1000, 3.f}, {16, 2160, 1.f}, {16, 1, 1.f}, {16, 17, 1.f}, {32, 1536, 6.f},
        {128, 160, 1.f}, {112, 2047, 2.f}, {512, 2160, 1.f},
    };
    int bad = 0;
    for (const C &c : cases) {
        const int B = 2, N = c.N, L = c.L, Lp = WAM_LPAD(L);
        std::vector<uint16_t> hq((size_t)B * N * D), hk((size_t)B * L * D), hv((size_t)B * D * Lp, 0);
        srand(7 + L + N);
        for (auto &x : hq) x = bf(rnd() * c.qs);
        for (auto &x : hk) x = bf(rnd());
        for (int b = 0; b < B; b++)
            for (int d = 0; d < D; d++)
                for (int l = 0; l < L; l++) hv[((size_t)b * D + d) * Lp + l] = bf(rnd());
        uint16_t *Q = dev<uint16_t>(hq.size()), *K = dev<uint16_t>(hk.size()), *V = dev<uint16_t>(hv.size());
        uint16_t *O1 = dev<uint16_t>((size_t)B * N * D), *O2 = dev<uint16_t>((size_t)B * N * D);
        float *S = dev<float>((size_t)H * N * L), *O32 = dev<float>((size_t)WAM_MAXB * N * D),
              *st = dev<float>((size_t)2 * H * N * WAM_MAXB);
        uint16_t *P = dev<uint16_t>((size_t)H * N * Lp);
        (void)hipMemcpy(Q, hq.data(), hq.size() * 2, hipMemcpyHostToDevice);
        (void)hipMemcpy(K, hk.data(), hk.size() * 2, hipMemcpyHostToDevice);
        (void)hipMemcpy(V, hv.data(), hv.size() * 2, hipMemcpyHostToDevice);
        hipEvent_t e0, e1;
        (void)hipEventCreate(&e0);
        (void)hipEventCreate(&e1);
        auto old = [&]() {
            for (int b = 0; b < B; b++)
                wam_attention(Q + (size_t)b * N * D, K + (size_t)b * L * D, V + (size_t)b * D * Lp,
                              O1 + (size_t)b * N * D, S, P, O32, st, N, L, D, H, 0);
        };
        auto fused = [&]() { wam_attention_fused(Q, K, V, O2, B, N, L, D, H, 0); };
        old();
        fused();
        (void)hipDeviceSynchronize();
        std::vector<uint16_t> a((size_t)B * N * D), b2(a.size());
        (void)hipMemcpy(a.data(), O1, a.size() * 2, hipMemcpyDeviceToHost);
        (void)hipMemcpy(b2.data(), O2, a.size() * 2, hipMemcpyDeviceToHost);
        size_t diff = 0;
        for (size_t i = 0; i < a.size(); i++) diff += a[i] != b2[i];
        float t[2];
        for (int w = 0; w < 2; w++) {
            const int reps = 20;
            (void)hipEventRecord(e0, 0);
            for (int i = 0; i < reps; i++) w ? fused() : old();
            (void)hipEventRecord(e1, 0);
            (void)hipEventSynchronize(e1);
            (void)hipEventElapsedTime(&t[w], e0, e1);
            t[w] = t[w] * 1e3f / reps;
        }
        printf("N %3d L %4d  %s (%zu of %zu differ)   old %7.1f us  fused %7.1f us  (2 batch elements)\n", N, L,
               diff ? "DIFFER" : "equal ", diff, a.size(), t[0], t[1]);
        bad += diff != 0;
        hipFree(Q); hipFree(K); hipFree(V); hipFree(O1); hipFree(O2); hipFree(S); hipFree(O32);
        hipFree(st); hipFree(P);
    }
    printf(bad ? "test_wam_attn: FAIL\n" : "test_wam_attn: PASS\n");
    return bad != 0;
}
