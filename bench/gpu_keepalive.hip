// Keeps the GPU from idling: a one-wave kernel every PERIOD_US microseconds
// until the parent process exits (bench/gr00t_sonic.py timing --keepalive).
//   gpu_keepalive [PERIOD_US]    default 2000
#include <hip/hip_runtime.h>
#include <unistd.h>

#include <chrono>
#include <cstdlib>
#include <thread>

__global__ void tick(int *p) {
    if (threadIdx.x == 0)
        p[0] += 1;
}

int main(int argc, char **argv) {
    const int period_us = argc > 1 ? atoi(argv[1]) : 2000;
    const pid_t parent = getppid();
    int *d = nullptr;
    if (period_us < 1 || hipMalloc(&d, sizeof(int)) != hipSuccess)
        return 1;
    while (getppid() == parent) {
        tick<<<1, 32>>>(d);
        if (hipDeviceSynchronize() != hipSuccess)
            return 1;
        std::this_thread::sleep_for(std::chrono::microseconds(period_us));
    }
    return hipFree(d) == hipSuccess ? 0 : 1;
}
