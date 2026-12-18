// cuInit / context creation variants (docs/REPORT.md startup detail). Usage: ctx_probe 0|1|2|3 (ctx, primary, primary+spin, blocking-sync)
#include <cuda.h>
#include <stdio.h>
#include <stdlib.h>
#include <time.h>
static double now(void) { struct timespec t; clock_gettime(CLOCK_MONOTONIC, &t); return t.tv_sec + t.tv_nsec * 1e-9; }
int main(int argc, char **argv) {
    int mode = atoi(argv[1]); double t0 = now();
    cuInit(0); CUdevice d; cuDeviceGet(&d, 0); double t1 = now();
    CUcontext c; CUresult r;
    if (mode == 0) r = cuCtxCreate(&c, NULL, 0, d);
    else if (mode == 1) { r = cuDevicePrimaryCtxRetain(&c, d); cuCtxSetCurrent(c); }
    else if (mode == 2) { cuDevicePrimaryCtxSetFlags(d, CU_CTX_SCHED_SPIN); r = cuDevicePrimaryCtxRetain(&c, d); cuCtxSetCurrent(c); }
    else r = cuCtxCreate(&c, NULL, CU_CTX_SCHED_BLOCKING_SYNC, d);
    double t2 = now(); CUdeviceptr p; cuMemAlloc(&p, 1 << 20); double t3 = now();
    printf("mode %d: init %.3f ctx %.3f (r=%d) first alloc %.3f\n", mode, t1 - t0, t2 - t1, r, t3 - t2);
    return 0;
}
