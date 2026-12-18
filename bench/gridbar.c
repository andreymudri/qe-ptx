// Graph launch gap vs software grid barrier (docs/REPORT.md, known limitations). Build: ptxas -arch=sm_75 gridbar.ptx -o gb.cubin; gcc -I/opt/cuda/include gridbar.c -lcuda
#include <cuda.h>
#include <stdio.h>
#include <stdlib.h>
#define CK(x) do { CUresult r_ = (x); if (r_) { printf("err %d line %d\n", r_, __LINE__); exit(1); } } while (0)
int main(void) {
    CUdevice d; CUcontext c; CUmodule m; CUfunction fe, fb; CUstream s;
    CK(cuInit(0)); CK(cuDeviceGet(&d, 0)); CK(cuCtxCreate(&c, NULL, 0, d)); CK(cuModuleLoad(&m, "gb.cubin"));
    CK(cuModuleGetFunction(&fe, m, "empty")); CK(cuModuleGetFunction(&fb, m, "gbar")); CK(cuStreamCreate(&s, 0));
    CUdeviceptr cnt; CK(cuMemAlloc(&cnt, 8)); CK(cuMemsetD8(cnt, 0, 8));
    CUevent e0, e1; cuEventCreate(&e0, 0); cuEventCreate(&e1, 0);
    // graph of 200 empty launches (128 CTAs x 128 threads)
    CUgraph g; CUgraphExec ge;
    CK(cuStreamBeginCapture(s, CU_STREAM_CAPTURE_MODE_GLOBAL));
    for (int i = 0; i < 200; i++) CK(cuLaunchKernel(fe, 128, 1, 1, 128, 1, 1, 0, s, NULL, NULL));
    CK(cuStreamEndCapture(s, &g)); CK(cuGraphInstantiate(&ge, g, 0));
    float best = 1e9, ms;
    for (int r = 0; r < 20; r++) { cuEventRecord(e0, s); cuGraphLaunch(ge, s); cuEventRecord(e1, s); cuEventSynchronize(e1); cuEventElapsedTime(&ms, e0, e1); if (ms < best) best = ms; }
    printf("graph: %.2f us per empty launch\n", best * 1e3 / 200);
    for (int ctas = 34; ctas <= 272; ctas *= 2) {
        unsigned n = 1000; void *a[] = {&cnt, &n}; best = 1e9;
        for (int r = 0; r < 5; r++) { cuEventRecord(e0, s); CK(cuLaunchKernel(fb, ctas, 1, 1, 128, 1, 1, 0, s, a, NULL)); cuEventRecord(e1, s); CK(cuEventSynchronize(e1)); cuEventElapsedTime(&ms, e0, e1); if (ms < best) best = ms; }
        printf("grid barrier, %3d CTAs: %.2f us per barrier\n", ctas, best * 1e3 / n);
    }
    return 0;
}
