// Hardware ceiling probes for the roofline proofs. Driver API only, kernels are hand-written PTX.
// Usage: probe <bench_dir> [model_path|""] [hold_seconds] [imma_hold_seconds]
// Prints one JSON object to stdout.
#define _GNU_SOURCE
#include <cuda.h>
#include <fcntl.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <time.h>
#include <unistd.h>

#define CK(x) do { CUresult e_ = (x); if (e_ != CUDA_SUCCESS) { const char *s_; cuGetErrorString(e_, &s_); \
    fprintf(stderr, "%s:%d %s -> %s\n", __FILE__, __LINE__, #x, s_); exit(1); } } while (0)

static double now(void) { struct timespec t; clock_gettime(CLOCK_MONOTONIC, &t); return t.tv_sec + t.tv_nsec * 1e-9; }

static char *slurp(const char *path) {
    FILE *f = fopen(path, "rb"); if (!f) { perror(path); exit(1); }
    fseek(f, 0, SEEK_END); long n = ftell(f); fseek(f, 0, SEEK_SET);
    char *b = malloc(n + 1); if (fread(b, 1, n, f) != (size_t)n) exit(1); b[n] = 0; fclose(f); return b;
}

static CUmodule load(const char *dir, const char *file) {
    char path[4096]; snprintf(path, sizeof path, "%s/%s", dir, file);
    char *src = slurp(path); char log[8192] = {0};
    CUjit_option o[] = {CU_JIT_ERROR_LOG_BUFFER, CU_JIT_ERROR_LOG_BUFFER_SIZE_BYTES};
    void *v[] = {log, (void *)(size_t)sizeof log};
    CUmodule m; CUresult r = cuModuleLoadDataEx(&m, src, 2, o, v);
    if (r != CUDA_SUCCESS) { fprintf(stderr, "PTX load %s failed:\n%s\n", file, log); exit(1); }
    free(src); return m;
}

static int cmpd(const void *a, const void *b) { double x = *(double *)a, y = *(double *)b; return x < y ? -1 : x > y; }

int main(int argc, char **argv) {
    const char *dir = argc > 1 ? argv[1] : "bench";
    const char *model = argc > 2 ? argv[2] : NULL;
    double hold = argc > 3 ? atof(argv[3]) : 0, ihold = argc > 4 ? atof(argv[4]) : 0;
    if (model && !*model) model = NULL;
    CK(cuInit(0)); CUdevice dev; CK(cuDeviceGet(&dev, 0)); CUcontext ctx; CK(cuCtxCreate(&ctx, NULL, 0, dev));
    char name[256]; cuDeviceGetName(name, sizeof name, dev);
    int sms, clk, memclk, busw, l2;
    cuDeviceGetAttribute(&sms, CU_DEVICE_ATTRIBUTE_MULTIPROCESSOR_COUNT, dev);
    cuDeviceGetAttribute(&clk, CU_DEVICE_ATTRIBUTE_CLOCK_RATE, dev);
    cuDeviceGetAttribute(&memclk, CU_DEVICE_ATTRIBUTE_MEMORY_CLOCK_RATE, dev);
    cuDeviceGetAttribute(&busw, CU_DEVICE_ATTRIBUTE_GLOBAL_MEMORY_BUS_WIDTH, dev);
    cuDeviceGetAttribute(&l2, CU_DEVICE_ATTRIBUTE_L2_CACHE_SIZE, dev);
    CUmodule mbw = load(dir, "probe_bw.ptx"), mmma = load(dir, "probe_mma.ptx");
    CUfunction fbw, fmma, ffma, fimma, fi4, fb1;
    CK(cuModuleGetFunction(&fbw, mbw, "bw_read"));
    CK(cuModuleGetFunction(&fmma, mmma, "mma_peak"));
    CK(cuModuleGetFunction(&ffma, mmma, "fma_peak"));
    CK(cuModuleGetFunction(&fimma, mmma, "imma_peak"));
    CK(cuModuleGetFunction(&fi4, mmma, "i4mma_peak"));
    CK(cuModuleGetFunction(&fb1, mmma, "b1mma_peak"));

    // ---- bandwidth: 1 GiB buffer, far larger than the 4 MiB L2
    size_t bytes = 1ull << 30, nvec = bytes / 16;
    CUdeviceptr src, out; CK(cuMemAlloc(&src, bytes)); CK(cuMemsetD32(src, 0x01234567, bytes / 4));
    unsigned grid = sms * 16, block = 256;  // tuned below
    CK(cuMemAlloc(&out, (size_t)sms * 64 * 1024 * 4));
    CUevent e0, e1; CK(cuEventCreate(&e0, 0)); CK(cuEventCreate(&e1, 0));
    double best_bw = 0, best_cfg_grid = 0; double runs[20];
    unsigned grids[] = {sms * 4, sms * 8, sms * 16, sms * 32, sms * 64};
    for (int g = 0; g < 5; g++) {
        void *args[] = {&src, &nvec, &out};
        CK(cuLaunchKernel(fbw, grids[g], 1, 1, block, 1, 1, 0, 0, args, 0)); // warm-up
        double best = 0;
        for (int i = 0; i < 5; i++) {
            CK(cuEventRecord(e0, 0)); CK(cuLaunchKernel(fbw, grids[g], 1, 1, block, 1, 1, 0, 0, args, 0));
            CK(cuEventRecord(e1, 0)); CK(cuEventSynchronize(e1)); float ms; CK(cuEventElapsedTime(&ms, e0, e1));
            double gbs = bytes / (ms * 1e-3) / 1e9; if (gbs > best) best = gbs;
        }
        if (best > best_bw) { best_bw = best; best_cfg_grid = grids[g]; grid = grids[g]; }
    }
    void *bargs[] = {&src, &nvec, &out};
    for (int i = 0; i < 20; i++) {
        CK(cuEventRecord(e0, 0)); CK(cuLaunchKernel(fbw, grid, 1, 1, block, 1, 1, 0, 0, bargs, 0));
        CK(cuEventRecord(e1, 0)); CK(cuEventSynchronize(e1)); float ms; CK(cuEventElapsedTime(&ms, e0, e1));
        runs[i] = bytes / (ms * 1e-3) / 1e9;
    }
    qsort(runs, 20, sizeof(double), cmpd);
    double bw_best = runs[19] > best_bw ? runs[19] : best_bw, bw_med = (runs[9] + runs[10]) / 2;
    // optional hold: keep streaming for `hold` seconds so an external sampler can read busy power
    if (hold > 0) { double t0 = now(); while (now() - t0 < hold) { CK(cuLaunchKernel(fbw, grid, 1, 1, block, 1, 1, 0, 0, bargs, 0)); CK(cuCtxSynchronize()); } }

    // ---- tensor-core peak
    unsigned iters = 20000; double mma_best = 0, fma_best = 0, imma_best = 0, i4_best = 0, b1_best = 0;
    for (int rep = 0; rep < 5; rep++) {
        void *a[] = {&iters, &out}; unsigned g = sms * 8, b = 256;
        CK(cuEventRecord(e0, 0)); CK(cuLaunchKernel(fmma, g, 1, 1, b, 1, 1, 0, 0, a, 0));
        CK(cuEventRecord(e1, 0)); CK(cuEventSynchronize(e1)); float ms; CK(cuEventElapsedTime(&ms, e0, e1));
        double flops = (double)g * (b / 32) * iters * 8 * 2048.0;
        double t = flops / (ms * 1e-3) / 1e12; if (t > mma_best) mma_best = t;
        CK(cuEventRecord(e0, 0)); CK(cuLaunchKernel(ffma, g, 1, 1, b, 1, 1, 0, 0, a, 0));
        CK(cuEventRecord(e1, 0)); CK(cuEventSynchronize(e1)); CK(cuEventElapsedTime(&ms, e0, e1));
        flops = (double)g * b * iters * 32 * 2.0;
        t = flops / (ms * 1e-3) / 1e12; if (t > fma_best) fma_best = t;
        CK(cuEventRecord(e0, 0)); CK(cuLaunchKernel(fimma, g, 1, 1, b, 1, 1, 0, 0, a, 0));
        CK(cuEventRecord(e1, 0)); CK(cuEventSynchronize(e1)); CK(cuEventElapsedTime(&ms, e0, e1));
        flops = (double)g * (b / 32) * iters * 8 * 2048.0;
        t = flops / (ms * 1e-3) / 1e12; if (t > imma_best) imma_best = t;
        CK(cuEventRecord(e0, 0)); CK(cuLaunchKernel(fi4, g, 1, 1, b, 1, 1, 0, 0, a, 0));
        CK(cuEventRecord(e1, 0)); CK(cuEventSynchronize(e1)); CK(cuEventElapsedTime(&ms, e0, e1));
        flops = (double)g * (b / 32) * iters * 8 * 4096.0;
        t = flops / (ms * 1e-3) / 1e12; if (t > i4_best) i4_best = t;
        CK(cuEventRecord(e0, 0)); CK(cuLaunchKernel(fb1, g, 1, 1, b, 1, 1, 0, 0, a, 0));
        CK(cuEventRecord(e1, 0)); CK(cuEventSynchronize(e1)); CK(cuEventElapsedTime(&ms, e0, e1));
        flops = (double)g * (b / 32) * iters * 8 * 16384.0;
        t = flops / (ms * 1e-3) / 1e12; if (t > b1_best) b1_best = t;
    }

    // optional imma hold: sustained int8 tensor-core load for `ihold` seconds (external power sampler),
    // reporting the throughput actually sustained during the window (clocks may drop at the power cap)
    double ihold_tops = 0;
    if (ihold > 0) {
        unsigned g = sms * 8, b = 256; void *a[] = {&iters, &out}; long n = 0; double t0 = now();
        while (now() - t0 < ihold) { CK(cuLaunchKernel(fimma, g, 1, 1, b, 1, 1, 0, 0, a, 0)); CK(cuCtxSynchronize()); n++; }
        ihold_tops = (double)n * g * (b / 32) * iters * 8 * 2048.0 / (now() - t0) / 1e12;
    }

    // ---- PCIe host->device, pinned 256 MiB
    size_t pb = 256ull << 20; void *h; CK(cuMemAllocHost(&h, pb)); memset(h, 1, pb);
    double pcie_best = 0;
    for (int i = 0; i < 5; i++) {
        CK(cuEventRecord(e0, 0)); CK(cuMemcpyHtoD(src, h, pb)); CK(cuEventRecord(e1, 0)); CK(cuEventSynchronize(e1));
        float ms; CK(cuEventElapsedTime(&ms, e0, e1)); double g = pb / (ms * 1e-3) / 1e9; if (g > pcie_best) pcie_best = g;
    }

    // ---- model file read (page cache state as found; reported, not controlled)
    double file_gbs = 0; long long file_bytes = 0;
    if (model) {
        int fd = open(model, O_RDONLY); if (fd < 0) { perror(model); exit(1); }
        double t0 = now(); ssize_t n;
        while ((n = read(fd, h, pb)) > 0) file_bytes += n;
        file_gbs = file_bytes / (now() - t0) / 1e9; close(fd);
    }

    printf("{\"device\":\"%s\",\"sms\":%d,\"core_clock_khz\":%d,\"mem_clock_khz\":%d,\"bus_bits\":%d,\"l2_bytes\":%d,"
           "\"spec_bw_gbs\":%.1f,\"bw_best_gbs\":%.1f,\"bw_median_gbs\":%.1f,\"bw_grid\":%.0f,"
           "\"mma_f16_f32acc_tflops\":%.2f,\"imma_s8_tops\":%.2f,\"imma_s4_tops\":%.2f,\"bmma_b1_tops\":%.2f,\"fp32_fma_tflops\":%.2f,\"pcie_h2d_gbs\":%.2f,"
           "\"model_file_bytes\":%lld,\"model_read_gbs\":%.2f,\"imma_hold_tops\":%.2f}\n",
           name, sms, clk, memclk, busw, l2, 2.0 * memclk * 1e3 * busw / 8 / 1e9, bw_best, bw_med, best_cfg_grid,
           mma_best, imma_best, i4_best, b1_best, fma_best, pcie_best, file_bytes, file_gbs, ihold_tops);
    return 0;
}
