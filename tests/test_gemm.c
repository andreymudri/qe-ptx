// Batched int8 tensor-core GEMM vs the verified matvec kernel, token by token, on real weights.
// argv: model kernels.ptx kernels_mma.ptx
#include "../src/cu.h"
#include "../src/ref.h"
#include <math.h>
#include <stdio.h>
#include <stdlib.h>
static char *slurp(const char *p) {
    FILE *f = fopen(p, "rb"); fseek(f, 0, SEEK_END); long n = ftell(f); fseek(f, 0, SEEK_SET);
    char *b = malloc(n + 1); if (fread(b, 1, n, f) != (size_t)n) exit(2); b[n] = 0; fclose(f); return b;
}
static int fails;
static void run(Cu *cu, const char *name, const GTensor *t, int ntok) {
    int rows = (int)t->dims[1], cols = (int)t->dims[0];
    CUdeviceptr w = cu_upload_tensor(t);
    float *x = malloc(sizeof(float) * ntok * cols);
    for (int i = 0; i < ntok * cols; i++) x[i] = (float)rand() / RAND_MAX * 2 - 1;
    CUdeviceptr xd = cu_alloc(sizeof(float) * ntok * cols); cu_h2d(xd, x, sizeof(float) * ntok * cols);
    Q8Buf q = cu_q8_alloc(ntok * cols);
    k_q8_act(cu, ntok, 0, xd, 0, cols, q);
    CUdeviceptr yg = cu_alloc(4 * (size_t)ntok * rows), ym = cu_alloc(4 * (size_t)ntok * rows);
    k_gemm(cu, t->type, w, rows, cols, ntok, q, yg, 0);
    for (int tk = 0; tk < ntok; tk++) k_matvec(cu, t->type, w, rows, cols, q8_at(q, cols, tk), ym + 4 * (size_t)tk * rows, 0);
    CK(cuStreamSynchronize(cu->st));
    float *a = malloc(4 * (size_t)ntok * rows), *b = malloc(4 * (size_t)ntok * rows);
    cu_d2h(a, yg, 4 * (size_t)ntok * rows); cu_d2h(b, ym, 4 * (size_t)ntok * rows);
    double num = 0, den = 0; for (size_t i = 0; i < (size_t)ntok * rows; i++) { double d = a[i] - b[i]; num += d * d; den += (double)b[i] * b[i]; }
    double e = sqrt(num / den);
    CUevent e0, e1; cuEventCreate(&e0, 0); cuEventCreate(&e1, 0); float best = 1e9;
    for (int i = 0; i < 10; i++) {
        cuEventRecord(e0, cu->st); k_gemm(cu, t->type, w, rows, cols, ntok, q, yg, 0); cuEventRecord(e1, cu->st);
        cuEventSynchronize(e1); float ms; cuEventElapsedTime(&ms, e0, e1); if (ms < best) best = ms;
    }
    double tops = 2.0 * rows * cols * ntok / (best * 1e-3) / 1e12;
    int ok = e < 1e-5;
    printf("gemm %s %-9s B=%-2d %6dx%-5d rel.err vs matvec %.1e %s | %7.1f us  %5.1f GB/s  %5.2f TOPS\n", t->type == 12 ? "Q4_K" : "Q6_K",
           name, ntok, rows, cols, e, ok ? "ok" : "FAIL", best * 1e3, t->nbytes / (best * 1e-3) / 1e9, tops);
    fails += !ok;
    cuMemFree(w); cuMemFree(xd); cuMemFree(yg); cuMemFree(ym); cuMemFree(q.q); cuMemFree(q.d); cuMemFree(q.s); free(x); free(a); free(b);
}
int main(int argc, char **argv) {
    GGUF g; if (gguf_open(&g, argv[1])) return 2;
    Qwen3W w; qwen3_bind(&w, &g, 64);
    Cu cu; cu_init(&cu, slurp(argv[2]), slurp(argv[3]));
    int bs[] = {8, 16, 32, 64};
    for (int i = 0; i < 4; i++) {
        run(&cu, "attn_q", w.L[0].q, bs[i]); run(&cu, "attn_v", w.L[0].v, bs[i]); run(&cu, "ffn_up", w.L[0].up, bs[i]);
        run(&cu, "ffn_down", w.L[0].down, bs[i]); run(&cu, "output", w.out, bs[i]);
    }
    printf("%s\n", fails ? "GEMM FAILED" : "ALL GEMM OK");
    return fails != 0;
}
