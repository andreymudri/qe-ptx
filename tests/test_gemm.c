// Batched int8 tensor-core GEMM vs the verified matvec kernel, token by token, on real weights.
// Also: multi-token matvecs must be bit-identical to the single-token matvec, and acc=1 paths.
// argv: model kernels.ptx kernels_mma.ptx kernels_mv.ptx
#include "../src/cu.h"
#include "../src/ref.h"
#include <math.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
static char *slurp(const char *p) {
    FILE *f = fopen(p, "rb"); fseek(f, 0, SEEK_END); long n = ftell(f); fseek(f, 0, SEEK_SET);
    char *b = malloc(n + 1); if (fread(b, 1, n, f) != (size_t)n) exit(2); b[n] = 0; fclose(f); return b;
}
static int fails;
// k_matvec_nt (ntok tokens) vs ntok k_matvec calls: must match bit for bit, with acc=0 and acc=1
static void run_mv(Cu *cu, const char *name, const GTensor *t, int ntok) {
    int rows = (int)t->dims[1], cols = (int)t->dims[0];
    CUdeviceptr w = cu_upload_tensor(t);
    float *x = malloc(sizeof(float) * ntok * cols), *y0 = malloc(4 * (size_t)ntok * rows);
    for (int i = 0; i < ntok * cols; i++) x[i] = (float)rand() / RAND_MAX * 2 - 1;
    for (int i = 0; i < ntok * rows; i++) y0[i] = (float)rand() / RAND_MAX - 0.5f;
    CUdeviceptr xd = cu_alloc(sizeof(float) * ntok * cols); cu_h2d(xd, x, sizeof(float) * ntok * cols);
    Q8Buf q = cu_q8_alloc(ntok * cols);
    k_q8_act(cu, ntok, 0, xd, 0, cols, q);
    CUdeviceptr yn = cu_alloc(4 * (size_t)ntok * rows), ym = cu_alloc(4 * (size_t)ntok * rows);
    float *a = malloc(4 * (size_t)ntok * rows), *b = malloc(4 * (size_t)ntok * rows);
    int ok = 1;
    for (int acc = 0; acc < 2; acc++) {
        cu_h2d(yn, y0, 4 * (size_t)ntok * rows); cu_h2d(ym, y0, 4 * (size_t)ntok * rows);
        k_matvec_nt(cu, t->type, w, rows, cols, ntok, q, yn, acc);
        for (int tk = 0; tk < ntok; tk++) k_matvec(cu, t->type, w, rows, cols, q8_at(q, cols, tk), ym + 4 * (size_t)tk * rows, acc);
        CK(cuStreamSynchronize(cu->st));
        cu_d2h(a, yn, 4 * (size_t)ntok * rows); cu_d2h(b, ym, 4 * (size_t)ntok * rows);
        if (memcmp(a, b, 4 * (size_t)ntok * rows)) ok = 0;
    }
    CUevent e0, e1; cuEventCreate(&e0, 0); cuEventCreate(&e1, 0); float best = 1e9, best1 = 1e9;
    for (int i = 0; i < 10; i++) {
        float ms;
        cuEventRecord(e0, cu->st); k_matvec_nt(cu, t->type, w, rows, cols, ntok, q, yn, 0); cuEventRecord(e1, cu->st);
        cuEventSynchronize(e1); cuEventElapsedTime(&ms, e0, e1); if (ms < best) best = ms;
        cuEventRecord(e0, cu->st); k_matvec(cu, t->type, w, rows, cols, q, ym, 0); cuEventRecord(e1, cu->st);
        cuEventSynchronize(e1); cuEventElapsedTime(&ms, e0, e1); if (ms < best1) best1 = ms;
    }
    printf("mv_nt %s %-9s B=%-2d %6dx%-5d bit-identical to matvec (acc 0,1): %s | %7.1f us (1 token %6.1f us, %5.1f GB/s)\n",
           t->type == 12 ? "Q4_K" : "Q6_K", name, ntok, rows, cols, ok ? "yes ok" : "NO FAIL", best * 1e3, best1 * 1e3, t->nbytes / (best1 * 1e-3) / 1e9);
    fails += !ok;
    cuMemFree(w); cuMemFree(xd); cuMemFree(yn); cuMemFree(ym); cuMemFree(q.q); cuMemFree(q.d); cuMemFree(q.s); free(x); free(y0); free(a); free(b);
}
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
static Q8Buf q8_random(Cu *cu, int n, CUdeviceptr *xd_out) {
    float *x = malloc(sizeof(float) * n);
    for (int i = 0; i < n; i++) x[i] = (float)rand() / RAND_MAX * 2 - 1;
    CUdeviceptr xd = cu_alloc(sizeof(float) * n); cu_h2d(xd, x, sizeof(float) * n); free(x);
    Q8Buf q = cu_q8_alloc(n); k_q8_act(cu, 1, 0, xd, 0, n, q);
    if (xd_out) *xd_out = xd; else cuMemFree(xd);
    return q;
}
static int q8_equal(Q8Buf a, Q8Buf b, int n) {
    uint8_t *ha = malloc(n), *hb = malloc(n); float *fa = malloc(n / 8), *fb = malloc(n / 8);
    int ok = 1;
    cu_d2h(ha, a.q, n); cu_d2h(hb, b.q, n); ok &= !memcmp(ha, hb, n);
    cu_d2h(fa, a.d, n / 8); cu_d2h(fb, b.d, n / 8); ok &= !memcmp(fa, fb, n / 8);
    cu_d2h(fa, a.s, n / 8); cu_d2h(fb, b.s, n / 8); ok &= !memcmp(fa, fb, n / 8);
    free(ha); free(hb); free(fa); free(fb); return ok;
}
// fused ffn_gu (gate/up matvecs + silu*up + q8) vs k_matvec x2 + k_q8_act: q, d and s bit for bit
static void run_gu(Cu *cu, const LayerW *L) {
    int F = (int)L->gate->dims[1], D = (int)L->gate->dims[0];
    CUdeviceptr wg = cu_upload_tensor(L->gate), wu = cu_upload_tensor(L->up);
    Q8Buf x = q8_random(cu, D, NULL), h0 = cu_q8_alloc(F), h1 = cu_q8_alloc(F);
    CUdeviceptr yg = cu_alloc(4 * (size_t)F), yu = cu_alloc(4 * (size_t)F);
    k_matvec(cu, L->gate->type, wg, F, D, x, yg, 0); k_matvec(cu, L->up->type, wu, F, D, x, yu, 0);
    k_q8_act(cu, 1, 1, yg, yu, F, h0);
    k_ffn_gu(cu, wg, wu, F, D, x, h1);
    CK(cuStreamSynchronize(cu->st));
    int ok = q8_equal(h0, h1, F);
    printf("ffn_gu %6dx%-5d bit-identical to 2x matvec + q8_act: %s\n", F, D, ok ? "yes ok" : "NO FAIL");
    fails += !ok;
}
// matvec3 (q, k, v in one launch) vs three k_matvec calls
static void run_qkv(Cu *cu, const LayerW *L) {
    const GTensor *t[3] = {L->q, L->k, L->v};
    int D = (int)L->q->dims[0], ok = 1;
    Q8Buf x = q8_random(cu, D, NULL);
    CUdeviceptr w[3], y0[3], y1[3];
    for (int i = 0; i < 3; i++) {
        int r = (int)t[i]->dims[1];
        w[i] = cu_upload_tensor(t[i]); y0[i] = cu_alloc(4 * (size_t)r); y1[i] = cu_alloc(4 * (size_t)r);
        k_matvec(cu, t[i]->type, w[i], r, D, x, y0[i], 0);
    }
    k_matvec3(cu, t[2]->type, w[0], y1[0], (int)t[0]->dims[1], w[1], y1[1], (int)t[1]->dims[1], w[2], y1[2], (int)t[2]->dims[1], D, x);
    CK(cuStreamSynchronize(cu->st));
    for (int i = 0; i < 3; i++) {
        size_t n = 4 * (size_t)t[i]->dims[1]; float *a = malloc(n), *b = malloc(n);
        cu_d2h(a, y0[i], n); cu_d2h(b, y1[i], n); ok &= !memcmp(a, b, n); free(a); free(b);
    }
    printf("matvec3 q/k/v (v %s) bit-identical to 3x matvec: %s\n", t[2]->type == 12 ? "Q4_K" : "Q6_K", ok ? "yes ok" : "NO FAIL");
    fails += !ok;
}
// rmsnorm_q8 vs a host emulation of its exact float sequence (fma chain per thread, butterfly sums,
// div.rn / sqrt.rn / rcp.rn, round-to-nearest-even): every byte and scale must match
#pragma GCC push_options
#pragma GCC optimize("fp-contract=off")
static float bfly_sum(float *v) {   // 32 lanes, partner add own + other (commutative: all lanes end equal)
    for (int k = 16; k; k >>= 1) { float t[32]; for (int l = 0; l < 32; l++) t[l] = v[l] + v[l ^ k]; memcpy(v, t, sizeof t); }
    return v[0];
}
static void rms_host(const float *x, const float *w, int n, float eps, int8_t *q, float *d, float *s) {
    float ws[32];
    for (int wp = 0; wp < 32; wp++) {
        float v[32];
        for (int l = 0; l < 32; l++) { int t = wp * 32 + l; float a = 0; for (int i = t; i < n; i += 1024) a = fmaf(x[i], x[i], a); v[l] = a; }
        ws[wp] = bfly_sum(v);
    }
    float m = bfly_sum(ws); m = m / (float)n; m = m + eps; m = sqrtf(m); float k = 1.0f / m;
    for (int b = 0; b < n / 32; b++) {
        float v[32], amax = 0; int sum = 0;
        for (int l = 0; l < 32; l++) { float t = x[b * 32 + l] * k; v[l] = t * w[b * 32 + l]; if (fabsf(v[l]) > amax) amax = fabsf(v[l]); }
        float dd = amax / 127.0f, inv = amax > 0 ? 127.0f / amax : 0;
        for (int l = 0; l < 32; l++) { int qi = (int)rintf(v[l] * inv); q[b * 32 + l] = (int8_t)qi; sum += qi; }
        d[b] = dd; s[b] = (float)sum * dd;
    }
}
#pragma GCC pop_options
static void run_rms(Cu *cu, const GTensor *nw, float eps) {
    int n = (int)nw->dims[0], B = 3, ok = 1;
    float *x = malloc(sizeof(float) * n * B);
    for (int i = 0; i < n * B; i++) x[i] = ((float)rand() / RAND_MAX * 2 - 1) * (i % 97 == 0 ? 20.0f : 1.0f);
    CUdeviceptr xd = cu_alloc(sizeof(float) * n * B), wd = cu_upload_tensor(nw);
    cu_h2d(xd, x, sizeof(float) * n * B);
    Q8Buf q = cu_q8_alloc(n * B);
    k_rmsnorm_q8(cu, B, xd, wd, n, eps, q); CK(cuStreamSynchronize(cu->st));
    int8_t *hq = malloc(n * B), *rq = malloc(n); float *hd = malloc(n / 8 * B), *hs = malloc(n / 8 * B), *rd = malloc(n / 8), *rs = malloc(n / 8);
    cu_d2h(hq, q.q, n * B); cu_d2h(hd, q.d, n / 8 * B); cu_d2h(hs, q.s, n / 8 * B);
    for (int b = 0; b < B; b++) {
        rms_host(x + (size_t)b * n, (const float *)nw->data, n, eps, rq, rd, rs);
        ok &= !memcmp(rq, hq + (size_t)b * n, n) && !memcmp(rd, hd + (size_t)b * n / 32, n / 8) && !memcmp(rs, hs + (size_t)b * n / 32, n / 8);
    }
    printf("rmsnorm_q8 n=%d B=%d bit-identical to host emulation: %s\n", n, B, ok ? "yes ok" : "NO FAIL");
    fails += !ok;
}
int main(int argc, char **argv) {
    GGUF g; if (gguf_open(&g, argv[1])) return 2;
    Qwen3W w; qwen3_bind(&w, &g, 64);
    Cu cu; cu_init(&cu, slurp(argv[2]), slurp(argv[3]), slurp(argv[4]));
    int l4 = 0; while (l4 < w.c.n_layer && w.L[l4].down->type != 12) l4++;   // a layer whose ffn_down is Q4_K
    run_rms(&cu, w.L[0].attn_norm, w.c.eps);
    run_gu(&cu, &w.L[0]);
    int l6 = 0; while (l6 < w.c.n_layer && w.L[l6].v->type != 14) l6++;   // a layer whose attn_v is Q6_K
    int lv4 = 0; while (lv4 < w.c.n_layer && w.L[lv4].v->type != 12) lv4++;
    if (l6 < w.c.n_layer) run_qkv(&cu, &w.L[l6]);
    if (lv4 < w.c.n_layer) run_qkv(&cu, &w.L[lv4]);
    int ms[] = {1, 2, 4, 8, 16, 64};
    for (int i = 0; i < 6; i++) {
        run_mv(&cu, "attn_q", w.L[0].q, ms[i]); run_mv(&cu, "attn_v", w.L[0].v, ms[i]); run_mv(&cu, "ffn_up", w.L[0].up, ms[i]);
        run_mv(&cu, "ffn_down", w.L[0].down, ms[i]); run_mv(&cu, "down_q4k", w.L[l4].down, ms[i]);
    }
    run_mv(&cu, "output", w.out, 1); run_mv(&cu, "output", w.out, 8);
    int bs[] = {8, 16, 32, 64};
    for (int i = 0; i < 4; i++) {
        run(&cu, "attn_q", w.L[0].q, bs[i]); run(&cu, "attn_v", w.L[0].v, bs[i]); run(&cu, "ffn_up", w.L[0].up, bs[i]);
        run(&cu, "ffn_down", w.L[0].down, bs[i]); run(&cu, "down_q4k", w.L[l4].down, bs[i]); run(&cu, "output", w.out, bs[i]);
    }
    printf("%s\n", fails ? "GEMM FAILED" : "ALL GEMM OK");
    return fails != 0;
}
