// Batched int8 tensor-core GEMM vs the ordered matvec (checked against the CPU reference in test_kernels), token by
// token, on real weights: every output must match bit for bit, with acc=0 and acc=1. Also: multi-token matvecs must be
// bit-identical to the single-token matvec.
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
static Cu g_cu;
// k_matvec_nt (ntok tokens) vs ntok k_matvec calls: must match bit for bit, with acc=0 and acc=1
static void run_mv(Cu *cu, const char *name, const GTensor *t, int ntok) {
    int rows = (int)t->dims[1], cols = (int)t->dims[0];
    CUdeviceptr w = cu_upload_weight(t);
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
    size_t ny = (size_t)ntok * rows;
    CUdeviceptr w = cu_upload_weight(t);
    float *x = malloc(sizeof(float) * ntok * cols), *y0 = malloc(4 * ny);
    for (int i = 0; i < ntok * cols; i++) x[i] = (float)rand() / RAND_MAX * 2 - 1;
    for (size_t i = 0; i < ny; i++) y0[i] = (float)rand() / RAND_MAX - 0.5f;
    CUdeviceptr xd = cu_alloc(sizeof(float) * ntok * cols); cu_h2d(xd, x, sizeof(float) * ntok * cols);
    Q8Buf q = cu_q8_alloc(ntok * cols);
    k_q8_act(cu, ntok, 0, xd, 0, cols, q);
    CUdeviceptr yg = cu_alloc(4 * ny), ym = cu_alloc(4 * ny);
    float *a = malloc(4 * ny), *b = malloc(4 * ny);
    int ok = 1;
    for (int acc = 0; acc < 2; acc++) {
        cu_h2d(yg, y0, 4 * ny); cu_h2d(ym, y0, 4 * ny);
        k_gemm(cu, t->type, w, rows, cols, ntok, q, yg, acc);
        for (int tk = 0; tk < ntok; tk++) k_matvec(cu, t->type, w, rows, cols, q8_at(q, cols, tk), ym + 4 * (size_t)tk * rows, acc);
        CK(cuStreamSynchronize(cu->st));
        cu_d2h(a, yg, 4 * ny); cu_d2h(b, ym, 4 * ny);
        if (memcmp(a, b, 4 * ny)) ok = 0;
    }
    CUevent e0, e1; cuEventCreate(&e0, 0); cuEventCreate(&e1, 0); float best = 1e9;
    for (int i = 0; i < 10; i++) {
        cuEventRecord(e0, cu->st); k_gemm(cu, t->type, w, rows, cols, ntok, q, yg, 0); cuEventRecord(e1, cu->st);
        cuEventSynchronize(e1); float ms; cuEventElapsedTime(&ms, e0, e1); if (ms < best) best = ms;
    }
    double tops = 2.0 * rows * cols * ntok / (best * 1e-3) / 1e12;
    printf("gemm %s %-9s B=%-2d %6dx%-5d split %d bit-identical to matvec (acc 0,1): %s | %7.1f us  %5.1f GB/s  %5.2f TOPS\n",
           t->type == 12 ? "Q4_K" : "Q6_K", name, ntok, rows, cols, split_for(rows, cols / 256), ok ? "yes ok" : "NO FAIL",
           best * 1e3, t->nbytes / (best * 1e-3) / 1e9, tops);
    fails += !ok;
    cuMemFree(w); cuMemFree(xd); cuMemFree(yg); cuMemFree(ym); cuMemFree(q.q); cuMemFree(q.d); cuMemFree(q.s); free(x); free(y0); free(a); free(b);
}
static const GTensor *g_nw; static float g_eps;   // the norm weight and eps the fused-norm launches are tested with
// f32 activations with a few large outliers (like the residual stream), and their rmsnorm_q8 through k_rmsnorm_q8
static CUdeviceptr x_random(int ntok, int n, Q8Buf *q, CUdeviceptr *nw) {
    float *x = malloc(sizeof(float) * ntok * n);
    for (int i = 0; i < ntok * n; i++) x[i] = ((float)rand() / RAND_MAX * 2 - 1) * (i % 97 == 0 ? 20.0f : 1.0f);
    CUdeviceptr xd = cu_alloc(sizeof(float) * ntok * n); cu_h2d(xd, x, sizeof(float) * ntok * n); free(x);
    *nw = cu_upload_tensor(g_nw); *q = cu_q8_alloc(ntok * n);
    k_rmsnorm_q8(&g_cu, ntok, xd, *nw, n, g_eps, *q);
    return xd;
}
// k_matvec_multi (n matrices, one launch; at ntok = 1 also k_matvec_multi_norm, rmsnorm inside the launch) vs
// k_rmsnorm_q8 + separate k_matvec_nt calls: bit for bit
static void run_multi(Cu *cu, int n, const GTensor *const *t, int ntok) {
    int cols = (int)t[0]->dims[0], ok = 1, rows[3], ty[3]; CUdeviceptr w[3], y0[3], y1[3], nw; Q8Buf q;
    CUdeviceptr xd = x_random(ntok, cols, &q, &nw);
    for (int g = 0; g < n; g++) {
        rows[g] = (int)t[g]->dims[1]; ty[g] = t[g]->type; w[g] = cu_upload_weight(t[g]);
        y0[g] = cu_alloc(4 * (size_t)ntok * rows[g]); y1[g] = cu_alloc(4 * (size_t)ntok * rows[g]);
        k_matvec_nt(cu, t[g]->type, w[g], rows[g], cols, ntok, q, y0[g], 0);
    }
    for (int norm = 0; norm <= (ntok == 1); norm++) {
        for (int g = 0; g < n; g++) CK(cuMemsetD8(y1[g], 0xA5, 4 * (size_t)ntok * rows[g]));
        if (norm) k_matvec_multi_norm(cu, n, cols, xd, nw, g_eps, ty, w, rows, y1);
        else k_matvec_multi(cu, n, ntok, cols, q, ty, w, rows, y1);
        CK(cuStreamSynchronize(cu->st));
        int okn = 1;
        for (int g = 0; g < n; g++) {
            size_t m = 4 * (size_t)ntok * rows[g]; float *a = malloc(m), *b = malloc(m);
            cu_d2h(a, y0[g], m); cu_d2h(b, y1[g], m); okn &= !memcmp(a, b, m); free(a); free(b);
        }
        printf("matvec_multi%s n=%d B=%d types %d/%d/%d bit-identical to rmsnorm_q8 + %d matvecs: %s\n", norm ? " (rmsnorm inside)" : "",
               n, ntok, t[0]->type, t[1]->type, n > 2 ? t[2]->type : 0, n, okn ? "yes ok" : "NO FAIL");
        ok &= okn;
    }
    for (int g = 0; g < n; g++) { cuMemFree(w[g]); cuMemFree(y0[g]); cuMemFree(y1[g]); }
    fails += !ok;
    cuMemFree(xd); cuMemFree(nw); cuMemFree(q.q); cuMemFree(q.d); cuMemFree(q.s);
}
// k_ffn_gu (gate, up, silu*up, q8 in one launch) vs two k_matvec_nt + k_q8_act op 1, on rmsnorm_q8 activations
static void run_gu(Cu *cu, const GTensor *g, const GTensor *u, int ntok) {
    int F = (int)g->dims[1], D = (int)g->dims[0], ok = 1; CUdeviceptr nw; Q8Buf q;
    CUdeviceptr xd = x_random(ntok, D, &q, &nw);
    Q8Buf h0 = cu_q8_alloc(ntok * F), h1 = cu_q8_alloc(ntok * F);
    CUdeviceptr wg = cu_upload_weight(g), wu = cu_upload_weight(u), yg = cu_alloc(4 * (size_t)ntok * F), yu = cu_alloc(4 * (size_t)ntok * F);
    k_matvec_nt(cu, g->type, wg, F, D, ntok, q, yg, 0); k_matvec_nt(cu, u->type, wu, F, D, ntok, q, yu, 0);
    k_q8_act(cu, ntok, 1, yg, yu, F, h0);
    k_ffn_gu(cu, ntok, wg, wu, F, D, q, h1);
    CK(cuStreamSynchronize(cu->st));
    size_t n = (size_t)ntok * F; uint8_t *a = malloc(n), *b = malloc(n);
    cu_d2h(a, h0.q, n); cu_d2h(b, h1.q, n); ok &= !memcmp(a, b, n);
    cu_d2h(a, h0.d, n / 8); cu_d2h(b, h1.d, n / 8); ok &= !memcmp(a, b, n / 8);
    cu_d2h(a, h0.s, n / 8); cu_d2h(b, h1.s, n / 8); ok &= !memcmp(a, b, n / 8);
    printf("ffn_gu B=%d %dx%d bit-identical to 2x matvec + q8_act: %s\n", ntok, F, D, ok ? "yes ok" : "NO FAIL");
    fails += !ok;
    if (ntok == 1) {   // k_ffn_gu_norm (rmsnorm inside the launch) == k_rmsnorm_q8 + k_ffn_gu
        Q8Buf h2 = cu_q8_alloc(F); int ok2 = 1;
        CK(cuMemsetD8(h2.q, 0xAB, F)); k_ffn_gu_norm(cu, wg, wu, F, D, xd, nw, g_eps, h2); CK(cuStreamSynchronize(cu->st));
        cu_d2h(a, h1.q, F); cu_d2h(b, h2.q, F); ok2 &= !memcmp(a, b, F);
        cu_d2h(a, h1.d, F / 8); cu_d2h(b, h2.d, F / 8); ok2 &= !memcmp(a, b, F / 8);
        cu_d2h(a, h1.s, F / 8); cu_d2h(b, h2.s, F / 8); ok2 &= !memcmp(a, b, F / 8);
        printf("ffn_gu_norm %dx%d bit-identical to rmsnorm_q8 + ffn_gu: %s\n", F, D, ok2 ? "yes ok" : "NO FAIL");
        fails += !ok2;
        cuMemFree(h2.q); cuMemFree(h2.d); cuMemFree(h2.s);
    }
    free(a); free(b);
    cuMemFree(xd); cuMemFree(nw); cuMemFree(wg); cuMemFree(wu); cuMemFree(yg); cuMemFree(yu);
    Q8Buf all[3] = {q, h0, h1}; for (int i = 0; i < 3; i++) { cuMemFree(all[i].q); cuMemFree(all[i].d); cuMemFree(all[i].s); }
}
// k_gemm_gu (gate + up + silu*up + q8 in one GEMM launch) vs k_gemm gate, k_gemm up and k_q8_act op 1: every byte
static void run_gemm_gu(Cu *cu, const GTensor *g, const GTensor *u, int ntok) {
    int F = (int)g->dims[1], D = (int)g->dims[0], ok = 1; CUdeviceptr nw; Q8Buf q;
    CUdeviceptr xd = x_random(ntok, D, &q, &nw);
    Q8Buf h0 = cu_q8_alloc(ntok * F), h1 = cu_q8_alloc(ntok * F);
    CUdeviceptr wg = cu_upload_weight(g), wu = cu_upload_weight(u), yg = cu_alloc(4 * (size_t)ntok * F), yu = cu_alloc(4 * (size_t)ntok * F);
    CUevent e0, e1; cuEventCreate(&e0, 0); cuEventCreate(&e1, 0); float t0 = 1e9, t1 = 1e9, ms;
    for (int i = 0; i < 10; i++) {
        cuEventRecord(e0, cu->st);
        k_gemm(cu, g->type, wg, F, D, ntok, q, yg, 0); k_gemm(cu, u->type, wu, F, D, ntok, q, yu, 0); k_q8_act(cu, ntok, 1, yg, yu, F, h0);
        cuEventRecord(e1, cu->st); cuEventSynchronize(e1); cuEventElapsedTime(&ms, e0, e1); if (ms < t0) t0 = ms;
        cuEventRecord(e0, cu->st); k_gemm_gu(cu, wg, wu, F, D, ntok, q, h1);
        cuEventRecord(e1, cu->st); cuEventSynchronize(e1); cuEventElapsedTime(&ms, e0, e1); if (ms < t1) t1 = ms;
    }
    size_t n = (size_t)ntok * F; uint8_t *a = malloc(n), *b = malloc(n);
    cu_d2h(a, h0.q, n); cu_d2h(b, h1.q, n); ok &= !memcmp(a, b, n);
    cu_d2h(a, h0.d, n / 8); cu_d2h(b, h1.d, n / 8); ok &= !memcmp(a, b, n / 8);
    cu_d2h(a, h0.s, n / 8); cu_d2h(b, h1.s, n / 8); ok &= !memcmp(a, b, n / 8);
    printf("gemm_gu B=%-2d %dx%d bit-identical to 2x gemm + q8_act: %s | %6.1f us vs %6.1f us\n", ntok, F, D, ok ? "yes ok" : "NO FAIL", t1 * 1e3, t0 * 1e3);
    fails += !ok;
    free(a); free(b);
    cuMemFree(xd); cuMemFree(nw); cuMemFree(wg); cuMemFree(wu); cuMemFree(yg); cuMemFree(yu);
    Q8Buf all[3] = {q, h0, h1}; for (int i = 0; i < 3; i++) { cuMemFree(all[i].q); cuMemFree(all[i].d); cuMemFree(all[i].s); }
}
// the engine's bulk upload (pread chunks + GPU repack_q{4,6}k_il) vs the host repack of cu_upload_weight: every byte
static void run_upload(Cu *cu, const GGUF *g, const GTensor *const *t, int n) {
    UpJob jobs[8]; CUdeviceptr ref[8];
    for (int i = 0; i < n; i++) { jobs[i] = (UpJob){t[i], cu_alloc(t[i]->nbytes)}; ref[i] = cu_upload_weight(t[i]); }
    for (int threads = 1; threads <= 2; threads++) {
        for (int i = 0; i < n; i++) CK(cuMemsetD8(jobs[i].dst, 0xA5, t[i]->nbytes));
        CK(cuCtxSynchronize());   // the memset runs on the legacy stream, unordered with the upload's non-blocking streams
        cu_upload_all(cu, g->fd, g->base, jobs, n, threads);
        int ok = 1;
        for (int i = 0; i < n; i++) {
            uint8_t *a = malloc(t[i]->nbytes), *b = malloc(t[i]->nbytes);
            cu_d2h(a, jobs[i].dst, t[i]->nbytes); cu_d2h(b, ref[i], t[i]->nbytes);
            ok &= !memcmp(a, b, t[i]->nbytes); free(a); free(b);
        }
        printf("bulk upload (GPU repack, %d thread%s) == host repack, %d tensors: %s\n", threads, threads > 1 ? "s" : "", n, ok ? "yes ok" : "NO FAIL");
        fails += !ok;
    }
    for (int i = 0; i < n; i++) { cuMemFree(jobs[i].dst); cuMemFree(ref[i]); }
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
    cu_init(&g_cu, slurp(argv[2]), slurp(argv[3]), slurp(argv[4]));
#define cu g_cu
    g_nw = w.L[0].attn_norm; g_eps = w.c.eps;
    int l4 = 0; while (l4 < w.c.n_layer && w.L[l4].down->type != 12) l4++;   // a layer whose ffn_down is Q4_K
    run_rms(&cu, w.L[0].attn_norm, w.c.eps);
    {   // Q4_K and Q6_K tensors of several sizes (all > one 2 MB upload chunk), the norms (not repacked)
        const GTensor *up[6] = {w.L[0].q, w.L[0].v, w.L[0].down, w.L[l4].down, w.out, w.L[0].attn_norm};
        run_upload(&cu, &g, up, 6);
    }
    int lv4 = 0; while (lv4 < w.c.n_layer && w.L[lv4].v->type != 12) lv4++;   // a layer whose attn_v is Q4_K
    const GTensor *qkv[3] = {w.L[lv4].q, w.L[lv4].k, w.L[lv4].v}, *gu[2] = {w.L[0].gate, w.L[0].up};
    int lv6 = 0; while (lv6 < w.c.n_layer && w.L[lv6].v->type != 14) lv6++;   // a layer whose attn_v is Q6_K
    const GTensor *qkv6[3] = {w.L[lv6].q, w.L[lv6].k, w.L[lv6].v}, *mix[3] = {w.L[lv6].v, w.L[lv6].q, w.L[lv6].v};
    for (int b = 1; b <= 7; b++) run_gu(&cu, w.L[0].gate, w.L[0].up, b);
    {   // the draft model's shape (Qwen3-0.6B: 3072 x 1024): random Q4_K blocks (f16 d, dmin in 2^-10..2^-7)
        enum { SF = 3072, SD = 1024 }; size_t nb = (size_t)SF * SD / 256 * 144; uint8_t *bg = malloc(nb), *bu = malloc(nb);
        for (size_t i = 0; i < nb; i++) bg[i] = rand(), bu[i] = rand();
        for (size_t i = 0; i < nb; i += 144) for (int k = 0; k < 4; k += 2) {
            uint16_t h = 0x1400 + rand() % 0xC00; memcpy(bg + i + k, &h, 2); h = 0x1400 + rand() % 0xC00; memcpy(bu + i + k, &h, 2);
        }
        GTensor sg = {"syn.gate", 12, 2, {SD, SF}, nb, bg}, su = {"syn.up", 12, 2, {SD, SF}, nb, bu};
        run_gu(&cu, &sg, &su, 1); run_gu(&cu, &sg, &su, 2);
        free(bg); free(bu);
    }
    for (int b = 8; b <= 32; b *= 2) run_gemm_gu(&cu, w.L[0].gate, w.L[0].up, b);
    for (int b = 1; b <= 5; b++) { run_multi(&cu, 3, qkv, b); run_multi(&cu, 3, qkv6, b); run_multi(&cu, 3, mix, b); run_multi(&cu, 2, gu, b); }
    int ms[] = {1, 2, 3, 4, 7, 16};
    for (int i = 0; i < 6; i++) {
        run_mv(&cu, "attn_q", w.L[0].q, ms[i]); run_mv(&cu, "attn_v", w.L[0].v, ms[i]); run_mv(&cu, "ffn_up", w.L[0].up, ms[i]);
        run_mv(&cu, "ffn_down", w.L[0].down, ms[i]); run_mv(&cu, "down_q4k", w.L[l4].down, ms[i]);
    }
    run_mv(&cu, "output", w.out, 1); run_mv(&cu, "output", w.out, 5);
    int bs[] = {8, 16, 32, 64};
    for (int i = 0; i < 4; i++) {
        run(&cu, "attn_q", w.L[0].q, bs[i]); run(&cu, "attn_v", w.L[0].v, bs[i]); run(&cu, "ffn_up", w.L[0].up, bs[i]);
        run(&cu, "attn_k", w.L[0].k, bs[i]); run(&cu, "attn_o", w.L[0].o, bs[i]); run(&cu, "ffn_gate", w.L[0].gate, bs[i]);
        run(&cu, "ffn_down", w.L[0].down, bs[i]); run(&cu, "down_q4k", w.L[l4].down, bs[i]); run(&cu, "output", w.out, bs[i]);
    }
    printf("%s\n", fails ? "GEMM FAILED" : "ALL GEMM OK");
    return fails != 0;
}
