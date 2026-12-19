// Each PTX kernel vs the CPU reference on real weights (layer 0, output head). argv: model ptx
#include "../src/cu.h"
#include "../src/gguf.h"
#include "../src/quant.h"
#include "../src/ref.h"
#include <math.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

static int fails;
static double relerr(const float *a, const float *b, int n) {
    double num = 0, den = 0;
    for (int i = 0; i < n; i++) { double d = (double)a[i] - b[i]; num += d * d; den += (double)b[i] * b[i]; }
    return sqrt(num / (den + 1e-30));
}
static double nanmax(double a, double b) { return a != a || b != b ? NAN : fmax(a, b); }   // fmax drops a NaN
static void check(const char *name, const float *gpu, const float *ref, int n, double tol) {
    double e = relerr(gpu, ref, n);
    int ok = e < tol && !isnan(e);
    printf("%-34s rel.err %.2e (tol %.0e) %s\n", name, e, tol, ok ? "ok" : "FAIL");
    if (!ok) fails++;
}
static char *slurp(const char *p) {
    FILE *f = fopen(p, "rb"); fseek(f, 0, SEEK_END); long n = ftell(f); fseek(f, 0, SEEK_SET);
    char *b = malloc(n + 1); if (fread(b, 1, n, f) != (size_t)n) exit(2); b[n] = 0; fclose(f); return b;
}
// host copy of a device q8 buffer, dequantized
static void q8_host(Q8Buf b, int n, float *out) {
    int8_t *q = malloc(n); float *d = malloc(n / 32 * 4);
    cu_d2h(q, b.q, n); cu_d2h(d, b.d, n / 32 * 4);
    for (int i = 0; i < n; i++) out[i] = q[i] * d[i / 32];
    free(q); free(d);
}
static float rnd(void) { return (float)rand() / RAND_MAX * 2 - 1; }

static void test_matvec(Cu *cu, const char *name, const GTensor *t, Q8Buf xq, const float *xdq) {
    int rows = (int)t->dims[1], cols = (int)t->dims[0];
    CUdeviceptr w = cu_upload_weight(t), y = cu_alloc(4 * rows);
    float *ref = malloc(4 * rows), *got = malloc(4 * rows);
    ref_matvec(t, xdq, ref, 16);
    k_matvec(cu, t->type, w, rows, cols, xq, y, 0);
    CK(cuStreamSynchronize(cu->st));
    cu_d2h(got, y, 4 * rows);
    char nm[96]; snprintf(nm, sizeof nm, "matvec %s %s %dx%d", t->type == GT_Q4_K ? "Q4_K" : "Q6_K", name, rows, cols);
    check(nm, got, ref, rows, 1e-4);
    // acc mode: y += W x  -> 2*ref
    k_matvec(cu, t->type, w, rows, cols, xq, y, 1); CK(cuStreamSynchronize(cu->st));
    cu_d2h(got, y, 4 * rows); for (int i = 0; i < rows; i++) got[i] *= 0.5f;
    snprintf(nm, sizeof nm, "  accumulate mode"); check(nm, got, ref, rows, 1e-4);
    // bandwidth
    CUevent e0, e1; cuEventCreate(&e0, 0); cuEventCreate(&e1, 0);
    float best = 1e9;
    for (int i = 0; i < 20; i++) {
        cuEventRecord(e0, cu->st); k_matvec(cu, t->type, w, rows, cols, xq, y, 0); cuEventRecord(e1, cu->st);
        cuEventSynchronize(e1); float ms; cuEventElapsedTime(&ms, e0, e1); if (ms < best) best = ms;
    }
    printf("%-34s %.1f us, %.1f GB/s\n", "  timing", best * 1e3, t->nbytes / (best * 1e-3) / 1e9);
    cuMemFree(w); cuMemFree(y); free(ref); free(got);
}

int main(int argc, char **argv) {
    GGUF g; if (gguf_open(&g, argv[1])) return 2;
    Qwen3W w; qwen3_bind(&w, &g, 512);
    const Qwen3Cfg *c = &w.c;
    Cu cu; cu_init(&cu, slurp(argv[2]), slurp(argv[3]), slurp(argv[4]));
    const int D = c->dim, F = c->ffn, HD = c->head_dim, KVD = c->n_kv * HD, QD = c->n_head * HD;
    srand(1);

    // state: tok=1234, pos=5, step=0, n_prompt=0
    int st[4] = {1234, 5, 0, 0}; CUdeviceptr state = cu_alloc(16); cu_h2d(state, st, 16);

    // 1. embedding
    cu.emb6 = w.embd->type == GT_Q6_K;
    CUdeviceptr embd = cu_upload_tensor(w.embd), x = cu_alloc(4 * D);
    k_embed(&cu, 1, embd, D / 256, state, x); CK(cuStreamSynchronize(cu.st));
    float *xr = malloc(4 * D), *xg = malloc(4 * D); ref_embed(w.embd, 1234, xr); cu_d2h(xg, x, 4 * D);
    check("embed_q4k", xg, xr, D, 1e-6);

    // 2. rmsnorm -> q8
    const LayerW *L = &w.L[0];
    CUdeviceptr an = cu_upload_tensor(L->attn_norm); Q8Buf hq = cu_q8_alloc(F);
    k_rmsnorm_q8(&cu, 1, x, an, D, c->eps, hq); CK(cuStreamSynchronize(cu.st));
    float *hr = malloc(4 * F), *hg = malloc(4 * F);
    ref_rmsnorm(xr, (const float *)L->attn_norm->data, hr, D, c->eps); q8_host(hq, D, hg);
    check("rmsnorm_q8 (vs fp32, q8 error)", hg, hr, D, 1e-2);
    {   // xs must equal d * sum(q)
        float *xs = malloc(D / 32 * 4), *xs_ref = malloc(D / 32 * 4);
        cu_d2h(xs, hq.s, D / 32 * 4);
        for (int b = 0; b < D / 32; b++) { double s = 0; for (int i = 0; i < 32; i++) s += hg[b * 32 + i]; xs_ref[b] = (float)s; }
        check("  q8 block sums", xs, xs_ref, D / 32, 1e-5);
    }

    // 3. matvecs: same dequantized-q8 input on both sides -> only accumulation-order error
    test_matvec(&cu, "attn_q", L->q, hq, hg);
    test_matvec(&cu, "attn_k", L->k, hq, hg);
    test_matvec(&cu, "attn_v", L->v, hq, hg);
    test_matvec(&cu, "ffn_up", L->up, hq, hg);
    test_matvec(&cu, "output", w.out, hq, hg);
    {   // ffn_down (Q6_K, 12288 cols) needs a 12288 input
        float *a = malloc(4 * F); for (int i = 0; i < F; i++) a[i] = rnd();
        CUdeviceptr ad = cu_alloc(4 * F); cu_h2d(ad, a, 4 * F);
        k_q8_act(&cu, 1, 0, ad, 0, F, hq); CK(cuStreamSynchronize(cu.st));
        q8_host(hq, F, hg);
        check("q8_act op0 (vs fp32, q8 error)", hg, a, F, 1e-2);
        test_matvec(&cu, "ffn_down", L->down, hq, hg);
        // silu * up
        float *b = malloc(4 * F), *s = malloc(4 * F);
        for (int i = 0; i < F; i++) { b[i] = rnd(); s[i] = a[i] / (1 + expf(-a[i])) * b[i]; }
        CUdeviceptr bd = cu_alloc(4 * F); cu_h2d(bd, b, 4 * F);
        k_q8_act(&cu, 1, 1, ad, bd, F, hq); CK(cuStreamSynchronize(cu.st)); q8_host(hq, F, hg);
        check("q8_act op1 silu*up (q8 error)", hg, s, F, 1e-2);
    }

    // 4. qk norm + rope at pos 5, k/v into fp16 caches
    const int CTX = 512;
    double base = c->rope_base;
    float *rope = malloc(sizeof(float) * 2 * CTX * (HD / 2));
    for (int p = 0; p < CTX; p++) for (int i = 0; i < HD / 2; i++) {
        double th = p * pow(base, -2.0 * i / HD);
        rope[(p * (HD / 2) + i) * 2] = (float)cos(th); rope[(p * (HD / 2) + i) * 2 + 1] = (float)sin(th);
    }
    CUdeviceptr roped = cu_alloc(sizeof(float) * 2 * CTX * (HD / 2)); cu_h2d(roped, rope, sizeof(float) * 2 * CTX * (HD / 2));
    float *q = malloc(4 * QD), *k = malloc(4 * KVD), *v = malloc(4 * KVD);
    for (int i = 0; i < QD; i++) q[i] = rnd();
    for (int i = 0; i < KVD; i++) { k[i] = rnd(); v[i] = rnd(); }
    CUdeviceptr qd = cu_alloc(4 * QD), kd = cu_alloc(4 * KVD), vd = cu_alloc(4 * KVD);
    cu_h2d(qd, q, 4 * QD); cu_h2d(kd, k, 4 * KVD); cu_h2d(vd, v, 4 * KVD);
    CUdeviceptr qn = cu_upload_tensor(L->q_norm), kn = cu_upload_tensor(L->k_norm);
    CUdeviceptr kc = cu_alloc((size_t)2 * CTX * KVD), vc = cu_alloc((size_t)2 * CTX * KVD);
    // random history for positions 0..4
    uint16_t *kh = malloc(2 * CTX * KVD), *vh = malloc(2 * CTX * KVD);
    for (int i = 0; i < 5 * KVD; i++) { kh[i] = f32_to_fp16(rnd()); vh[i] = f32_to_fp16(rnd()); }
    cu_h2d(kc, kh, 2 * 5 * KVD); cu_h2d(vc, vh, 2 * 5 * KVD);
    k_qk_norm_rope(&cu, 1, CTX, qd, kd, vd, qn, kn, roped, state, kc, vc, c->eps, c->n_head, c->n_kv);
    CK(cuStreamSynchronize(cu.st));
    for (int h = 0; h < c->n_head; h++) { ref_rmsnorm(q + h * HD, (const float *)L->q_norm->data, q + h * HD, HD, c->eps); ref_rope_neox(q + h * HD, HD, 5, base); }
    for (int h = 0; h < c->n_kv; h++) { ref_rmsnorm(k + h * HD, (const float *)L->k_norm->data, k + h * HD, HD, c->eps); ref_rope_neox(k + h * HD, HD, 5, base); }
    float *qg = malloc(4 * QD); cu_d2h(qg, qd, 4 * QD);
    check("qk_norm_rope q", qg, q, QD, 1e-5);
    cu_d2h(kh, kc, 2 * 6 * KVD); cu_d2h(vh, vc, 2 * 6 * KVD);
    float *kg = malloc(4 * KVD), *vg = malloc(4 * KVD);
    for (int i = 0; i < KVD; i++) { kg[i] = fp16_to_f32(kh[5 * KVD + i]); vg[i] = fp16_to_f32(vh[5 * KVD + i]); }
    check("qk_norm_rope k -> fp16 cache", kg, k, KVD, 1e-3);
    check("v -> fp16 cache", vg, v, KVD, 1e-3);

    // 5. attention over positions 0..5 (uses the fp16 cache contents as ground truth)
    CUdeviceptr att = cu_alloc(4 * QD);
    float scale = 1.0f / sqrtf((float)HD);
    Q8Buf aq = cu_q8_alloc(QD), aq2 = cu_q8_alloc(QD);
    k_attn(&cu, 1, CTX, qd, kc, vc, state, att, c->n_head, c->n_kv, scale, &aq); CK(cuStreamSynchronize(cu.st));
    {   // the fused q8 output must be byte-identical to k_q8_act on the f32 output
        k_q8_act(&cu, 1, 0, att, 0, QD, aq2); CK(cuStreamSynchronize(cu.st));
        uint8_t *a1 = malloc(QD), *a2 = malloc(QD); float *f1 = malloc(QD / 8), *f2 = malloc(QD / 8); int ok = 1;
        cu_d2h(a1, aq.q, QD); cu_d2h(a2, aq2.q, QD); ok &= !memcmp(a1, a2, QD);
        cu_d2h(f1, aq.d, QD / 8); cu_d2h(f2, aq2.d, QD / 8); ok &= !memcmp(f1, f2, QD / 8);
        cu_d2h(f1, aq.s, QD / 8); cu_d2h(f2, aq2.s, QD / 8); ok &= !memcmp(f1, f2, QD / 8);
        printf("%-34s %s\n", "attn_decode q8 output == q8_act", ok ? "ok" : "FAIL"); if (!ok) fails++;
        free(a1); free(a2); free(f1); free(f2);
    }
    float *ar = calloc(QD, 4), *ag = malloc(4 * QD); cu_d2h(ag, att, 4 * QD);
    for (int h = 0; h < c->n_head; h++) {
        int kvh = h / (c->n_head / c->n_kv); double s[6], mx = -1e30, den = 0;
        for (int t = 0; t < 6; t++) {
            double d = 0; for (int i = 0; i < HD; i++) d += qg[h * HD + i] * fp16_to_f32(kh[t * KVD + kvh * HD + i]);
            s[t] = d * scale; if (s[t] > mx) mx = s[t];
        }
        for (int t = 0; t < 6; t++) { s[t] = exp(s[t] - mx); den += s[t]; }
        for (int t = 0; t < 6; t++) for (int i = 0; i < HD; i++) ar[h * HD + i] += (float)(s[t] / den * fp16_to_f32(vh[t * KVD + kvh * HD + i]));
    }
    check("attn_decode (6 positions)", ag, ar, QD, 1e-4);

    // 5b. int8 KV cache (--kv8): rows of KVD int8 + KVD/32 f16 scales. Position 5 is written by qk_norm_rope_kv8
    // from the raw k/v still in kd/vd; positions 0..4 by a host quantizer from the same f16 history as above.
    {
        const size_t RB = KVD + KVD / 16;
        CUdeviceptr kc8 = cu_alloc(RB * CTX), vc8 = cu_alloc(RB * CTX);
        uint8_t *row = malloc(RB);
        for (int t = 0; t < 5; t++) for (int w = 0; w < 2; w++) {
            const uint16_t *src = (w ? vh : kh) + (size_t)t * KVD;
            for (int blk = 0; blk < KVD / 32; blk++) {
                float amax = 0; for (int i = 0; i < 32; i++) amax = fmaxf(amax, fabsf(fp16_to_f32(src[blk * 32 + i])));
                uint16_t dh = f32_to_fp16(amax / 127.0f); float dq = fp16_to_f32(dh), inv = dq > 0 ? 1.0f / dq : 0;
                for (int i = 0; i < 32; i++) { int qi = (int)rintf(fp16_to_f32(src[blk * 32 + i]) * inv); qi = qi > 127 ? 127 : qi < -127 ? -127 : qi; row[blk * 32 + i] = (uint8_t)(int8_t)qi; }
                memcpy(row + KVD + 2 * blk, &dh, 2);
            }
            cu_h2d((w ? vc8 : kc8) + (CUdeviceptr)(t * RB), row, RB);
        }
        cu.kv8 = 1;
        CUdeviceptr qd2 = cu_alloc(4 * QD); float *qraw = malloc(4 * QD);
        for (int i = 0; i < QD; i++) qraw[i] = rnd();
        cu_h2d(qd2, qraw, 4 * QD);
        k_qk_norm_rope(&cu, 1, CTX, qd2, kd, vd, qn, kn, roped, state, kc8, vc8, c->eps, c->n_head, c->n_kv);
        CK(cuStreamSynchronize(cu.st));
        // a correct int8 quantizer leaves every element within half a step of its block's scale (f16 rounding of
        // the scale and the f32 rope differences add a little: allow 0.5 step + 1e-3 of the block amax)
        for (int w = 0; w < 2; w++) {
            const float *ref = w ? v : k; double worst = 0;
            cu_d2h(row, (w ? vc8 : kc8) + (CUdeviceptr)(5 * RB), RB);
            for (int blk = 0; blk < KVD / 32; blk++) {
                uint16_t dh; memcpy(&dh, row + KVD + 2 * blk, 2); float d = fp16_to_f32(dh), amax = 0;
                for (int i = 0; i < 32; i++) amax = fmaxf(amax, fabsf(ref[blk * 32 + i]));
                for (int i = 0; i < 32; i++) {
                    double err = fabs((int8_t)row[blk * 32 + i] * d - ref[blk * 32 + i]) / (0.5 * d + 1e-3 * amax + 1e-30);
                    if (err > worst) worst = err;
                }
            }
            int ok = worst <= 1.0;
            printf("%-34s worst error %.3f of a half step %s\n", w ? "qk_norm_rope_kv8 v -> int8 cache" : "qk_norm_rope_kv8 k -> int8 cache", worst, ok ? "ok" : "FAIL");
            if (!ok) fails++;
        }
        k_attn(&cu, 1, CTX, qd, kc8, vc8, state, att, c->n_head, c->n_kv, scale, NULL); CK(cuStreamSynchronize(cu.st));
        cu_d2h(ag, att, 4 * QD);
        check("attn_decode_kv8 (6 positions)", ag, ar, QD, 2e-2);
        cu.kv8 = 0;
        // --kv4: K as --kv8, V in 4 bits: rows of KVD/2 nibble bytes + KVD/16 f16 scales. Block g (32 dims) has bytes
        // 16g..16g+15 (dim 32g+2i low nibble, 32g+2i+1 high, nibble = q + 8) and its scale at KVD/2 + 2g. Written to
        // cache slot 1 (each cache has its own row size): K row == qk_norm_rope_kv8's, V q*scale within half a step
        {
            const size_t RB4 = KVD / 2 + KVD / 16;
            CUdeviceptr kc4 = cu_alloc(RB * 2 * CTX), vc4 = cu_alloc(RB4 * 2 * CTX);
            uint8_t *r4 = malloc(RB4), *k8a = malloc(RB), *k8b = malloc(RB);
            int st1[4] = {1234, 5, 1, 0}; cu_h2d(state, st1, 16);
            cu.kv8 = 2;
            k_qk_norm_rope(&cu, 1, CTX, qd2, kd, vd, qn, kn, roped, state, kc4, vc4, c->eps, c->n_head, c->n_kv);
            CK(cuStreamSynchronize(cu.st));
            cu.kv8 = 0; cu_h2d(state, st, 16);
            cu_d2h(k8a, kc8 + (CUdeviceptr)(5 * RB), RB); cu_d2h(k8b, kc4 + (CUdeviceptr)((CTX + 5) * RB), RB);
            int kok = !memcmp(k8a, k8b, RB);
            printf("%-34s %s\n", "qk_norm_rope_kv4 k == kv8, slot 1", kok ? "ok" : "FAIL");
            if (!kok) fails++;
            double worst = 0; int badnib = 0;
            cu_d2h(r4, vc4 + (CUdeviceptr)((CTX + 5) * RB4), RB4);
            for (int g = 0; g < KVD / 32; g++) {
                uint16_t dh; memcpy(&dh, r4 + KVD / 2 + 2 * g, 2); float d = fp16_to_f32(dh), amax = 0;
                for (int i = 0; i < 32; i++) amax = fmaxf(amax, fabsf(v[g * 32 + i]));
                for (int i = 0; i < 32; i++) {
                    int nib = (r4[16 * g + i / 2] >> (4 * (i & 1))) & 15; badnib |= nib == 0;
                    double err = fabs((nib - 8) * d - v[g * 32 + i]) / (0.5 * d + 1e-3 * amax + 1e-30);
                    if (err > worst) worst = err;
                }
            }
            int ok = worst <= 1.0 && !badnib;
            printf("%-34s worst error %.3f of a half step %s\n", "qk_norm_rope_kv4 v -> 4-bit, slot 1", worst, ok ? "ok" : "FAIL");
            if (!ok) fails++;
            free(r4); free(k8a); free(k8b); CK(cuMemFree(kc4)); CK(cuMemFree(vc4));
        }
        free(row); free(qraw);
    }

    // 5c. attention over 333 positions (random f16 history): several software-pipelined passes of the score and V
    // loops (16 positions per warp pass in two register sets) and a ragged last pass
    {
        const int NP = 333;
        for (int i = 0; i < NP * KVD; i++) { kh[i] = f32_to_fp16(rnd()); vh[i] = f32_to_fp16(rnd()); }
        cu_h2d(kc, kh, 2 * (size_t)NP * KVD); cu_h2d(vc, vh, 2 * (size_t)NP * KVD);
        int stl[4] = {0, NP - 1, 0, 0}; cu_h2d(state, stl, 16);
        k_attn(&cu, 1, CTX, qd, kc, vc, state, att, c->n_head, c->n_kv, scale, NULL); CK(cuStreamSynchronize(cu.st));
        cu_d2h(ag, att, 4 * QD); memset(ar, 0, 4 * QD);
        double *s = malloc(sizeof(double) * NP);
        for (int h = 0; h < c->n_head; h++) {
            int kvh = h / (c->n_head / c->n_kv); double mx = -1e30, den = 0;
            for (int t = 0; t < NP; t++) {
                double d = 0; for (int i = 0; i < HD; i++) d += qg[h * HD + i] * fp16_to_f32(kh[t * KVD + kvh * HD + i]);
                s[t] = d * scale; if (s[t] > mx) mx = s[t];
            }
            for (int t = 0; t < NP; t++) { s[t] = exp(s[t] - mx); den += s[t]; }
            for (int i = 0; i < HD; i++) {
                double o = 0; for (int t = 0; t < NP; t++) o += s[t] / den * fp16_to_f32(vh[t * KVD + kvh * HD + i]);
                ar[h * HD + i] = (float)o;
            }
        }
        check("attn_decode (333 positions)", ag, ar, QD, 1e-4);
        {   // attn_decode_w2 (two heads per CTA, used by prefill) must equal attn_decode bit for bit
            float *a2 = malloc(4 * QD);
            cu.attn_w2 = 1; k_attn(&cu, 1, CTX, qd, kc, vc, state, att, c->n_head, c->n_kv, scale, NULL); cu.attn_w2 = 0;
            CK(cuStreamSynchronize(cu.st)); cu_d2h(a2, att, 4 * QD);
            int same = !memcmp(a2, ag, 4 * QD);
            printf("%-34s %s\n", "attn_decode_w2 == attn_decode", same ? "ok" : "FAIL");
            if (!same) fails++;
            free(a2);
        }
        for (int big = 0; big < 3; big++) {   // ctx 512, 2048 (shared memory past its 8 KB floor, positions to 2,040), then
        // 6000 (past 4,096: attn_prefill_r2 / _kv8, one head per CTA, against attn_decode_w1 / attn_decode_kv8_w1)
        const int CX = big == 2 ? 6000 : big ? 2048 : CTX;
        {   // attn_prefill_r2w2 (two rows x two heads per CTA, used by prefill) must equal attn_decode bit for bit, q8
            // output included: rows 0,1 share a slot (one pass, shared loads), rows 2,3 are in two slots (two passes),
            // row 4 is alone (odd row count); positions from 3 to 333 (short and multi-pass loops)
            enum { NR = 5 };
            const int pos[NR] = {big == 2 ? 5900 : big ? 1900 : 300, big == 2 ? 5901 : big ? 1901 : 301, big == 2 ? 5990 : big ? 2040 : 332, big == 2 ? 4500 : big ? 1500 : 200, 3}, slot[NR] = {0, 0, 0, 1, 1};
            CUdeviceptr kc2 = cu_alloc((size_t)2 * 2 * CX * KVD), vc2 = cu_alloc((size_t)2 * 2 * CX * KVD);
            uint16_t *k2 = malloc((size_t)2 * 2 * CX * KVD), *v2 = malloc((size_t)2 * 2 * CX * KVD);
            for (size_t i = 0; i < (size_t)2 * CX * KVD; i++) { k2[i] = f32_to_fp16(rnd()); v2[i] = f32_to_fp16(rnd()); }
            cu_h2d(kc2, k2, (size_t)2 * 2 * CX * KVD); cu_h2d(vc2, v2, (size_t)2 * 2 * CX * KVD);
            float *qh = malloc(4 * (size_t)NR * QD); for (int i = 0; i < NR * QD; i++) qh[i] = rnd();
            CUdeviceptr q5 = cu_alloc(4 * (size_t)NR * QD), o5 = cu_alloc(4 * (size_t)NR * QD), st5 = cu_alloc(16 * NR);
            cu_h2d(q5, qh, 4 * (size_t)NR * QD);
            int sth[4 * NR]; for (int r = 0; r < NR; r++) { sth[4 * r] = 0; sth[4 * r + 1] = pos[r]; sth[4 * r + 2] = slot[r]; sth[4 * r + 3] = 0; }
            cu_h2d(st5, sth, sizeof sth);
            Q8Buf qa = cu_q8_alloc(NR * QD), qb = cu_q8_alloc(NR * QD);
            float *oa = malloc(4 * (size_t)NR * QD), *ob = malloc(4 * (size_t)NR * QD);
            size_t nq = (size_t)NR * QD, nd = 4 * nq / 32;   // q8 bytes; bytes of the d (and of the s) floats
            uint8_t *ba = malloc(nq + 2 * nd), *bb = malloc(nq + 2 * nd);
            for (int v = 0; v < 2; v++) {
                Q8Buf *qo = v ? &qb : &qa; float *o = v ? ob : oa; uint8_t *b = v ? bb : ba;
                cu.attn_r2 = v; k_attn(&cu, NR, CX, q5, kc2, vc2, st5, o5, c->n_head, c->n_kv, scale, qo); cu.attn_r2 = 0;
                CK(cuStreamSynchronize(cu.st)); cu_d2h(o, o5, 4 * nq);
                cu_d2h(b, qo->q, nq); cu_d2h(b + nq, qo->d, nd); cu_d2h(b + nq + nd, qo->s, nd);
            }
            int same = !memcmp(oa, ob, 4 * nq) && !memcmp(ba, bb, nq + 2 * nd);
            printf("%-34s %s\n", big == 2 ? "attn_prefill_r2 == decode_w1, 6000" : big ? "attn_prefill_r2w2 == decode, ctx 2048" : "attn_prefill_r2w2 == attn_decode", same ? "ok" : "FAIL");
            if (!same) fails++;
            // _long (scores in global memory, ctx past 15,344) == the _w1 kernels (in oa / ba), f16 cache, leaf variant too
            #define LONG_EQ(label) do { for (int lf = 0; lf < 2; lf++) { \
                cu.leaf = lf; k_attn(&cu, NR, CX, q5, KC, VC, st5, o5, c->n_head, c->n_kv, scale, &qa); \
                CK(cuStreamSynchronize(cu.st)); cu_d2h(oa, o5, 4 * nq); cu_d2h(ba, qa.q, nq); cu_d2h(ba + nq, qa.d, nd); cu_d2h(ba + nq + nd, qa.s, nd); \
                cu.asc = asc; k_attn(&cu, NR, CX, q5, KC, VC, st5, o5, c->n_head, c->n_kv, scale, &qb); cu.asc = 0; cu.leaf = 0; \
                CK(cuStreamSynchronize(cu.st)); cu_d2h(ob, o5, 4 * nq); cu_d2h(bb, qb.q, nq); cu_d2h(bb + nq, qb.d, nd); cu_d2h(bb + nq + nd, qb.s, nd); \
                int sl = !memcmp(oa, ob, 4 * nq) && !memcmp(ba, bb, nq + 2 * nd); \
                printf("%-34s %s\n", lf ? label " (leaf)" : label, sl ? "ok" : "FAIL"); if (!sl) fails++; \
                if (cu.kv8) break; } } while (0)
            CUdeviceptr asc = big == 2 ? cu_alloc(4 * (size_t)(NR + 1) * c->n_head * CX) : 0;
            #define KC kc2
            #define VC vc2
            if (big == 2) LONG_EQ("attn_decode_long == decode_w1, 6000");
            #define R2L(label) do { \
                cu.attn_r2 = 1; cu.asc = asc; k_attn(&cu, NR, CX, q5, KC, VC, st5, o5, c->n_head, c->n_kv, scale, &qb); cu.asc = 0; cu.attn_r2 = 0; \
                CK(cuStreamSynchronize(cu.st)); cu_d2h(ob, o5, 4 * nq); cu_d2h(bb, qb.q, nq); cu_d2h(bb + nq, qb.d, nd); cu_d2h(bb + nq + nd, qb.s, nd); \
                int sl = !memcmp(oa, ob, 4 * nq) && !memcmp(ba, bb, nq + 2 * nd); \
                printf("%-34s %s\n", label, sl ? "ok" : "FAIL"); if (!sl) fails++; } while (0)
            if (big == 2) R2L("attn_prefill_r2_long == decode_w1");
            // attn_fa_w (a row quad per warp, used by long prefill steps) == attn_fa bit for bit, f32 and q8 outputs (run
            // right after an attn_fa launch into o5 / qb; cu.fa and cu.asc set)
            #define FAWCHK(label, KC_, VC_, ST_, NR_) do { size_t nq_ = (size_t)(NR_) * QD, nd_ = 4 * nq_ / 32; \
                uint8_t *b0 = malloc(nq_ + 2 * nd_), *b1 = malloc(nq_ + 2 * nd_); float *o0 = malloc(4 * nq_), *ow = malloc(4 * nq_); \
                CK(cuStreamSynchronize(cu.st)); cu_d2h(o0, o5, 4 * nq_); cu_d2h(b0, qb.q, nq_); cu_d2h(b0 + nq_, qb.d, nd_); cu_d2h(b0 + nq_ + nd_, qb.s, nd_); \
                cu.faw = 1; k_attn(&cu, NR_, CX, q5, KC_, VC_, ST_, o5, c->n_head, c->n_kv, scale, &qa); cu.faw = 0; \
                CK(cuStreamSynchronize(cu.st)); cu_d2h(ow, o5, 4 * nq_); cu_d2h(b1, qa.q, nq_); cu_d2h(b1 + nq_, qa.d, nd_); cu_d2h(b1 + nq_ + nd_, qa.s, nd_); \
                int sw = !memcmp(ow, o0, 4 * nq_) && !memcmp(b0, b1, nq_ + 2 * nd_); \
                printf("%-34s %s\n", label, sw ? "ok" : "FAIL"); if (!sw) fails++; free(b0); free(b1); free(o0); free(ow); } while (0)
            if (big == 2) {   // attn_fa (tensor cores, f16 Q/P): close to the fp32 kernels (oa), and each row's output (f32
                // and q8) bit-identical when the row runs alone: rows 0-3 are one quad in two slots (two passes), row 4
                // is alone in the next quad
                unsigned nch = (CX + 63) / 64;
                CUdeviceptr part = cu_alloc((size_t)528 * (NR + 4) * c->n_head * nch), o1 = cu_alloc(4 * (size_t)QD);
                Q8Buf q1 = cu_q8_alloc(QD);
                cu.fa = 1; cu.asc = part; k_attn(&cu, NR, CX, q5, kc2, vc2, st5, o5, c->n_head, c->n_kv, scale, &qb);
                CK(cuStreamSynchronize(cu.st)); cu_d2h(ob, o5, 4 * nq); cu_d2h(bb, qb.q, nq); cu_d2h(bb + nq, qb.d, nd); cu_d2h(bb + nq + nd, qb.s, nd);
                double er = 0;   // per row: a short row's large outputs would hide the long rows' error in one sum
                for (int r = 0; r < NR; r++) er = nanmax(er, relerr(ob + (size_t)r * QD, oa + (size_t)r * QD, QD));
                printf("%-34s rel.err %.2e (tol 1e-02) %s\n", "attn_fa vs fp32, 6000, worst row", er, er < 1e-2 ? "ok" : "FAIL");
                if (!(er < 1e-2)) fails++;
                FAWCHK("attn_fa_w == attn_fa, 2 slots", kc2, vc2, st5, NR);
                {   // 40 rows (two 32-row blocks, quads ending at different chunks): 0-19 in slot 0, 20-39 in slot 1
                    enum { NW = 40 };
                    CUdeviceptr qw = cu_alloc(4 * (size_t)NW * QD), ow5 = cu_alloc(4 * (size_t)NW * QD), sw5 = cu_alloc(16 * NW);
                    CUdeviceptr pw = cu_alloc((size_t)528 * (NW + 4) * c->n_head * nch);
                    float *qwh = malloc(4 * (size_t)NW * QD); for (int i = 0; i < NW * QD; i++) qwh[i] = rnd();
                    cu_h2d(qw, qwh, 4 * (size_t)NW * QD); free(qwh);
                    int swh[4 * NW]; for (int r = 0; r < NW; r++) { swh[4 * r] = 0; swh[4 * r + 1] = r < 20 ? 5960 + r : (r * 397) % 5999; swh[4 * r + 2] = r >= 20; swh[4 * r + 3] = 0; }
                    cu_h2d(sw5, swh, sizeof swh);
                    Q8Buf qa40 = cu_q8_alloc(NW * QD), qb40 = cu_q8_alloc(NW * QD);
                    Q8Buf qa0 = qa, qb0 = qb; CUdeviceptr o50 = o5, q50 = q5, as0 = cu.asc;
                    qa = qa40; qb = qb40; o5 = ow5; q5 = qw; cu.asc = pw;
                    k_attn(&cu, NW, CX, q5, kc2, vc2, sw5, o5, c->n_head, c->n_kv, scale, &qb);
                    FAWCHK("attn_fa_w == attn_fa, 40 rows", kc2, vc2, sw5, NW);
                    qa = qa0; qb = qb0; o5 = o50; q5 = q50; cu.asc = as0;
                    CK(cuMemFree(qw)); CK(cuMemFree(ow5)); CK(cuMemFree(sw5)); CK(cuMemFree(pw));
                }
                int alone = 1;
                float *o1h = malloc(4 * (size_t)QD); uint8_t *b1 = malloc(QD + 2 * (QD / 32) * 4);
                for (int r = 0; r < NR; r++) {
                    k_attn(&cu, 1, CX, q5 + 4 * (size_t)r * QD, kc2, vc2, st5 + 16 * r, o1, c->n_head, c->n_kv, scale, &q1);
                    CK(cuStreamSynchronize(cu.st)); cu_d2h(o1h, o1, 4 * QD);
                    cu_d2h(b1, q1.q, QD); cu_d2h(b1 + QD, q1.d, QD / 32 * 4); cu_d2h(b1 + QD + QD / 32 * 4, q1.s, QD / 32 * 4);
                    alone &= !memcmp(o1h, ob + (size_t)r * QD, 4 * QD) && !memcmp(b1, bb + (size_t)r * QD, QD)
                          && !memcmp(b1 + QD, bb + nq + (size_t)r * QD / 32 * 4, QD / 32 * 4)
                          && !memcmp(b1 + QD + QD / 32 * 4, bb + nq + nd + (size_t)r * QD / 32 * 4, QD / 32 * 4);
                }
                cu.fa = 0; cu.asc = 0;
                printf("%-34s %s\n", "attn_fa row alone == in its quad", alone ? "ok" : "FAIL");
                if (!alone) fails++;
                free(o1h); free(b1); CK(cuMemFree(part)); CK(cuMemFree(o1));
                // a quad over three cache slots (passes 0, 1, 2) and a fourth slot alone, with n on and just past
                // chunk (64) and group (2,048) boundaries: n = 2048, 4096, 5991, 2049 | 64
                const int pz[NR] = {2047, 4095, 5990, 2048, 63}, sz[NR] = {0, 1, 2, 2, 3};
                size_t cb4 = (size_t)2 * 4 * CX * KVD;
                CUdeviceptr k4 = cu_alloc(cb4), v4 = cu_alloc(cb4), s4 = cu_alloc(16 * NR), part4 = cu_alloc((size_t)528 * (NR + 4) * c->n_head * nch);
                uint16_t *h4 = malloc(cb4);
                for (size_t i = 0; i < cb4 / 2; i++) h4[i] = f32_to_fp16(rnd());
                cu_h2d(k4, h4, cb4);
                for (size_t i = 0; i < cb4 / 2; i++) h4[i] = f32_to_fp16(rnd());
                {   // past each slot's last position: NaN (no kernel may read it; 0 x NaN would poison a row)
                    const int nmax[4] = {2048, 4096, 5991, 64};
                    for (int sl = 0; sl < 4; sl++) for (size_t p = nmax[sl]; p < (size_t)CX; p++)
                        for (int i = 0; i < KVD; i++) h4[((size_t)sl * CX + p) * KVD + i] = 0x7E00;
                }
                cu_h2d(v4, h4, cb4); free(h4);
                int s4h[4 * NR]; for (int r = 0; r < NR; r++) { s4h[4 * r] = 0; s4h[4 * r + 1] = pz[r]; s4h[4 * r + 2] = sz[r]; s4h[4 * r + 3] = 0; }
                cu_h2d(s4, s4h, sizeof s4h);
                k_attn(&cu, NR, CX, q5, k4, v4, s4, o5, c->n_head, c->n_kv, scale, &qa);   // fp32 (attn_decode_w1)
                CK(cuStreamSynchronize(cu.st)); cu_d2h(oa, o5, 4 * nq);
                cu.fa = 1; cu.asc = part4; k_attn(&cu, NR, CX, q5, k4, v4, s4, o5, c->n_head, c->n_kv, scale, &qb);
                CK(cuStreamSynchronize(cu.st)); cu_d2h(ob, o5, 4 * nq);
                er = 0; for (int r = 0; r < NR; r++) er = nanmax(er, relerr(ob + (size_t)r * QD, oa + (size_t)r * QD, QD));
                printf("%-34s rel.err %.2e (tol 1e-02) %s\n", "attn_fa 3-slot quad, boundaries", er, er < 1e-2 ? "ok" : "FAIL");
                if (!(er < 1e-2)) fails++;
                FAWCHK("attn_fa_w == attn_fa, 3-slot quad", k4, v4, s4, NR);
                alone = 1; float *o4 = malloc(4 * (size_t)QD);
                for (int r = 0; r < NR; r++) {
                    k_attn(&cu, 1, CX, q5 + 4 * (size_t)r * QD, k4, v4, s4 + 16 * r, o5, c->n_head, c->n_kv, scale, &qa);
                    CK(cuStreamSynchronize(cu.st)); cu_d2h(o4, o5, 4 * QD);
                    alone &= !memcmp(o4, ob + (size_t)r * QD, 4 * QD);
                }
                cu.fa = 0; cu.asc = 0;
                printf("%-34s %s\n", "attn_fa 3-slot row alone == quad", alone ? "ok" : "FAIL");
                if (!alone) fails++;
                free(o4); CK(cuMemFree(k4)); CK(cuMemFree(v4)); CK(cuMemFree(s4)); CK(cuMemFree(part4));
            }
            #undef KC
            #undef VC
            free(k2); free(v2); free(qh);
            {   // attn_prefill_r2w2_kv8 == attn_decode_kv8 bit for bit (int8 rows of KVD values + KVD/32 f16 scales),
                // same rows, slots and positions, q8 output included
                size_t rb = KVD + KVD / 16, cb = rb * 2 * CX;   // bytes per row; per cache (two slots)
                uint8_t *k8 = malloc(cb), *v8 = malloc(cb);
                for (int m = 0; m < 2; m++) {
                    uint8_t *c8 = m ? v8 : k8;
                    for (size_t r = 0; r < 2 * (size_t)CX; r++) {
                        for (int i = 0; i < KVD; i++) c8[r * rb + i] = (uint8_t)(int8_t)(rnd() * 127);
                        for (int i = 0; i < KVD / 32; i++) { uint16_t h = f32_to_fp16(0.01f + 0.02f * fabsf(rnd())); memcpy(c8 + r * rb + KVD + 2 * i, &h, 2); }
                    }
                }
                {   // past each slot's last position: NaN scales (no kernel may read them; 0 x NaN would poison a row)
                    int nmax[2] = {0, 0};
                    for (int r = 0; r < NR; r++) if (sth[4 * r + 1] + 1 > nmax[sth[4 * r + 2]]) nmax[sth[4 * r + 2]] = sth[4 * r + 1] + 1;
                    const uint16_t nan = 0x7E00;
                    for (int m = 0; m < 2; m++) for (int sl = 0; sl < 2; sl++) for (size_t p = nmax[sl]; p < (size_t)CX; p++)
                        for (int i = 0; i < KVD / 32; i++) memcpy((m ? v8 : k8) + ((size_t)sl * CX + p) * rb + KVD + 2 * i, &nan, 2);
                }
                CUdeviceptr kc8 = cu_alloc(cb), vc8 = cu_alloc(cb);
                cu_h2d(kc8, k8, cb); cu_h2d(vc8, v8, cb);
                cu.kv8 = 1;
                for (int v = 0; v < 2; v++) {
                    Q8Buf *qo = v ? &qb : &qa; float *o = v ? ob : oa; uint8_t *b = v ? bb : ba;
                    cu.attn_r2 = v; k_attn(&cu, NR, CX, q5, kc8, vc8, st5, o5, c->n_head, c->n_kv, scale, qo); cu.attn_r2 = 0;
                    CK(cuStreamSynchronize(cu.st)); cu_d2h(o, o5, 4 * nq);
                    cu_d2h(b, qo->q, nq); cu_d2h(b + nq, qo->d, nd); cu_d2h(b + nq + nd, qo->s, nd);
                }
                cu.kv8 = 0;
                int same8 = !memcmp(oa, ob, 4 * nq) && !memcmp(ba, bb, nq + 2 * nd);
                printf("%-34s %s\n", big == 2 ? "attn_prefill_r2_kv8 == kv8_w1, 6000" : big ? "attn_prefill_r2w2_kv8 == kv8, 2048" : "attn_prefill_r2w2_kv8 == kv8", same8 ? "ok" : "FAIL");
                if (!same8) fails++;
                cu.kv8 = 1;
                #define KC kc8
                #define VC vc8
                if (big == 2) LONG_EQ("attn_decode_kv8_long == kv8_w1, 6000");
                if (big == 2) R2L("attn_prefill_r2_long_kv8 == kv8_w1");
                if (big == 2) {   // attn_fa_kv8 (int8 K/V dequantised to f16): close to kv8_w1 (in oa) per row, rows alone == quad
                    unsigned nch8 = (CX + 63) / 64;
                    CUdeviceptr part8 = cu_alloc((size_t)528 * (NR + 4) * c->n_head * nch8);
                    cu.fa = 1; cu.asc = part8; k_attn(&cu, NR, CX, q5, kc8, vc8, st5, o5, c->n_head, c->n_kv, scale, &qb);
                    CK(cuStreamSynchronize(cu.st)); cu_d2h(ob, o5, 4 * nq);
                    double e8 = 0; for (int r = 0; r < NR; r++) e8 = nanmax(e8, relerr(ob + (size_t)r * QD, oa + (size_t)r * QD, QD));
                    printf("%-34s rel.err %.2e (tol 1e-02) %s\n", "attn_fa_kv8 vs kv8 fp32, worst row", e8, e8 < 1e-2 ? "ok" : "FAIL");
                    if (!(e8 < 1e-2)) fails++;
                    FAWCHK("attn_fa_w_kv8 == attn_fa_kv8", kc8, vc8, st5, NR);
                    int al8 = 1; float *o8 = malloc(4 * (size_t)QD);
                    for (int r = 0; r < NR; r++) {
                        k_attn(&cu, 1, CX, q5 + 4 * (size_t)r * QD, kc8, vc8, st5 + 16 * r, o5, c->n_head, c->n_kv, scale, &qa);
                        CK(cuStreamSynchronize(cu.st)); cu_d2h(o8, o5, 4 * QD);
                        al8 &= !memcmp(o8, ob + (size_t)r * QD, 4 * QD);
                    }
                    cu.fa = 0; cu.asc = 0;
                    printf("%-34s %s\n", "attn_fa_kv8 row alone == quad", al8 ? "ok" : "FAIL");
                    if (!al8) fails++;
                    free(o8); CK(cuMemFree(part8));
                }
                #undef KC
                #undef VC
                cu.kv8 = 0;
                free(k8); free(v8);
            }
            if (big == 2) {   // attn_fa_kv4 (int8 K, 4-bit V, dequantised to f16 in the kernel) == attn_fa on an f16 cache
                // holding the same dequantised values, bit for bit (same f16 MMA inputs); attn_fa_w_kv4 == attn_fa_kv4;
                // row alone == quad
                size_t rk = KVD + KVD / 16, rb = KVD / 2 + KVD / 16, cbk = rk * 2 * CX, cb = rb * 2 * CX, ch = (size_t)2 * 2 * CX * KVD;
                uint8_t *k4b = malloc(cbk), *v4b = malloc(cb); uint16_t *kh4 = malloc(ch), *vh4 = malloc(ch);
                for (size_t r = 0; r < 2 * (size_t)CX; r++) for (int g = 0; g < KVD / 32; g++) {
                    uint16_t sh = f32_to_fp16(0.01f + 0.02f * fabsf(rnd())); float sc = fp16_to_f32(sh);
                    memcpy(k4b + r * rk + KVD + 2 * g, &sh, 2);
                    for (int i = 0; i < 32; i++) {
                        int qv = (int)(rnd() * 127); k4b[r * rk + 32 * g + i] = (uint8_t)(int8_t)qv;
                        _Float16 t = (_Float16)(qv * sc); memcpy(&kh4[r * KVD + 32 * g + i], &t, 2);   // RNE, as mul.rn.f16x2
                    }
                }
                for (size_t r = 0; r < 2 * (size_t)CX; r++) for (int g = 0; g < KVD / 32; g++) {
                    uint16_t sh = f32_to_fp16(0.1f + 0.4f * fabsf(rnd())); float sc = fp16_to_f32(sh);
                    memcpy(v4b + r * rb + KVD / 2 + 2 * g, &sh, 2);
                    for (int i = 0; i < 16; i++) {
                        int lo = 1 + (int)((rnd() + 1) * 7) % 15, hi = 1 + (int)((rnd() + 1) * 7 + 3) % 15;
                        v4b[r * rb + 16 * g + i] = (uint8_t)(lo | hi << 4);
                        { _Float16 t = (_Float16)((lo - 8) * sc); memcpy(&vh4[r * KVD + 32 * g + 2 * i], &t, 2); }
                        { _Float16 t = (_Float16)((hi - 8) * sc); memcpy(&vh4[r * KVD + 32 * g + 2 * i + 1], &t, 2); }
                    }
                }
                {   // past each slot's last position: NaN scales and values (no kernel may read them; 0 x NaN would poison a row)
                    int nmax[2] = {0, 0};
                    for (int r = 0; r < NR; r++) if (sth[4 * r + 1] + 1 > nmax[sth[4 * r + 2]]) nmax[sth[4 * r + 2]] = sth[4 * r + 1] + 1;
                    for (int sl = 0; sl < 2; sl++) for (size_t p = nmax[sl]; p < (size_t)CX; p++) {
                        size_t r = (size_t)sl * CX + p; const uint16_t nan = 0x7E00;
                        for (int g = 0; g < KVD / 32; g++) { memcpy(k4b + r * rk + KVD + 2 * g, &nan, 2); memcpy(v4b + r * rb + KVD / 2 + 2 * g, &nan, 2); }
                        for (int i = 0; i < KVD; i++) kh4[r * KVD + i] = vh4[r * KVD + i] = nan;
                    }
                }
                CUdeviceptr kc4 = cu_alloc(cbk), vc4 = cu_alloc(cb), kf = cu_alloc(ch), vf = cu_alloc(ch);
                cu_h2d(kc4, k4b, cbk); cu_h2d(vc4, v4b, cb); cu_h2d(kf, kh4, ch); cu_h2d(vf, vh4, ch);
                unsigned nch4 = (CX + 63) / 64;
                CUdeviceptr part4 = cu_alloc((size_t)528 * (NR + 4) * c->n_head * nch4);
                k_attn(&cu, NR, CX, q5, kf, vf, st5, o5, c->n_head, c->n_kv, scale, &qa);   // fp32 reference (f16 cache)
                CK(cuStreamSynchronize(cu.st)); cu_d2h(oa, o5, 4 * nq);
                cu.fa = 1; cu.asc = part4;
                k_attn(&cu, NR, CX, q5, kf, vf, st5, o5, c->n_head, c->n_kv, scale, &qa);   // attn_fa, f16 cache
                float *of4 = malloc(4 * nq); CK(cuStreamSynchronize(cu.st)); cu_d2h(of4, o5, 4 * nq);
                cu.kv8 = 2; k_attn(&cu, NR, CX, q5, kc4, vc4, st5, o5, c->n_head, c->n_kv, scale, &qb);
                CK(cuStreamSynchronize(cu.st)); cu_d2h(ob, o5, 4 * nq);
                double e4 = 0; for (int r = 0; r < NR; r++) e4 = nanmax(e4, relerr(ob + (size_t)r * QD, oa + (size_t)r * QD, QD));
                printf("%-34s rel.err %.2e (tol 1e-02) %s\n", "attn_fa_kv4 vs fp32, worst row", e4, e4 < 1e-2 ? "ok" : "FAIL");
                if (!(e4 < 1e-2)) fails++;
                int same4 = !memcmp(ob, of4, 4 * nq); { double md = 0; size_t nd4 = 0; for (size_t i = 0; i < nq; i++) if (ob[i] != of4[i]) { nd4++; md = fmax(md, fabs(ob[i] - of4[i])); } if (!same4) printf("  differ %zu of %zu, max %.3e, rel %.2e\n", nd4, nq, md, relerr(ob, of4, nq)); } free(of4);
                printf("%-34s %s\n", "attn_fa_kv4 == attn_fa on f16 deq", same4 ? "ok" : "FAIL");
                if (!same4) fails++;
                FAWCHK("attn_fa_w_kv4 == attn_fa_kv4", kc4, vc4, st5, NR);
                int al4 = 1; float *o4h = malloc(4 * (size_t)QD);
                for (int r = 0; r < NR; r++) {
                    k_attn(&cu, 1, CX, q5 + 4 * (size_t)r * QD, kc4, vc4, st5 + 16 * r, o5, c->n_head, c->n_kv, scale, &qa);
                    CK(cuStreamSynchronize(cu.st)); cu_d2h(o4h, o5, 4 * QD);
                    al4 &= !memcmp(o4h, ob + (size_t)r * QD, 4 * QD);
                }
                cu.fa = 0; cu.asc = 0; cu.kv8 = 0;
                printf("%-34s %s\n", "attn_fa_kv4 row alone == quad", al4 ? "ok" : "FAIL");
                if (!al4) fails++;
                free(o4h); free(k4b); free(v4b); free(kh4); free(vh4);
                CK(cuMemFree(kc4)); CK(cuMemFree(vc4)); CK(cuMemFree(kf)); CK(cuMemFree(vf)); CK(cuMemFree(part4));
            }
            free(oa); free(ob); free(ba); free(bb);
            if (asc) CK(cuMemFree(asc));
            #undef LONG_EQ
            #undef R2L
            #undef FAWCHK
        }
        }
        free(s); cu_h2d(state, st, 16);
    }

    // 6. argmax_step: logits with a known max; prompt forcing
    int V = c->vocab; float *lg = malloc(4 * V); for (int i = 0; i < V; i++) lg[i] = rnd();
    lg[98765] = 5.0f; lg[123] = 5.0f; // tie -> lowest index 123
    lg[123 + 1024 * 5] = 5.0f;        // a tie the same thread sees later in its unrolled loads (tools/gen_argmax.py)
    lg[77] = NAN;                     // never selected
    CUdeviceptr lgd = cu_alloc(4 * V); cu_h2d(lgd, lg, 4 * V);
    CUdeviceptr hist = cu_alloc(4 * CTX), prompt = cu_alloc(4 * CTX);
    int pr[8] = {0, 0, 0, 0, 0, 0, 0, 4242};
    cu_h2d(prompt, pr, sizeof pr);
    int st2[4] = {0, 5, 0, 8}; cu_h2d(state, st2, 16);  // pos 5 -> 6 < 8: forced prompt[6]=0
    k_argmax_step(&cu, 1, CTX, lgd, V, state, prompt, hist, 0, 0, 0, 0, 1); CK(cuStreamSynchronize(cu.st));
    int sg[4], hg6; cu_d2h(sg, state, 16); cu_d2h(&hg6, hist + 4 * 6, 4);
    int ok = hg6 == 123 && sg[1] == 6 && sg[0] == 0;
    k_argmax_step(&cu, 1, CTX, lgd, V, state, prompt, hist, 0, 0, 0, 0, 1); CK(cuStreamSynchronize(cu.st));
    cu_d2h(sg, state, 16); ok = ok && sg[1] == 7 && sg[0] == 4242;          // pos 7 < 8: forced prompt[7]
    k_argmax_step(&cu, 1, CTX, lgd, V, state, prompt, hist, 0, 0, 0, 0, 1); CK(cuStreamSynchronize(cu.st));
    cu_d2h(sg, state, 16); ok = ok && sg[1] == 8 && sg[0] == 123;           // free-running
    float big = 6.0f; cu_h2d(lgd + 4 * (size_t)(V - 1), &big, 4);           // unique max at the last element
    k_argmax_step(&cu, 1, CTX, lgd, V, state, prompt, hist, 0, 0, 0, 0, 1); CK(cuStreamSynchronize(cu.st));
    cu_d2h(sg, state, 16); ok = ok && sg[1] == 9 && sg[0] == V - 1;
    printf("%-34s %s\n", "argmax_step (ties, forcing)", ok ? "ok" : "FAIL"); if (!ok) fails++;

    // 7. sample_step: 4,096 draws (512 rows x 8 launches, every (slot 0, position) its own noise) over 4 live tokens
    // of a 5,000-entry row (the rest -1e30) against softmax(l / T); min-p drops the tokens below P x the top one's;
    // the same (seed, slot, position) gives the same token, another seed or slot other ones; prompt positions forced
    {
        const int R = 512, N = 5000, SC = 8192;   // N > 4,096: each thread's strided loops run 5 times, and with min-p
        // off every token survives it, more than the kernel's shared list holds (the passes read the row again)
        float *l7 = malloc(4 * (size_t)R * N);
        for (int r = 0; r < R; r++) for (int i = 0; i < N; i++) l7[(size_t)r * N + i] = -1e30f;
        const int tk[4] = {17, 1400, 2401, 4999}; const float lv[4] = {2, 1, 0, -1};
        for (int r = 0; r < R; r++) for (int j = 0; j < 4; j++) l7[(size_t)r * N + tk[j]] = lv[j];
        CUdeviceptr ld7 = cu_alloc(4 * (size_t)R * N), st7 = cu_alloc(16 * R), h7 = cu_alloc(4 * (size_t)R * SC), p7 = cu_alloc(4 * (size_t)R * SC);
        cu_h2d(ld7, l7, 4 * (size_t)R * N);
        int *s7 = malloc(16 * R), *o7 = malloc(4 * 4096), *o7b = malloc(4 * 4096);
        // draws: T, ln P, seed, slot -> o (the 4,096 sampled tokens)
        #define DRAW(T, LP, SEED, SLOT, o) DRAWK(T, LP, SEED, SLOT, o, 0u, 1.0f)
        #define DRAWK(T, LP, SEED, SLOT, o, TK, TP) do { for (int la = 0; la < 8; la++) { \
            for (int r = 0; r < R; r++) s7[4 * r] = 0, s7[4 * r + 1] = la * R + r, s7[4 * r + 2] = (SLOT), s7[4 * r + 3] = 0; \
            cu_h2d(st7, s7, 16 * R); k_argmax_step(&cu, R, SC, ld7, N, st7, p7, h7, 1.0f / (T), (LP), (SEED), (TK), (TP)); \
            CK(cuStreamSynchronize(cu.st)); cu_d2h(s7, st7, 16 * R); \
            for (int r = 0; r < R; r++) (o)[la * R + r] = s7[4 * r]; } } while (0)
        double pa[4], pb[4], z = 0, worst = 0; int okd = 1;
        for (int j = 0; j < 4; j++) z += exp(lv[j]);
        for (int j = 0; j < 4; j++) pa[j] = exp(lv[j]) / z;
        z = exp(4) + exp(2); pb[0] = exp(4) / z; pb[1] = exp(2) / z; pb[2] = pb[3] = 0;   // T 0.5: l / T = 4, 2, 0, -2; P 0.1 keeps 2
        for (int pass = 0; pass < 2; pass++) {
            if (pass == 0) DRAW(1.0f, -INFINITY, 1234u, 0, o7); else DRAW(0.5f, logf(0.1f), 1234u, 0, o7);
            int cnt[4] = {0, 0, 0, 0}, other = 0;
            for (int i = 0; i < 4096; i++) { int f = 0; for (int j = 0; j < 4; j++) if (o7[i] == tk[j]) cnt[j]++, f = 1; other += !f; }
            for (int j = 0; j < 4; j++) {
                double p = pass ? pb[j] : pa[j], sd = sqrt(4096 * p * (1 - p)) + 1e-9, zz = fabs(cnt[j] - 4096 * p) / sd;
                if (p == 0 ? cnt[j] != 0 : zz > 4.5) okd = 0;
                if (p > 0 && zz > worst) worst = zz;
            }
            if (other) okd = 0;
            printf("    sample_step T %.1f%s: %d %d %d %d of 4096 (expected %.0f %.0f %.0f %.0f)\n", pass ? 0.5 : 1.0, pass ? " min-p 0.1" : "",
                   cnt[0], cnt[1], cnt[2], cnt[3], 4096 * (pass ? pb[0] : pa[0]), 4096 * (pass ? pb[1] : pa[1]), 4096 * (pass ? pb[2] : pa[2]), 4096 * (pass ? pb[3] : pa[3]));
        }
        DRAW(1.0f, -INFINITY, 1234u, 0, o7); DRAW(1.0f, -INFINITY, 1234u, 0, o7b);
        int same = !memcmp(o7, o7b, 4 * 4096);
        DRAW(1.0f, -INFINITY, 99u, 0, o7b); int dseed = 0; for (int i = 0; i < 4096; i++) dseed += o7[i] != o7b[i];
        DRAW(1.0f, -INFINITY, 1234u, 3, o7b); int dslot = 0; for (int i = 0; i < 4096; i++) dslot += o7[i] != o7b[i];
        // prompt forcing: row 0 at position 5 of a 8-token prompt takes prompt[6] and still writes the sample to hist[6]
        int pr7[8] = {0, 0, 0, 0, 0, 0, 4242, 0}, sf[4] = {0, 5, 0, 8}, hf; cu_h2d(p7, pr7, sizeof pr7); cu_h2d(st7, sf, 16);
        k_argmax_step(&cu, 1, SC, ld7, N, st7, p7, h7, 1.0f, -INFINITY, 1234u, 0, 1.0f); CK(cuStreamSynchronize(cu.st));
        cu_d2h(sf, st7, 16); cu_d2h(&hf, h7 + 4 * 6, 4);
        int okf = sf[0] == 4242 && sf[1] == 6 && (hf == tk[0] || hf == tk[1] || hf == tk[2] || hf == tk[3]);
        // two independent draws from these probabilities differ with probability 1 - sum p^2 = 0.52 (~2,130 of 4,096)
        ok = okd && same && dseed > 1500 && dslot > 1500 && okf;
        printf("    worst |z| %.2f, repeat identical %d, differ: other seed %d, other slot %d of 4096, forcing %d\n", worst, same, dseed, dslot, okf);
        printf("%-34s %s\n", "sample_step (distribution, min-p)", ok ? "ok" : "FAIL"); if (!ok) fails++;
        // top-k / top-p: 10 live tokens per row (the rest -1e30), in descending order. Expected kept set from a host
        // oracle: the shortest prefix holding K tokens or Q of softmax(l / T)'s mass (over every token), extended over
        // ties at the cut, then only the tokens passing min-p; the counts must match softmax(l / T) over that set.
        // Set A: l_j = 0.5 - 0.3 j (keys of both signs, distinct in their top byte). Set B: floats 1 ulp apart below
        // 1.0 with tokens 2 and 3 equal (keys differ only in the last byte: the cut falls in the 4th radix level, at a
        // tie). Min-p off: all 5,000 tokens survive it (the row read again); 1e-6: the 10 live ones (the shared list).
        int tk8[10], okk = 1; float lv8[10];
        for (int j = 0; j < 10; j++) tk8[j] = 37 + 290 * j;
        double cA1[11], cA05[11];   // set A's cumulative masses at T 1 and 0.5 (count n -> mass of the top n)
        for (int t = 0; t < 2; t++) {
            double z = 0, w[10], *c = t ? cA05 : cA1;
            for (int j = 0; j < 10; j++) z += w[j] = exp((-0.3 * j) / (t ? 0.5 : 1.0));
            c[0] = 0; for (int j = 0; j < 10; j++) c[j + 1] = c[j] + w[j] / z;
        }
        const float QA45 = (float)((cA1[4] + cA1[5]) / 2), QA67 = (float)((cA1[6] + cA1[7]) / 2), QB3 = (float)((cA05[3] + cA05[4]) / 2);
        const float OFF = -INFINITY, LIST = logf(1e-6f);
        struct { int set; unsigned k; float q, t, lp; } cs[] = {
            {0, 3, 1, 1, OFF}, {0, 0, QA45, 1, OFF}, {0, 7, QA45, 1, OFF}, {0, 2, QA45, 1, OFF},
            {0, 3, 1, 1, LIST}, {0, 0, QA45, 1, LIST}, {0, 7, QA45, 1, LIST}, {0, 2, QA45, 1, LIST},
            {0, 40, 1, 1, LIST},          // neither cut reached: all kept
            {0, 0, QB3, 0.5f, LIST},      // top-p on the T-scaled masses (4 at T 0.5; at T 1 that Q would keep 6)
            {0, 0, QA67, 1, logf(0.3f)},  // top-p's 7 (Z over every token) cut to min-p's 5
            {1, 3, 1, 1, LIST}, {1, 2, 1, 1, LIST}, {1, 3, 1, 1, OFF}};
        int curset = -1;
        for (unsigned c8 = 0; c8 < sizeof cs / sizeof *cs; c8++) {
            if (cs[c8].set != curset) {
                curset = cs[c8].set;
                for (int j = 0; j < 10; j++) {
                    if (curset == 0) lv8[j] = 0.5f - 0.3f * j;
                    else { uint32_t b = 0x3F7FFFF0u - (uint32_t)j + (j >= 3); memcpy(&lv8[j], &b, 4); }   // 2 and 3 equal
                }
                for (int r = 0; r < R; r++) { for (int i = 0; i < N; i++) l7[(size_t)r * N + i] = -1e30f;
                                              for (int j = 0; j < 10; j++) l7[(size_t)r * N + tk8[j]] = lv8[j]; }
                cu_h2d(ld7, l7, 4 * (size_t)R * N);
            }
            double w[10], z = 0, cum = 0; int n = 10;
            for (int j = 0; j < 10; j++) z += w[j] = exp(((double)lv8[j] - lv8[0]) / cs[c8].t);
            for (int j = 0; j < 10; j++) {
                cum += w[j] / z;
                if ((cs[c8].k && (unsigned)j + 1 >= cs[c8].k) || (cs[c8].q < 1 && cum >= cs[c8].q)) { n = j + 1; break; }
            }
            while (n < 10 && lv8[n] == lv8[n - 1]) n++;   // ties at the cut stay
            int keep[10], nk = 0; double zk = 0, wz = 0;
            volatile float invt = 1.0f / cs[c8].t, th = lv8[0] * invt; th = th + cs[c8].lp;   // the kernel's min-p test
            for (int j = 0; j < 10; j++) { volatile float sj = lv8[j] * invt; keep[j] = j < n && sj >= th; nk += keep[j]; if (keep[j]) zk += w[j]; }
            DRAWK(cs[c8].t, cs[c8].lp, 555u, 0, o7, cs[c8].k, cs[c8].q);
            int cnt8[10] = {0}, other = 0;
            for (int i = 0; i < 4096; i++) { int f = 0; for (int j = 0; j < 10; j++) if (o7[i] == tk8[j]) cnt8[j]++, f = 1; other += !f; }
            for (int j = 0; j < 10; j++) {
                double pj = keep[j] ? w[j] / zk : 0, sd = sqrt(4096 * pj * (1 - pj)) + 1e-9, zz = fabs(cnt8[j] - 4096 * pj) / sd;
                if (pj == 0 ? cnt8[j] != 0 : zz > 4.5) okk = 0;
                if (pj > 0 && zz > wz) wz = zz;
            }
            if (other) okk = 0;
            printf("    set %c %s T %.1f top-k %2u top-p %.4f min-p %-5s: %d %d %d %d %d %d (+%d) of 4096, keep %d, worst |z| %.2f\n",
                   'A' + cs[c8].set, cs[c8].lp == OFF ? "row " : "list", cs[c8].t, cs[c8].k, cs[c8].q,
                   cs[c8].lp == OFF ? "off" : cs[c8].lp == LIST ? "1e-6" : "0.3", cnt8[0], cnt8[1], cnt8[2], cnt8[3], cnt8[4],
                   cnt8[5], cnt8[6] + cnt8[7] + cnt8[8] + cnt8[9], nk, wz);
        }
        printf("%-34s %s\n", "sample_step (top-k, top-p)", okk ? "ok" : "FAIL"); if (!okk) fails++;
        #undef DRAW
        #undef DRAWK
        free(l7); free(s7); free(o7); free(o7b);
    }

    // 9. penalize: 3 rows of 1,000 logits (both signs), windows of 64 and 256 tokens drawn from 40 values (repeats),
    // with -1 and out-of-range slots skipped; bit-exact against a host oracle in llama.cpp's order
    {
        const int N = 1000, RB = 3; int okp = 1;
        for (int wv = 0; wv < 2; wv++) {
            int W = wv ? 256 : 64; float rep = 1.3f, fq = 0.25f, pr = 0.75f;
            float *l = malloc(4 * N * RB), *ref = malloc(4 * N * RB), *got = malloc(4 * N * RB); int *win = malloc(4 * W * RB);
            unsigned r = 12345u + wv;
            for (int i = 0; i < N * RB; i++) { r = r * 1664525u + 1013904223u; l[i] = ((int)(r >> 8) % 20000) / 1000.0f - 10.0f; }
            for (int i = 0; i < W * RB; i++) { r = r * 1664525u + 1013904223u; win[i] = (r >> 16) % 40 * 23; }
            win[0] = -1; win[5] = -1; win[W + 7] = N + 3; win[2 * W + W - 1] = 7 * 23;
            memcpy(ref, l, 4 * N * RB);
            for (int b = 0; b < RB; b++)
                for (int j = 0; j < W; j++) {
                    int t = win[b * W + j], first = 1, c = 0;
                    if (t < 0 || t >= N) continue;
                    for (int k = 0; k < W; k++) { if (win[b * W + k] == t) { c++; if (k < j) first = 0; } }
                    if (!first) continue;
                    volatile float x = ref[b * N + t], y = x > 0 ? x / rep : x * rep, cf = (float)c * fq, s2 = cf + pr;
                    ref[b * N + t] = y - s2;
                }
            CUdeviceptr ld = cu_alloc(4 * N * RB), wd = cu_alloc(4 * W * RB);
            cu_h2d(ld, l, 4 * N * RB); cu_h2d(wd, win, 4 * W * RB);
            k_penalize(&cu, RB, ld, N, wd, W, rep, fq, pr);
            CK(cuStreamSynchronize(cu.st)); cu_d2h(got, ld, 4 * N * RB);
            int changed = 0; for (int i = 0; i < N * RB; i++) changed += l[i] != ref[i];
            if (memcmp(got, ref, 4 * N * RB) || changed < 60) okp = 0;
            printf("    window %3d: %d logits changed, %s\n", W, changed, memcmp(got, ref, 4 * N * RB) ? "differs" : "bit-exact");
            free(l); free(ref); free(got); free(win);
        }
        printf("%-34s %s\n", "penalize (repeat, freq, presence)", okp ? "ok" : "FAIL"); if (!okp) fails++;
    }

    printf("%s: %d failure(s)\n", fails ? "FAILED" : "ALL KERNELS OK", fails);
    return fails != 0;
}
