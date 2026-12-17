#include "cu.h"
#include "quant.h"
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

void cu_check(CUresult r, const char *what, const char *file, int line) {
    if (r == CUDA_SUCCESS) return;
    const char *s = "?"; cuGetErrorString(r, &s);
    fprintf(stderr, "%s:%d %s -> %s\n", file, line, what, s); exit(1);
}

// All transfers go through cu_stream and are synchronous: the compute stream is non-blocking, so
// legacy-stream copies (which may return before the DMA lands) would race with kernels.
static CUstream cu_stream;

void cu_init(Cu *cu, const char *ptx, const char *ptx_mma) {
    CK(cuInit(0)); CUdevice dev; CK(cuDeviceGet(&dev, 0));
    CK(cuCtxCreate(&cu->ctx, NULL, 0, dev));
    CK(cuStreamCreate(&cu->st, CU_STREAM_NON_BLOCKING));
    cu_stream = cu->st;
    char log[16384] = {0};
    CUjit_option o[] = {CU_JIT_ERROR_LOG_BUFFER, CU_JIT_ERROR_LOG_BUFFER_SIZE_BYTES, CU_JIT_OPTIMIZATION_LEVEL};
    void *v[] = {log, (void *)(size_t)sizeof log, (void *)(size_t)4};
    CUresult r = cuModuleLoadDataEx(&cu->mod, ptx, 3, o, v);
    if (r != CUDA_SUCCESS) { fprintf(stderr, "PTX JIT failed:\n%s\n", log); exit(1); }
#define F(f) CK(cuModuleGetFunction(&cu->f, cu->mod, #f))
    F(embed_q4k); F(rmsnorm_q8); F(q8_act); F(qk_norm_rope); F(attn_decode); F(argmax_step);
    CK(cuModuleGetFunction(&cu->mv_q4k, cu->mod, "matvec_q4k"));
    CK(cuModuleGetFunction(&cu->mv_q6k, cu->mod, "matvec_q6k"));
#undef F
    r = cuModuleLoadDataEx(&cu->mod_mma, ptx_mma, 3, o, v);
    if (r != CUDA_SUCCESS) { fprintf(stderr, "PTX JIT (mma) failed:\n%s\n", log); exit(1); }
    const int nts[4] = {1, 2, 4, 8};
    for (int i = 0; i < 4; i++) {
        char n[32];
        snprintf(n, sizeof n, "gemm_q4k_nt%d", nts[i]); CK(cuModuleGetFunction(&cu->gemm[0][i], cu->mod_mma, n));
        snprintf(n, sizeof n, "gemm_q6k_nt%d", nts[i]); CK(cuModuleGetFunction(&cu->gemm[1][i], cu->mod_mma, n));
    }
    CK(cuModuleGetFunction(&cu->splitk_reduce, cu->mod_mma, "splitk_reduce"));
    cu->ws_bytes = (size_t)64 << 20;   // split-K partials: split * ntok * rows floats
    cu->ws = cu_alloc(cu->ws_bytes);
}

CUdeviceptr cu_alloc(size_t n) {
    CUdeviceptr d; CK(cuMemAlloc(&d, n)); CK(cuMemsetD8Async(d, 0, n, cu_stream)); CK(cuStreamSynchronize(cu_stream)); return d;
}
void cu_h2d(CUdeviceptr d, const void *h, size_t n) { CK(cuMemcpyHtoDAsync(d, h, n, cu_stream)); CK(cuStreamSynchronize(cu_stream)); }
void cu_d2h(void *h, CUdeviceptr d, size_t n) { CK(cuMemcpyDtoHAsync(h, d, n, cu_stream)); CK(cuStreamSynchronize(cu_stream)); }

Q8Buf cu_q8_alloc(int n) { Q8Buf b = {cu_alloc(n), cu_alloc(n / 32 * 4), cu_alloc(n / 32 * 4)}; return b; }

CUdeviceptr cu_upload_tensor(const GTensor *t) {
    CUdeviceptr d = cu_alloc(t->nbytes);
    if (t->type != GT_Q6_K) { cu_h2d(d, t->data, t->nbytes); return d; }
    size_t nbk = t->nbytes / sizeof(BlockQ6K);
    uint8_t *h = malloc(t->nbytes);
    uint8_t *ql = h, *qh = h + nbk * 128, *sc = qh + nbk * 64, *dd = sc + nbk * 16;
    const BlockQ6K *b = (const BlockQ6K *)t->data;
    for (size_t i = 0; i < nbk; i++) {
        memcpy(ql + i * 128, b[i].ql, 128); memcpy(qh + i * 64, b[i].qh, 64);
        memcpy(sc + i * 16, b[i].scales, 16); memcpy(dd + i * 2, &b[i].d, 2);
    }
    cu_h2d(d, h, t->nbytes); free(h);
    return d;
}

#define L(f, gx, gy, bx, ...) do { void *a_[] = {__VA_ARGS__}; CK(cuLaunchKernel(cu->f, gx, gy, 1, bx, 1, 1, 0, cu->st, a_, NULL)); } while (0)

void k_embed(Cu *cu, int B, CUdeviceptr w, int nb, CUdeviceptr state, CUdeviceptr y) {
    unsigned n = nb; L(embed_q4k, nb, B, 256, &w, &state, &y, &n);
}
void k_rmsnorm_q8(Cu *cu, int B, CUdeviceptr x, CUdeviceptr w, int n, float eps, Q8Buf o) {
    unsigned nn = n; L(rmsnorm_q8, 1, B, 1024, &x, &w, &nn, &eps, &o.q, &o.d, &o.s);
}
void k_q8_act(Cu *cu, int B, int op, CUdeviceptr x, CUdeviceptr y, int n, Q8Buf o) {
    unsigned uo = op, nn = n; L(q8_act, (n + 255) / 256, B, 256, &uo, &x, &y, &nn, &o.q, &o.d, &o.s);
}
void k_matvec(Cu *cu, int type, CUdeviceptr w, int rows, int cols, Q8Buf x, CUdeviceptr y, int acc) {
    unsigned r = rows, nb = cols / 256, a = acc;
    if (type == GT_Q4_K) L(mv_q4k, (rows + 3) / 4, 1, 128, &w, &x.q, &x.d, &x.s, &y, &r, &nb, &a);
    else if (type == GT_Q6_K) L(mv_q6k, (rows + 3) / 4, 1, 128, &w, &x.q, &x.d, &x.s, &y, &r, &nb, &a);
    else { fprintf(stderr, "k_matvec: type %d\n", type); exit(1); }
}
void k_qk_norm_rope(Cu *cu, int B, int ctx, CUdeviceptr q, CUdeviceptr k, CUdeviceptr v, CUdeviceptr qn, CUdeviceptr kn,
                    CUdeviceptr rope, CUdeviceptr state, CUdeviceptr kc, CUdeviceptr vc, float eps, int nh, int nkv) {
    unsigned a = nh, b = nkv, c = ctx;
    L(qk_norm_rope, nh + nkv, B, 32, &q, &k, &v, &qn, &kn, &rope, &state, &kc, &vc, &eps, &a, &b, &c);
}
void k_attn(Cu *cu, int B, int ctx, CUdeviceptr q, CUdeviceptr kc, CUdeviceptr vc, CUdeviceptr state, CUdeviceptr out,
            int nh, int nkv, float scale) {
    unsigned a = nkv, g = nh / nkv, c = ctx; L(attn_decode, nh, B, 256, &q, &kc, &vc, &state, &out, &a, &g, &scale, &c);
}
void k_argmax_step(Cu *cu, int B, int ctx, CUdeviceptr logits, int n, CUdeviceptr state, CUdeviceptr prompt, CUdeviceptr hist) {
    unsigned nn = n, c = ctx; L(argmax_step, B, 1, 1024, &logits, &nn, &state, &prompt, &hist, &c);
}

Q8Buf q8_at(Q8Buf b, int n, int t) {
    Q8Buf r = {b.q + (size_t)t * n, b.d + (size_t)t * (n / 32) * 4, b.s + (size_t)t * (n / 32) * 4};
    return r;
}

void k_gemm(Cu *cu, int type, CUdeviceptr w, int rows, int cols, int ntok, Q8Buf x, CUdeviceptr y, int acc) {
    int i = ntok == 8 ? 0 : ntok == 16 ? 1 : ntok == 32 ? 2 : ntok == 64 ? 3 : -1;
    if (i < 0 || rows % 64 || (type != GT_Q4_K && type != GT_Q6_K)) { fprintf(stderr, "k_gemm: bad shape/type\n"); exit(1); }
    unsigned r = rows, nb = cols / 256, a = acc;
    // split-K so that every SM has enough warps in flight (>= 16 CTAs/SM for ntok<=8, >= 4 otherwise; tuned on test_gemm). Partials go to a
    // workspace and are summed in split order by splitk_reduce: deterministic, unlike float atomics.
    int ctas = rows / 64, split = 1;
    while (ctas * split < 34 * (ntok <= 8 ? 16 : 4) && split * 2 <= (int)nb) split *= 2;
    unsigned kc = (nb + split - 1) / split;
    split = (nb + kc - 1) / kc;
    CUdeviceptr dst = y;
    if (split > 1) {
        if ((size_t)split * ntok * rows * 4 > cu->ws_bytes) { fprintf(stderr, "k_gemm: workspace too small\n"); exit(1); }
        dst = cu->ws;
    }
    void *args[] = {&w, &x.q, &x.d, &x.s, &dst, &r, &nb, &a, &kc};
    CK(cuLaunchKernel(cu->gemm[type == GT_Q6_K][i], rows / 64, split, 1, 256, 1, 1, 0, cu->st, args, NULL));
    if (split > 1) {
        unsigned n = ntok * rows, ns = split;
        void *ra[] = {&cu->ws, &y, &n, &ns, &a};
        CK(cuLaunchKernel(cu->splitk_reduce, (n + 255) / 256, 1, 1, 256, 1, 1, 0, cu->st, ra, NULL));
    }
}
