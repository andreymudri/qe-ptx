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

void cu_init(Cu *cu, const char *ptx) {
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

#define L(f, gx, bx, ...) do { void *a_[] = {__VA_ARGS__}; CK(cuLaunchKernel(cu->f, gx, 1, 1, bx, 1, 1, 0, cu->st, a_, NULL)); } while (0)

void k_embed(Cu *cu, CUdeviceptr w, int nb, CUdeviceptr state, CUdeviceptr y) {
    unsigned n = nb; L(embed_q4k, nb, 256, &w, &state, &y, &n);
}
void k_rmsnorm_q8(Cu *cu, CUdeviceptr x, CUdeviceptr w, int n, float eps, Q8Buf o) {
    unsigned nn = n; L(rmsnorm_q8, 1, 1024, &x, &w, &nn, &eps, &o.q, &o.d, &o.s);
}
void k_q8_act(Cu *cu, int op, CUdeviceptr x, CUdeviceptr y, int n, Q8Buf o) {
    unsigned uo = op, nn = n; L(q8_act, (n + 255) / 256, 256, &uo, &x, &y, &nn, &o.q, &o.d, &o.s);
}
void k_matvec(Cu *cu, int type, CUdeviceptr w, int rows, int cols, Q8Buf x, CUdeviceptr y, int acc) {
    unsigned r = rows, nb = cols / 256, a = acc;
    if (type == GT_Q4_K) L(mv_q4k, (rows + 3) / 4, 128, &w, &x.q, &x.d, &x.s, &y, &r, &nb, &a);
    else if (type == GT_Q6_K) L(mv_q6k, (rows + 3) / 4, 128, &w, &x.q, &x.d, &x.s, &y, &r, &nb, &a);
    else { fprintf(stderr, "k_matvec: type %d\n", type); exit(1); }
}
void k_qk_norm_rope(Cu *cu, CUdeviceptr q, CUdeviceptr k, CUdeviceptr v, CUdeviceptr qn, CUdeviceptr kn,
                    CUdeviceptr rope, CUdeviceptr state, CUdeviceptr kc, CUdeviceptr vc, float eps, int nh, int nkv) {
    unsigned a = nh, b = nkv;
    L(qk_norm_rope, nh + nkv, 32, &q, &k, &v, &qn, &kn, &rope, &state, &kc, &vc, &eps, &a, &b);
}
void k_attn(Cu *cu, CUdeviceptr q, CUdeviceptr kc, CUdeviceptr vc, CUdeviceptr state, CUdeviceptr out,
            int nh, int nkv, float scale) {
    unsigned a = nkv, g = nh / nkv; L(attn_decode, nh, 256, &q, &kc, &vc, &state, &out, &a, &g, &scale);
}
void k_argmax_step(Cu *cu, CUdeviceptr logits, int n, CUdeviceptr state, CUdeviceptr prompt, CUdeviceptr hist) {
    unsigned nn = n; L(argmax_step, 1, 1024, &logits, &nn, &state, &prompt, &hist);
}
