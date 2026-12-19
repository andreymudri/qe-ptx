#include "cu.h"
#include "quant.h"
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <pthread.h>
#include <unistd.h>
#include <stdint.h>
#include <sys/mman.h>

void cu_check(CUresult r, const char *what, const char *file, int line) {
    if (r == CUDA_SUCCESS) return;
    const char *s = "?"; cuGetErrorString(r, &s);
    fprintf(stderr, "%s:%d %s -> %s\n", file, line, what, s); exit(1);
}

// All transfers go through cu_stream and are synchronous: the compute stream is non-blocking, so
// legacy-stream copies (which may return before the DMA lands) would race with kernels.
static CUstream cu_stream;
#define QE_NCNT 4096   // ordmv split-K counters: row blocks of 128 rows

void cu_init(Cu *cu, const char *ptx, const char *ptx_mma, const char *ptx_mv) { cu_ctx(cu); cu_modules(cu, ptx, ptx_mma, ptx_mv); }
void cu_use(Cu *cu) { CK(cuCtxSetCurrent(cu->ctx)); cu_stream = cu->st; }
void cu_ctx(Cu *cu) {
    cu->kv8 = 0; cu->emb6 = 0; cu->attn_w2 = 0; cu->attn_r2 = 0; cu->asc = 0; cu->fa = 0; cu->faw = 0;
    CK(cuInit(0)); CUdevice dev; CK(cuDeviceGet(&dev, 0));
    CK(cuCtxCreate(&cu->ctx, NULL, 0, dev));
    // no kernel uses printf or device malloc, and only attn_prefill_r2_long(_kv8) local memory (ptxas: 32/40-byte stack
    // frames, past ctx 8,176; the driver grows the reservation at their first launch): drop the reservations (-34 MiB)
    CK(cuCtxSetLimit(CU_LIMIT_STACK_SIZE, 0)); CK(cuCtxSetLimit(CU_LIMIT_PRINTF_FIFO_SIZE, 0)); CK(cuCtxSetLimit(CU_LIMIT_MALLOC_HEAP_SIZE, 0));
    CK(cuStreamCreate(&cu->st, CU_STREAM_NON_BLOCKING));
    cu_stream = cu->st;
    cu->set = 0;
    for (int i = 0; i < 2; i++) CK(cuEventCreate(&cu->evf[i], CU_EVENT_DISABLE_TIMING));
    for (int i = 0; i < 4; i++) { CK(cuStreamCreate(&cu->st2[i], CU_STREAM_NON_BLOCKING)); CK(cuEventCreate(&cu->evj[i], CU_EVENT_DISABLE_TIMING)); }
}
// a second engine in src's context: its kernels and modules, its own streams, events, workspace and counters
void cu_ctx_share(Cu *cu, const Cu *src) {
    *cu = *src;
    cu->kv8 = 0; cu->emb6 = 0; cu->attn_w2 = 0; cu->attn_r2 = 0; cu->asc = 0; cu->fa = 0; cu->faw = 0; cu->leaf = 0;
    CK(cuCtxSetCurrent(cu->ctx));
    CK(cuStreamCreate(&cu->st, CU_STREAM_NON_BLOCKING));
    cu_stream = cu->st;
    cu->set = 0;
    for (int i = 0; i < 2; i++) CK(cuEventCreate(&cu->evf[i], CU_EVENT_DISABLE_TIMING));
    for (int i = 0; i < 4; i++) { CK(cuStreamCreate(&cu->st2[i], CU_STREAM_NON_BLOCKING)); CK(cuEventCreate(&cu->evj[i], CU_EVENT_DISABLE_TIMING)); }
    cu->ws = cu_alloc(cu->ws_bytes);
    cu->cnt = cu_alloc(4 * QE_NCNT); CK(cuMemsetD32(cu->cnt, 0, QE_NCNT));
}
void cu_modules(Cu *cu, const char *ptx, const char *ptx_mma, const char *ptx_mv) {
    char log[16384] = {0};
    CUjit_option o[] = {CU_JIT_ERROR_LOG_BUFFER, CU_JIT_ERROR_LOG_BUFFER_SIZE_BYTES, CU_JIT_OPTIMIZATION_LEVEL};
    void *v[] = {log, (void *)(size_t)sizeof log, (void *)(size_t)4};
    CUresult r = cuModuleLoadDataEx(&cu->mod, ptx, 3, o, v);
    if (r != CUDA_SUCCESS) { fprintf(stderr, "PTX JIT failed:\n%s\n", log); exit(1); }
#define F(f) CK(cuModuleGetFunction(&cu->f, cu->mod, #f))
    F(embed_q4k); F(embed_q6k); F(rmsnorm_q8); F(q8_act); F(qk_norm_rope); F(attn_decode); F(argmax_step); F(sample_step); F(penalize); F(mask_logits); F(qk_norm_rope_kv8); F(attn_decode_kv8); F(attn_rope); F(attn_decode_w2); F(attn_prefill_r2w2); F(attn_prefill_r2w2_kv8);
    F(attn_decode_w1); F(attn_decode_kv8_w1); F(attn_decode_leaf_w1); F(attn_prefill_r2); F(attn_prefill_r2_kv8);
    F(attn_decode_long); F(attn_decode_kv8_long); F(attn_decode_leaf_long); F(attn_prefill_r2_long); F(attn_prefill_r2_long_kv8);
    F(attn_fa); F(attn_fa_kv8); F(attn_fa_w); F(attn_fa_w_kv8); F(attn_fa_comb); F(qk_norm_rope_kv4); F(attn_fa_kv4); F(attn_fa_w_kv4);
    CK(cuFuncSetAttribute(cu->attn_prefill_r2, CU_FUNC_ATTRIBUTE_MAX_DYNAMIC_SHARED_SIZE_BYTES, 65536));
    CK(cuFuncSetAttribute(cu->attn_prefill_r2_kv8, CU_FUNC_ATTRIBUTE_MAX_DYNAMIC_SHARED_SIZE_BYTES, 65536));
    CK(cuFuncSetAttribute(cu->attn_decode_w2, CU_FUNC_ATTRIBUTE_MAX_DYNAMIC_SHARED_SIZE_BYTES, 65536));
    CK(cuFuncSetAttribute(cu->attn_decode_w1, CU_FUNC_ATTRIBUTE_MAX_DYNAMIC_SHARED_SIZE_BYTES, 65536));
    CK(cuFuncSetAttribute(cu->attn_decode_kv8_w1, CU_FUNC_ATTRIBUTE_MAX_DYNAMIC_SHARED_SIZE_BYTES, 65536));
    CK(cuFuncSetAttribute(cu->attn_decode_leaf_w1, CU_FUNC_ATTRIBUTE_MAX_DYNAMIC_SHARED_SIZE_BYTES, 65536));
    CK(cuFuncSetAttribute(cu->attn_prefill_r2w2, CU_FUNC_ATTRIBUTE_MAX_DYNAMIC_SHARED_SIZE_BYTES, 65536));
    CK(cuFuncSetAttribute(cu->attn_prefill_r2w2_kv8, CU_FUNC_ATTRIBUTE_MAX_DYNAMIC_SHARED_SIZE_BYTES, 65536)); F(qk_norm_rope_leaf); F(attn_decode_leaf);
#undef F
    r = cuModuleLoadDataEx(&cu->mod_mma, ptx_mma, 3, o, v);
    if (r != CUDA_SUCCESS) { fprintf(stderr, "PTX JIT (mma) failed:\n%s\n", log); exit(1); }
    const int nts[3] = {1, 2, 4};   // 8, 16, 32 tokens (64: two 32-token launches)
    for (int i = 0; i < 3; i++) {
        char n[32];
        for (int k = 0; k < 2; k++) {
            snprintf(n, sizeof n, "gemm_q%dk_nt%d", k ? 6 : 4, nts[i]); CK(cuModuleGetFunction(&cu->gemm[k][i], cu->mod_mma, n));
            CUdeviceptr g; size_t gs; strcat(n, "_rows");
            CK(cuModuleGetGlobal(&g, &gs, cu->mod_mma, n)); CK(cuMemcpyDtoH(&cu->gemm_rows[k][i], g, sizeof(unsigned)));
        }
    }
    for (int i = 0; i < 3; i++) {
        char n[32]; snprintf(n, sizeof n, "gemm_gu_nt%d", 1 << i); CK(cuModuleGetFunction(&cu->gemm_gu[i], cu->mod_mma, n));
    }
    CK(cuModuleGetFunction(&cu->splitk_reduce, cu->mod_mma, "splitk_reduce"));
    r = cuModuleLoadDataEx(&cu->mod_mv, ptx_mv, 3, o, v);
    if (r != CUDA_SUCCESS) { fprintf(stderr, "PTX JIT (mv) failed:\n%s\n", log); exit(1); }
    for (int k = 0; k < 2; k++) {
        CK(cuModuleGetFunction(&cu->repack_il[k], cu->mod_mv, k ? "repack_q6k_il" : "repack_q4k_il"));
        for (int i = 0; i < 3; i++) {
            char n[32]; snprintf(n, sizeof n, "ordmv_q%dk_t%d", k ? 6 : 4, 1 << i); CK(cuModuleGetFunction(&cu->ordmv[k][i], cu->mod_mv, n));
            if (!k) { snprintf(n, sizeof n, "ordmv_mix_t%d", 1 << i); CK(cuModuleGetFunction(&cu->ordmv_mix[i], cu->mod_mv, n)); }
            if (!k) { snprintf(n, sizeof n, "ordmv_gu_t%d", 1 << i); CK(cuModuleGetFunction(&cu->ordmv_gu[i], cu->mod_mv, n)); }
            if (!k && !i) CK(cuModuleGetFunction(&cu->ordmv_mixn, cu->mod_mv, "ordmv_mixn_t1"));
            if (!k && !i) CK(cuModuleGetFunction(&cu->ordmv_gun, cu->mod_mv, "ordmv_gun_t1"));
        }
    }
    cu->ws_bytes = (size_t)4 << 20;    // split-K partials: split * ntok * rows floats; max over the model's shapes = 4 MiB
    cu->ws = cu_alloc(cu->ws_bytes);
    cu->cnt = cu_alloc(4 * QE_NCNT); CK(cuMemsetD32(cu->cnt, 0, QE_NCNT));
}

CUdeviceptr cu_alloc(size_t n) {
    CUdeviceptr d; CK(cuMemAlloc(&d, n)); CK(cuMemsetD8Async(d, 0, n, cu_stream)); CK(cuStreamSynchronize(cu_stream)); return d;
}
void cu_h2d(CUdeviceptr d, const void *h, size_t n) { CK(cuMemcpyHtoDAsync(d, h, n, cu_stream)); CK(cuStreamSynchronize(cu_stream)); }
void cu_d2h(void *h, CUdeviceptr d, size_t n) { CK(cuMemcpyDtoHAsync(h, d, n, cu_stream)); CK(cuStreamSynchronize(cu_stream)); }

Q8Buf cu_q8_alloc(int n) { Q8Buf b = {cu_alloc(n), cu_alloc(n / 32 * 4), cu_alloc(n / 32 * 4)}; return b; }

// GGML Q4_K / Q6_K blocks -> the interleaved layout of tools/gen_ma/gen_ord (host version of repack_*_il)
static void il_offsets(size_t i, size_t nb, size_t *u, size_t *r) { size_t row = i / nb, b = i % nb; *u = (row >> 5) * nb + b; *r = row & 31; }
static void repack_host(const GTensor *t, uint8_t *h) {
    size_t nbk = t->nbytes / (t->type == GT_Q4_K ? 144 : sizeof(BlockQ6K)), nb = (size_t)t->dims[0] / 256;
    for (size_t i = 0; i < nbk; i++) {
        size_t u, r; il_offsets(i, nb, &u, &r);
        if (t->type == GT_Q4_K) {
            const uint8_t *s = t->data + i * 144;
            for (int c = 0; c < 9; c++) memcpy(h + u * 4608 + c * 512 + r * 16, s + 16 * c, 16);
        } else {
            const BlockQ6K *b = (const BlockQ6K *)t->data + i;
            uint8_t *ql = h, *qh = h + nbk * 128, *sc = qh + nbk * 64, *dd = sc + nbk * 16;
            for (int c = 0; c < 8; c++) memcpy(ql + u * 4096 + c * 512 + r * 16, b->ql + 16 * c, 16);
            for (int c = 0; c < 4; c++) memcpy(qh + u * 2048 + c * 512 + r * 16, b->qh + 16 * c, 16);
            memcpy(sc + u * 512 + r * 16, b->scales, 16); memcpy(dd + u * 64 + r * 2, &b->d, 2);
        }
    }
}
static int is_il(const GTensor *t) { return (t->type == GT_Q4_K || t->type == GT_Q6_K) && t->ndim == 2 && t->dims[1] % 32 == 0; }
CUdeviceptr cu_upload_tensor(const GTensor *t) {
    CUdeviceptr d = cu_alloc(t->nbytes);
    cu_h2d(d, t->data, t->nbytes);
    return d;
}
CUdeviceptr cu_upload_weight(const GTensor *t) {
    if (!is_il(t)) return cu_upload_tensor(t);
    CUdeviceptr d = cu_alloc(t->nbytes);
    uint8_t *h = malloc(t->nbytes); repack_host(t, h);
    cu_h2d(d, h, t->nbytes); free(h);
    return d;
}

#define L(f, gx, gy, bx, ...) do { void *a_[] = {__VA_ARGS__}; CK(cuLaunchKernel(cu->f, gx, gy, 1, bx, 1, 1, 0, cu->st, a_, NULL)); } while (0)

void k_embed(Cu *cu, int B, CUdeviceptr w, int nb, CUdeviceptr state, CUdeviceptr y) {
    unsigned n = nb;
    if (cu->emb6) L(embed_q6k, nb, B, 256, &w, &state, &y, &n); else L(embed_q4k, nb, B, 256, &w, &state, &y, &n);
}
void k_rmsnorm_q8(Cu *cu, int B, CUdeviceptr x, CUdeviceptr w, int n, float eps, Q8Buf o) {
    if (n > 4096 || n % 32) { fprintf(stderr, "k_rmsnorm_q8: n = %d (needs n <= 4096, n %% 32 == 0)\n", n); exit(1); }
    unsigned nn = n; L(rmsnorm_q8, 1, B, 1024, &x, &w, &nn, &eps, &o.q, &o.d, &o.s);
}
void k_q8_act(Cu *cu, int B, int op, CUdeviceptr x, CUdeviceptr y, int n, Q8Buf o) {
    unsigned uo = op, nn = n; L(q8_act, (n + 255) / 256, B, 256, &uo, &x, &y, &nn, &o.q, &o.d, &o.s);
}
void k_qk_norm_rope(Cu *cu, int B, int ctx, CUdeviceptr q, CUdeviceptr k, CUdeviceptr v, CUdeviceptr qn, CUdeviceptr kn,
                    CUdeviceptr rope, CUdeviceptr state, CUdeviceptr kc, CUdeviceptr vc, float eps, int nh, int nkv) {
    unsigned a = nh, b = nkv, c = ctx;
    if (cu->kv8 == 2) L(qk_norm_rope_kv4, nh + nkv, B, 32, &q, &k, &v, &qn, &kn, &rope, &state, &kc, &vc, &eps, &a, &b, &c);
    else if (cu->kv8) L(qk_norm_rope_kv8, nh + nkv, B, 32, &q, &k, &v, &qn, &kn, &rope, &state, &kc, &vc, &eps, &a, &b, &c);
    else if (cu->leaf) L(qk_norm_rope_leaf, nh + nkv, B, 32, &q, &k, &v, &qn, &kn, &rope, &state, &kc, &vc, &eps, &a, &b, &c);
    else L(qk_norm_rope, nh + nkv, B, 32, &q, &k, &v, &qn, &kn, &rope, &state, &kc, &vc, &eps, &a, &b, &c);
}
void k_attn(Cu *cu, int B, int ctx, CUdeviceptr q, CUdeviceptr kc, CUdeviceptr vc, CUdeviceptr state, CUdeviceptr out,
            int nh, int nkv, float scale, const Q8Buf *oq) {
    unsigned a = nkv, g = nh / nkv, c = ctx, c4 = (c + 3) & ~3u;
    CUdeviceptr zq = 0, xq = oq ? oq->q : zq, xd = oq ? oq->d : zq, xs = oq ? oq->s : zq;
    // past ctx 8,176 (engine.h QE_CTX_SHARED; or QE_ATTNLONG=1): the scores in global memory, same arithmetic
    if (cu->kv8 == 2 && !cu->fa) { fprintf(stderr, "k_attn: the --kv4 cache (4-bit V) needs the tensor-core attention\n"); exit(1); }
    if (cu->fa) {   // chunk partials, then their combine (and the q8 output) in chunk order
        if (nh != 4 * (int)nkv) { fprintf(stderr, "attn_fa: needs 4 query heads per kv head\n"); exit(1); }
        unsigned rows = B, nch = (c + 2047) / 2048;   // groups of 32 64-position chunks, one partial each
        void *args[] = {&q, &kc, &vc, &state, &cu->asc, &a, &scale, &c, &rows, &nch};
        if (cu->faw)
            CK(cuLaunchKernel(cu->kv8 == 2 ? cu->attn_fa_w_kv4 : cu->kv8 ? cu->attn_fa_w_kv8 : cu->attn_fa_w, nch, (B + 31) / 32, nkv, 256, 1, 1, 0, cu->st, args, NULL));
        else
            CK(cuLaunchKernel(cu->kv8 == 2 ? cu->attn_fa_kv4 : cu->kv8 ? cu->attn_fa_kv8 : cu->attn_fa, nch, (B + 3) / 4, nkv, 256, 1, 1, 0, cu->st, args, NULL));
        void *cargs[] = {&cu->asc, &state, &out, &nch, &xq, &xd, &xs};
        CK(cuLaunchKernel(cu->attn_fa_comb, nh, B, 1, 128, 1, 1, 0, cu->st, cargs, NULL));
        return;
    }
    if (cu->asc) {
        if (cu->attn_r2) {   // prefill and speculative steps: two rows per CTA, red | part in 8,320 B of shared memory
            unsigned rows = B; void *args[] = {&q, &kc, &vc, &state, &out, &a, &g, &scale, &c, &xq, &xd, &xs, &rows, &cu->asc};
            CK(cuLaunchKernel(cu->kv8 ? cu->attn_prefill_r2_long_kv8 : cu->attn_prefill_r2_long, nh, (B + 1) / 2, 1, 256, 1, 1, 8320, cu->st, args, NULL));
            return;
        }
        void *args[] = {&q, &kc, &vc, &state, &out, &a, &g, &scale, &c, &xq, &xd, &xs, &cu->asc};
        CUfunction f = cu->kv8 ? cu->attn_decode_kv8_long : cu->leaf ? cu->attn_decode_leaf_long : cu->attn_decode_long;
        CK(cuLaunchKernel(f, nh, B, 1, 256, 1, 1, 0, cu->st, args, NULL));
        return;
    }
    int r2 = cu->attn_r2 && 2 * (128 + 8 * c4) <= 65536, w2 = cu->attn_w2 && 2 * (4160 + 4 * c4) <= 65536;
    // ctx 4,081-8,176: two rows of one head per CTA; prefill keeps the two-heads kernel while it fits (ctx <= 7,152:
    // 6,720-token prefill 11.66 s vs 11.93 s), speculative steps take this one (decode at ctx 6,800: 59.9 -> 68.7 tok/s)
    if (cu->attn_r2 && !r2 && !w2 && 128 + 8 * c4 <= 65536) {
        unsigned rows = B; void *args[] = {&q, &kc, &vc, &state, &out, &a, &g, &scale, &c, &xq, &xd, &xs, &rows};
        CK(cuLaunchKernel(cu->kv8 ? cu->attn_prefill_r2_kv8 : cu->attn_prefill_r2, nh, (B + 1) / 2, 1, 256, 1, 1, 128 + 8 * c4, cu->st, args, NULL));
        return;
    }
    // past ctx 4,096 (the static score arrays): the same kernels with dynamic shared memory sized for ctx
    // (tools/gen_attnw.py, W = 1; 4160 + 4 ctx' bytes, ctx <= QE_CTX_MAX)
    void *args1[] = {&q, &kc, &vc, &state, &out, &a, &g, &scale, &c, &xq, &xd, &xs};
    if (cu->kv8 && !r2) {
        if (c > 4096) CK(cuLaunchKernel(cu->attn_decode_kv8_w1, nh, B, 1, 256, 1, 1, 4160 + 4 * c4, cu->st, args1, NULL));
        else L(attn_decode_kv8, nh, B, 256, &q, &kc, &vc, &state, &out, &a, &g, &scale, &c, &xq, &xd, &xs);
    }
    else if (r2) {   // (int8 cache: attn_prefill_r2w2_kv8)
        // two rows x two heads (of a kv group) per CTA: the rows share every K/V load, the heads share them through L1
        // (tools/gen_attnr.py); shared memory 2 * (128 + max(8 ctx', 8192)) bytes, so ctx <= 4,080
        unsigned rows = B, sm = 8 * ((c + 3) & ~3u); sm = 2 * (128 + (sm > 8192 ? sm : 8192));
        void *args[] = {&q, &kc, &vc, &state, &out, &a, &g, &scale, &c, &xq, &xd, &xs, &rows};
        CK(cuLaunchKernel(cu->kv8 ? cu->attn_prefill_r2w2_kv8 : cu->attn_prefill_r2w2, nh / 2, (B + 1) / 2, 1, 512, 1, 1, sm, cu->st, args, NULL));
    }
    else if (w2) {   // two heads of a group per CTA, shared memory sized for ctx (2 (4160 + 4 ctx') B; tools/gen_attnw.py)
        void *args[] = {&q, &kc, &vc, &state, &out, &a, &g, &scale, &c, &xq, &xd, &xs};
        CK(cuLaunchKernel(cu->attn_decode_w2, nh / 2, B, 1, 512, 1, 1, 2 * (4160 + 4 * ((c + 3) & ~3u)), cu->st, args, NULL));
    }
    else if (c > 4096) CK(cuLaunchKernel(cu->leaf ? cu->attn_decode_leaf_w1 : cu->attn_decode_w1, nh, B, 1, 256, 1, 1, 4160 + 4 * c4, cu->st, args1, NULL));
    else if (cu->leaf) L(attn_decode_leaf, nh, B, 256, &q, &kc, &vc, &state, &out, &a, &g, &scale, &c, &xq, &xd, &xs);
    else L(attn_decode, nh, B, 256, &q, &kc, &vc, &state, &out, &a, &g, &scale, &c, &xq, &xd, &xs);
}
void k_attn_rope(Cu *cu, int B, int ctx, CUdeviceptr q, CUdeviceptr k, CUdeviceptr v, CUdeviceptr qn, CUdeviceptr kn,
                 CUdeviceptr rope, CUdeviceptr state, CUdeviceptr kc, CUdeviceptr vc, float eps, int nh, int nkv, float scale,
                 const Q8Buf *oq, CUdeviceptr out) {
    unsigned a = nkv, g = nh / nkv, c = ctx, h = nh;
    CUdeviceptr xq = oq->q, xd = oq->d, xs = oq->s;
    // attn_decode's parameters, then qk_norm_rope's
    L(attn_rope, nh, B, 256, &q, &kc, &vc, &state, &out, &a, &g, &scale, &c, &xq, &xd, &xs,
      &q, &k, &v, &qn, &kn, &rope, &state, &kc, &vc, &eps, &h, &a, &c);
}
void k_penalize(Cu *cu, int B, CUdeviceptr logits, int n, CUdeviceptr win, int w, float rep, float freq, float pres) {
    unsigned nn = n, ww = w;
    L(penalize, B, 1, 256, &logits, &nn, &win, &ww, &rep, &freq, &pres);
}
void k_mask_logits(Cu *cu, int B, CUdeviceptr logits, int n, CUdeviceptr bits) {
    unsigned nn = n;
    L(mask_logits, (nn + 255) / 256, B, 256, &logits, &nn, &bits);
}
void k_argmax_step(Cu *cu, int B, int ctx, CUdeviceptr logits, int n, CUdeviceptr state, CUdeviceptr prompt, CUdeviceptr hist,
                   float invt, float lminp, unsigned seed, unsigned topk, float topp) {
    unsigned nn = n, c = ctx;
    if (invt > 0) L(sample_step, B, 1, 1024, &logits, &nn, &state, &prompt, &hist, &c, &invt, &lminp, &seed, &topk, &topp);
    else L(argmax_step, B, 1, 1024, &logits, &nn, &state, &prompt, &hist, &c);
}

Q8Buf q8_at(Q8Buf b, int n, int t) {
    Q8Buf r = {b.q + (size_t)t * n, b.d + (size_t)t * (n / 32) * 4, b.s + (size_t)t * (n / 32) * 4};
    return r;
}

// split-K: >= 128 GEMM CTAs of 64 rows and <= 16 blocks per slice (the matvecs stage a slice in shared memory).
// q/o 4096x4096: 2, k/v 1024x4096: 8, gate/up 12288x4096: 1, down 4096x12288: 4, output: 1.
int split_for(int rows, int nb) {
    // K <= 1,024 (Qwen3-0.6B's q/k/v/gate/up; no 8B shape): no split, so gate/up fuse (ffn_gu) and no reduce runs
    // (0.6B decode 547 -> 624 tok/s)
    if (nb <= 4) return 1;
    int split = 1;
    while ((nb + split - 1) / split > 16 || (rows / 64 * split < 128 && split * 2 <= nb)) split *= 2;
    int kc = (nb + split - 1) / split;
    return (nb + kc - 1) / kc;
}
static void reduce(Cu *cu, int split, int n, CUdeviceptr y, unsigned acc) {
    unsigned nn = n, ns = split;
    void *ra[] = {&cu->ws, &y, &nn, &ns, &acc};
    CK(cuLaunchKernel(cu->splitk_reduce, (nn + 255) / 256, 1, 1, 256, 1, 1, 0, cu->st, ra, NULL));
}
void k_matvec_nt(Cu *cu, int type, CUdeviceptr w, int rows, int cols, int ntok, Q8Buf x, CUdeviceptr y, int acc) {
    if (rows % 128 || rows / 128 > QE_NCNT || cols % 256 || (type != GT_Q4_K && type != GT_Q6_K)) { fprintf(stderr, "k_matvec_nt: bad shape/type\n"); exit(1); }
    unsigned r = rows, nb = cols / 256, a = acc;
    int split = split_for(rows, nb); unsigned kc = (nb + split - 1) / split;
    for (int t0 = 0; t0 < ntok;) {
        int T = ntok - t0 >= 4 ? 4 : ntok - t0 >= 2 ? 2 : 1, i = T == 4 ? 2 : T == 2 ? 1 : 0;
        Q8Buf xt = q8_at(x, cols, t0);
        CUdeviceptr yt = y + (size_t)t0 * rows * 4;
        if ((size_t)split * T * rows * 4 > cu->ws_bytes) { fprintf(stderr, "k_matvec_nt: workspace too small\n"); exit(1); }
        // split-K: partials in cu->ws, summed in slice order by the row block's last CTA (as splitk_reduce does)
        void *args[] = {&w, &xt.q, &xt.d, &xt.s, &yt, &r, &nb, &a, &kc, &cu->ws, &cu->cnt};
        CK(cuLaunchKernel(cu->ordmv[type == GT_Q6_K][i], rows / 128, split, 1, 128, 1, 1, 0, cu->st, args, NULL));
        t0 += T;
    }
}
// n <= 3 Q4_K / Q6_K matvecs (acc = 0) on the same x in one launch (ordmv_mix): segment g's CTAs follow g-1's, each with
// its own split (split_for), workspace third and counters, so every y equals k_matvec_nt's bit for bit. With xf != 0
// (ntok = 1, cols <= 4096) x is rmsnorm_q8(xf, nw, eps), computed by every CTA (ordmv_mixn, bit-identical to k_rmsnorm_q8).
static void multi(Cu *cu, int n, int ntok, int cols, Q8Buf x, CUdeviceptr xf, CUdeviceptr nw, float eps, const int *type,
                  const CUdeviceptr *w, const int *rows, const CUdeviceptr *y) {
    if (xf && (ntok != 1 || cols > 4096)) { fprintf(stderr, "k_matvec_multi_norm: ntok 1, cols <= 4096\n"); exit(1); }
    unsigned nb = cols / 256, a = 0, ctas = 0;
    for (int g = 0; g < n; g++) if (type[g] != GT_Q4_K && type[g] != GT_Q6_K) { fprintf(stderr, "k_matvec_multi: bad type\n"); exit(1); }
    const int np = 9;   // parameters per segment
    struct { CUdeviceptr w, y, ws, cnt; unsigned rows, kc, ny, nrb, ty; } sg[3];
    for (int t0 = 0; t0 < ntok;) {
        int T = ntok - t0 >= 4 ? 4 : ntok - t0 >= 2 ? 2 : 1, i = T == 4 ? 2 : T == 2 ? 1 : 0;
        Q8Buf xt = q8_at(x, cols, t0);
        void *args[5 + 9 * 3] = {&xt.q, &xt.d, &xt.s, &nb, &a};
        if (xf) { args[0] = &xf; args[1] = &nw; args[2] = &eps; }
        ctas = 0;
        for (int g = 0; g < 3; g++) {
            int split = g < n ? split_for(rows[g], nb) : 1;
            if (g < n && (rows[g] % 128 || rows[g] / 128 > QE_NCNT / 3 || (size_t)split * T * rows[g] * 4 > cu->ws_bytes / 3)) {
                fprintf(stderr, "k_matvec_multi: bad shape\n"); exit(1);
            }
            sg[g].w = g < n ? w[g] : 0; sg[g].y = g < n ? y[g] + (size_t)t0 * rows[g] * 4 : 0;
            sg[g].ws = cu->ws + g * (cu->ws_bytes / 3 & ~(size_t)255); sg[g].cnt = cu->cnt + 4 * (size_t)g * (QE_NCNT / 3);
            sg[g].rows = g < n ? rows[g] : 0; sg[g].kc = (nb + split - 1) / split; sg[g].ny = split; sg[g].nrb = g < n ? rows[g] / 128 : 0;
            ctas += sg[g].ny * sg[g].nrb;
            sg[g].ty = g < n && type[g] == GT_Q6_K;
            void **p = args + 5 + np * g;
            p[0] = &sg[g].w; p[1] = &sg[g].y; p[2] = &sg[g].ws; p[3] = &sg[g].cnt; p[4] = &sg[g].rows; p[5] = &sg[g].kc; p[6] = &sg[g].ny; p[7] = &sg[g].nrb;
            p[8] = &sg[g].ty;
        }
        CK(cuLaunchKernel(xf ? cu->ordmv_mixn : cu->ordmv_mix[i], ctas, 1, 1, 128, 1, 1, 0, cu->st, args, NULL));
        t0 += T;
    }
}
void k_matvec_multi(Cu *cu, int n, int ntok, int cols, Q8Buf x, const int *type, const CUdeviceptr *w, const int *rows, const CUdeviceptr *y) {
    multi(cu, n, ntok, cols, x, 0, 0, 0, type, w, rows, y);
}
void k_matvec_multi_norm(Cu *cu, int n, int cols, CUdeviceptr x, CUdeviceptr nw, float eps, const int *type, const CUdeviceptr *w,
                         const int *rows, const CUdeviceptr *y) {
    Q8Buf none = {0, 0, 0};
    multi(cu, n, 1, cols, none, x, nw, eps, type, w, rows, y);
}
// h = q8(silu(Wg x) * (Wu x)) for ntok tokens (ordmv_gu); bit-identical to two k_matvec_nt + k_q8_act op 1
void k_ffn_gu(Cu *cu, int ntok, CUdeviceptr wg, CUdeviceptr wu, int F, int D, Q8Buf x, Q8Buf h) {
    unsigned nb = D / 256, r = F, z = 0; CUdeviceptr nul = 0;
    if (F % 128 || D % 256 || split_for(F, nb) != 1) { fprintf(stderr, "k_ffn_gu: bad shape\n"); exit(1); }
    for (int t0 = 0; t0 < ntok;) {
        int T = ntok - t0 >= 4 ? 4 : ntok - t0 >= 2 ? 2 : 1, i = T == 4 ? 2 : T == 2 ? 1 : 0;
        Q8Buf xt = q8_at(x, D, t0), ht = q8_at(h, F, t0);
        void *args[] = {&wg, &xt.q, &xt.d, &xt.s, &ht.q, &r, &nb, &z, &nb, &nul, &nul, &wu, &ht.d, &ht.s};
        CK(cuLaunchKernel(cu->ordmv_gu[i], F / 128, 1, 1, 128, 1, 1, 0, cu->st, args, NULL));
        t0 += T;
    }
}
// k_ffn_gu for one token on rmsnorm_q8(xf, nw, eps), every CTA normalizing x itself (ordmv_gun; bit-identical to
// k_rmsnorm_q8 + k_ffn_gu; D <= 4096)
void k_ffn_gu_norm(Cu *cu, CUdeviceptr wg, CUdeviceptr wu, int F, int D, CUdeviceptr xf, CUdeviceptr nw, float eps, Q8Buf h) {
    unsigned nb = D / 256, r = F, z = 0; CUdeviceptr nul = 0;
    if (F % 128 || D % 256 || D > 4096 || split_for(F, nb) != 1) { fprintf(stderr, "k_ffn_gu_norm: bad shape\n"); exit(1); }
    void *args[] = {&wg, &xf, &nw, &eps, &h.q, &r, &nb, &z, &nb, &nul, &nul, &wu, &h.d, &h.s};
    CK(cuLaunchKernel(cu->ordmv_gun, F / 128, 1, 1, 128, 1, 1, 0, cu->st, args, NULL));
}
void k_matvec(Cu *cu, int type, CUdeviceptr w, int rows, int cols, Q8Buf x, CUdeviceptr y, int acc) {
    k_matvec_nt(cu, type, w, rows, cols, 1, x, y, acc);
}
void k_gemm_gu(Cu *cu, CUdeviceptr wg, CUdeviceptr wu, int F, int D, int ntok, Q8Buf x, Q8Buf h) {
    int i = ntok == 8 ? 0 : ntok == 16 ? 1 : ntok == 32 ? 2 : -1;
    unsigned r = F, nb = D / 256, a = 0, kc = nb;
    if (i < 0 || F % 64 || D % 256 || split_for(F, nb) != 1) { fprintf(stderr, "k_gemm_gu: bad shape\n"); exit(1); }
    void *args[] = {&wg, &x.q, &x.d, &x.s, &h.q, &r, &nb, &a, &kc, &wu, &h.d, &h.s};
    CK(cuLaunchKernel(cu->gemm_gu[i], F / 64, 1, 1, 256, 1, 1, 0, cu->st, args, NULL));
}
void k_gemm(Cu *cu, int type, CUdeviceptr w, int rows, int cols, int ntok, Q8Buf x, CUdeviceptr y, int acc) {
    if (ntok == 64) {   // two 32-token GEMMs (the same bits): B = 64 1179-1196 -> 1272-1285 tok/s, 48 889-908 -> 958-977
        k_gemm(cu, type, w, rows, cols, 32, x, y, acc);
        Q8Buf x2 = {x.q + (size_t)32 * cols, x.d + (size_t)32 * cols / 32 * 4, x.s + (size_t)32 * cols / 32 * 4};
        k_gemm(cu, type, w, rows, cols, 32, x2, y + (size_t)32 * rows * 4, acc);
        return;
    }
    int i = ntok == 8 ? 0 : ntok == 16 ? 1 : ntok == 32 ? 2 : -1;
    int rc = (int)cu->gemm_rows[type == GT_Q6_K][i < 0 ? 0 : i];
    if (i < 0 || rows % rc || (type != GT_Q4_K && type != GT_Q6_K)) { fprintf(stderr, "k_gemm: bad shape/type\n"); exit(1); }
    unsigned r = rows, nb = cols / 256, a = acc;
    // split-K partials go to a workspace and are summed in split order by splitk_reduce (deterministic, unlike float
    // atomics); the split depends on the shape only, so k_matvec_nt sums in the same order
    int split = split_for(rows, nb);
    unsigned kc = (nb + split - 1) / split;
    CUdeviceptr dst = y;
    if (split > 1) {
        if ((size_t)split * ntok * rows * 4 > cu->ws_bytes) { fprintf(stderr, "k_gemm: workspace too small\n"); exit(1); }
        dst = cu->ws;
    }
    void *args[] = {&w, &x.q, &x.d, &x.s, &dst, &r, &nb, &a, &kc};
    CK(cuLaunchKernel(cu->gemm[type == GT_Q6_K][i], rows / rc, split, 1, 256, 1, 1, 0, cu->st, args, NULL));
    if (split > 1) reduce(cu, split, ntok * rows, y, a);
}

// ---------------- pinned host memory on transparent huge pages ----------------
// cuMemHostAlloc(350 MB) takes 0.154 s under a driver-wide lock; faulting 2 MB THP pages ourselves and then
// cuMemHostRegister takes 0.036 + 0.005 s (measured), and only the register step holds the lock.
void *cu_thp_alloc(size_t n) {
    size_t A = (size_t)2 << 20, len = (n + A - 1) / A * A;
    uint8_t *p = mmap(NULL, len + A, PROT_READ | PROT_WRITE, MAP_PRIVATE | MAP_ANONYMOUS, -1, 0);
    if (p == MAP_FAILED) { perror("mmap"); exit(1); }
    uint8_t *q = (uint8_t *)(((uintptr_t)p + A - 1) & ~(uintptr_t)(A - 1));
    madvise(q, len, MADV_HUGEPAGE);
    return q;
}
void cu_thp_pin(void *p, size_t n, int devmap) {
    size_t A = (size_t)2 << 20, len = (n + A - 1) / A * A;
    for (size_t o = 0; o < len; o += 4096) ((volatile uint8_t *)p)[o] |= 0;   // fault in (no-op on already touched pages)
    CK(cuMemHostRegister(p, len, devmap ? CU_MEMHOSTREGISTER_DEVICEMAP : 0));
}

// ---------------- bulk upload ----------------
// Worker threads pread 2 MB chunks of the file, in file order, (page cache -> pinned buffer: no page faults, no mmap faults)
// and stream them to the device with async copies on their own stream, so reads overlap PCIe DMA.
// Q4_K / Q6_K weight chunks land in a per-worker device scratch and repack_q{4,6}k_il scatter them into the interleaved layout.
#define UP_CHUNK ((size_t)2 << 20)
#define UP_NBUF 4
typedef struct { const UpJob *j; size_t b0, b1; } UpChunk;
// Completion marks: worker w records evc/evk[w*G + k] (its copy / repack stream) once it has issued all its chunks of
// group k-1 (k = group + 1), then publishes pub[w] = k + 1 (marks done). Chunks are claimed in file order, so with non-decreasing
// groups that is when it claims a chunk of a later group (or runs out); each mark covers all earlier work of its stream.
struct UpRun {
    Cu *cu; int fd; const uint8_t *base; UpChunk *ch; int nch, next; pthread_mutex_t mu; pthread_cond_t cv;
    int nth, wid, G, mono; int pub[16]; CUevent *evc, *evk; pthread_t th[16];
};
typedef struct UpRun UpCtx;

static void read_full(int fd, void *dst, size_t n, size_t off) {
    size_t got = 0;
    while (got < n) { ssize_t r = pread(fd, (uint8_t *)dst + got, n - got, off + got); if (r <= 0) { perror("pread"); exit(1); } got += r; }
}

static void up_publish(UpCtx *u, int w, int k, CUstream s, CUstream sk) {
    CK(cuEventRecord(u->evc[w * u->G + k], s)); CK(cuEventRecord(u->evk[w * u->G + k], sk));
    pthread_mutex_lock(&u->mu); u->pub[w] = k + 1; pthread_cond_broadcast(&u->cv); pthread_mutex_unlock(&u->mu);
}
static void *up_worker(void *arg) {
    UpCtx *u = arg;
    pthread_mutex_lock(&u->mu); int w = u->wid++; pthread_mutex_unlock(&u->mu);
    int done = 0;   // groups (k) published so far
    CK(cuCtxSetCurrent(u->cu->ctx));
    // copies on s, repacks on sk: a copy never queues behind a repack kernel, so the DMA engine stays busy
    // (one stream for both: 11.8 GB/s; split: see docs/REPORT.md). ev[b]: copy out of buf[b] done (host reuse);
    // kev[b]: repack out of scr[b] done (the next copy into scr[b] waits for it on the device).
    CUstream s, sk; CK(cuStreamCreate(&s, CU_STREAM_NON_BLOCKING)); CK(cuStreamCreate(&sk, CU_STREAM_NON_BLOCKING));
    void *buf[UP_NBUF]; CUevent ev[UP_NBUF], kev[UP_NBUF]; CUdeviceptr scr[UP_NBUF] = {0};
    for (int i = 0; i < UP_NBUF; i++) {
        buf[i] = cu_thp_alloc(UP_CHUNK); cu_thp_pin(buf[i], UP_CHUNK, 0);
        CK(cuEventCreate(&ev[i], CU_EVENT_DISABLE_TIMING)); CK(cuEventRecord(ev[i], s));
        CK(cuEventCreate(&kev[i], CU_EVENT_DISABLE_TIMING)); CK(cuEventRecord(kev[i], sk));
    }
    for (int k = 0;; k++) {
        pthread_mutex_lock(&u->mu); int i = u->next++; pthread_mutex_unlock(&u->mu);
        if (i >= u->nch) break;
        const UpChunk *c = &u->ch[i]; const GTensor *t = c->j->t; size_t n = c->b1 - c->b0;
        if (u->mono) while (done < c->j->group + 1) up_publish(u, w, done++, s, sk);
        int b = k % UP_NBUF;
        CK(cuEventSynchronize(ev[b]));   // the previous copy out of this buffer has finished
        read_full(u->fd, buf[b], n, (size_t)(t->data - u->base) + c->b0);
        if (!is_il(t)) {
            CK(cuMemcpyHtoDAsync(c->j->dst + c->b0, buf[b], n, s));
        } else {
            if (!scr[b]) CK(cuMemAlloc(&scr[b], UP_CHUNK));
            CK(cuStreamWaitEvent(s, kev[b], 0));   // the previous repack out of scr[b] has finished
            CK(cuMemcpyHtoDAsync(scr[b], buf[b], n, s));
            CK(cuEventRecord(ev[b], s)); CK(cuStreamWaitEvent(sk, ev[b], 0));
            CUdeviceptr dst = c->j->dst;
            int q6 = t->type == GT_Q6_K; size_t bs = q6 ? sizeof(BlockQ6K) : 144;
            unsigned nbk = (unsigned)(t->nbytes / bs), nb = (unsigned)(t->dims[0] / 256), i0 = (unsigned)(c->b0 / bs), m = (unsigned)(n / bs);
            void *a4[] = {&scr[b], &dst, &nb, &i0, &m}, *a6[] = {&scr[b], &dst, &nbk, &nb, &i0, &m};
            CK(cuLaunchKernel(u->cu->repack_il[q6], (m + 127) / 128, 1, 1, 128, 1, 1, 0, sk, q6 ? a6 : a4, NULL));
            CK(cuEventRecord(kev[b], sk));
            continue;
        }
        CK(cuEventRecord(ev[b], s));
    }
    while (done < u->G) up_publish(u, w, done++, s, sk);
    CK(cuStreamSynchronize(s)); CK(cuStreamSynchronize(sk));
    for (int i = 0; i < UP_NBUF; i++) {   // the staging buffers go back to the system (RSS: 8 MB per worker)
        CK(cuMemHostUnregister(buf[i])); munmap(buf[i], UP_CHUNK); CK(cuEventDestroy(ev[i])); CK(cuEventDestroy(kev[i])); if (scr[i]) CK(cuMemFree(scr[i]));
    }
    CK(cuStreamDestroy(s)); CK(cuStreamDestroy(sk));
    return NULL;
}

static const uint8_t *up_base;
static int up_cmp(const void *x, const void *y) {
    const UpChunk *a = x, *b = y;
    size_t oa = (size_t)(a->j->t->data - up_base) + a->b0, ob = (size_t)(b->j->t->data - up_base) + b->b0;
    return oa < ob ? -1 : oa > ob;
}
UpRun *cu_upload_start(Cu *cu, int fd, const uint8_t *base, const UpJob *jobs, int n, int threads, int ngroups) {
    if (threads > 16) threads = 16;
    if (threads < 1) threads = 1;
    int cap = 0; for (int i = 0; i < n; i++) cap += (int)(jobs[i].t->nbytes / (UP_CHUNK / 2)) + 2;
    UpRun *u = calloc(1, sizeof *u);
    *u = (UpRun){cu, fd, base, malloc(sizeof(UpChunk) * cap), 0, 0, PTHREAD_MUTEX_INITIALIZER, PTHREAD_COND_INITIALIZER};
    for (int i = 0; i < n; i++) {
        const GTensor *t = jobs[i].t;
        size_t unit = !is_il(t) ? 4096 : t->type == GT_Q6_K ? sizeof(BlockQ6K) : 144, step = UP_CHUNK / unit * unit;
        for (size_t b = 0; b < t->nbytes; b += step)
            u->ch[u->nch++] = (UpChunk){&jobs[i], b, b + step < t->nbytes ? b + step : t->nbytes};
    }
    up_base = base; qsort(u->ch, u->nch, sizeof(UpChunk), up_cmp);   // file order: cold reads stay sequential (1.81 -> 1.53 s)
    u->nth = threads; u->G = ngroups + 1; u->mono = 1;
    for (int i = 0; i < u->nch; i++) {
        int g = u->ch[i].j->group;
        if (g < -1 || g >= ngroups || (i && g < u->ch[i - 1].j->group)) u->mono = 0;
    }
    u->evc = malloc(sizeof(CUevent) * threads * u->G); u->evk = malloc(sizeof(CUevent) * threads * u->G);
    for (int i = 0; i < threads * u->G; i++) {
        CK(cuEventCreate(&u->evc[i], CU_EVENT_DISABLE_TIMING)); CK(cuEventCreate(&u->evk[i], CU_EVENT_DISABLE_TIMING));
    }
    for (int i = 0; i < threads; i++) pthread_create(&u->th[i], NULL, up_worker, u);
    return u;
}
void cu_upload_wait_group(UpRun *u, int g, CUstream st) {
    int k = u->mono ? g + 1 : u->G - 1;
    if (k >= u->G) k = u->G - 1;
    pthread_mutex_lock(&u->mu);
    for (;;) { int ok = u->wid == u->nth; for (int w = 0; w < u->nth && ok; w++) ok = u->pub[w] >= k + 1; if (ok) break; pthread_cond_wait(&u->cv, &u->mu); }
    pthread_mutex_unlock(&u->mu);
    for (int w = 0; w < u->nth; w++) { CK(cuStreamWaitEvent(st, u->evc[w * u->G + k], 0)); CK(cuStreamWaitEvent(st, u->evk[w * u->G + k], 0)); }
}
void cu_upload_finish(UpRun *u) {
    for (int i = 0; i < u->nth; i++) pthread_join(u->th[i], NULL);
    for (int i = 0; i < u->nth * u->G; i++) { CK(cuEventDestroy(u->evc[i])); CK(cuEventDestroy(u->evk[i])); }
    free(u->evc); free(u->evk); free(u->ch); free(u);
}
void cu_upload_all(Cu *cu, int fd, const uint8_t *base, const UpJob *jobs, int n, int threads) {
    cu_upload_finish(cu_upload_start(cu, fd, base, jobs, n, threads, 0));
}
