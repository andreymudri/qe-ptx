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

#ifndef QE_GU_WARPS
#define QE_GU_WARPS 8   // ffn_gu CTA warps: tools/gen_mv.py GU_WARPS, encoded in the kernel name
#endif
void cu_init(Cu *cu, const char *ptx, const char *ptx_mma, const char *ptx_mv) {
    cu->kv8 = 0;
    CK(cuInit(0)); CUdevice dev; CK(cuDeviceGet(&dev, 0));
    CK(cuCtxCreate(&cu->ctx, NULL, 0, dev));
    // no kernel uses local memory, printf or device malloc (ptxas: 0-byte stack frames): drop their reservations (-34 MiB)
    CK(cuCtxSetLimit(CU_LIMIT_STACK_SIZE, 0)); CK(cuCtxSetLimit(CU_LIMIT_PRINTF_FIFO_SIZE, 0)); CK(cuCtxSetLimit(CU_LIMIT_MALLOC_HEAP_SIZE, 0));
    CK(cuStreamCreate(&cu->st, CU_STREAM_NON_BLOCKING));
    cu_stream = cu->st;
    char log[16384] = {0};
    CUjit_option o[] = {CU_JIT_ERROR_LOG_BUFFER, CU_JIT_ERROR_LOG_BUFFER_SIZE_BYTES, CU_JIT_OPTIMIZATION_LEVEL};
    void *v[] = {log, (void *)(size_t)sizeof log, (void *)(size_t)4};
    CUresult r = cuModuleLoadDataEx(&cu->mod, ptx, 3, o, v);
    if (r != CUDA_SUCCESS) { fprintf(stderr, "PTX JIT failed:\n%s\n", log); exit(1); }
#define F(f) CK(cuModuleGetFunction(&cu->f, cu->mod, #f))
    F(repack_q6k); F(embed_q4k); F(rmsnorm_q8); F(q8_act); F(qk_norm_rope); F(attn_decode); F(argmax_step); F(qk_norm_rope_kv8); F(attn_decode_kv8);
    CK(cuModuleGetFunction(&cu->mv_q4k, cu->mod, "matvec_q4k"));
    CK(cuModuleGetFunction(&cu->mv_q6k, cu->mod, "matvec_q6k"));
#undef F
    r = cuModuleLoadDataEx(&cu->mod_mma, ptx_mma, 3, o, v);
    if (r != CUDA_SUCCESS) { fprintf(stderr, "PTX JIT (mma) failed:\n%s\n", log); exit(1); }
    const int nts[4] = {1, 2, 4, 8};
    for (int i = 0; i < 4; i++) {
        char n[32];
        for (int k = 0; k < 2; k++) {
            snprintf(n, sizeof n, "gemm_q%dk_nt%d", k ? 6 : 4, nts[i]); CK(cuModuleGetFunction(&cu->gemm[k][i], cu->mod_mma, n));
            CUdeviceptr g; size_t gs; strcat(n, "_rows");
            CK(cuModuleGetGlobal(&g, &gs, cu->mod_mma, n)); CK(cuMemcpyDtoH(&cu->gemm_rows[k][i], g, sizeof(unsigned)));
        }
    }
    CK(cuModuleGetFunction(&cu->splitk_reduce, cu->mod_mma, "splitk_reduce"));
    r = cuModuleLoadDataEx(&cu->mod_mv, ptx_mv, 3, o, v);
    if (r != CUDA_SUCCESS) { fprintf(stderr, "PTX JIT (mv) failed:\n%s\n", log); exit(1); }
    for (int i = 0; i < 4; i++) {
        char n[32];
        snprintf(n, sizeof n, "matvec_q4k_nt%d", 1 << i); CK(cuModuleGetFunction(&cu->mvn[0][i], cu->mod_mv, n));
        snprintf(n, sizeof n, "matvec_q6k_nt%d", 1 << i); CK(cuModuleGetFunction(&cu->mvn[1][i], cu->mod_mv, n));
    }
    {   // the warp count is in the kernel name, so a launcher/generator mismatch fails here instead of corrupting smem
        char n[32]; snprintf(n, sizeof n, "ffn_gu_q4k_w%d", QE_GU_WARPS); CK(cuModuleGetFunction(&cu->ffn_gu, cu->mod_mv, n));
    }
    CK(cuModuleGetFunction(&cu->mv3[0], cu->mod_mv, "matvec3_444"));
    CK(cuModuleGetFunction(&cu->mv3[1], cu->mod_mv, "matvec3_446"));
    cu->ws_bytes = (size_t)4 << 20;    // split-K partials: split * ntok * rows floats; max over the model's shapes = 4 MiB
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
    if (n > 4096 || n % 32) { fprintf(stderr, "k_rmsnorm_q8: n = %d (needs n <= 4096, n %% 32 == 0)\n", n); exit(1); }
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
void k_ffn_gu(Cu *cu, CUdeviceptr wg, CUdeviceptr wu, int rows, int cols, Q8Buf x, Q8Buf o) {
    unsigned nb = cols / 256;
    L(ffn_gu, rows / 32, 1, 32 * QE_GU_WARPS, &wg, &wu, &x.q, &x.d, &x.s, &o.q, &o.d, &o.s, &nb);
}
void k_matvec3(Cu *cu, int type2, CUdeviceptr w0, CUdeviceptr y0, int r0, CUdeviceptr w1, CUdeviceptr y1, int r1,
               CUdeviceptr w2, CUdeviceptr y2, int r2, int cols, Q8Buf x) {
    unsigned a = r0, b = r1, c = r2, nb = cols / 256, c1 = r0 / 4, c2 = c1 + r1 / 4;
    void *args[] = {&w0, &y0, &a, &w1, &y1, &b, &w2, &y2, &c, &x.q, &x.d, &x.s, &nb, &c1, &c2};
    CK(cuLaunchKernel(cu->mv3[type2 == GT_Q6_K], c2 + r2 / 4, 1, 1, 128, 1, 1, 0, cu->st, args, NULL));
}
void k_qk_norm_rope(Cu *cu, int B, int ctx, CUdeviceptr q, CUdeviceptr k, CUdeviceptr v, CUdeviceptr qn, CUdeviceptr kn,
                    CUdeviceptr rope, CUdeviceptr state, CUdeviceptr kc, CUdeviceptr vc, float eps, int nh, int nkv) {
    unsigned a = nh, b = nkv, c = ctx;
    if (cu->kv8) L(qk_norm_rope_kv8, nh + nkv, B, 32, &q, &k, &v, &qn, &kn, &rope, &state, &kc, &vc, &eps, &a, &b, &c);
    else L(qk_norm_rope, nh + nkv, B, 32, &q, &k, &v, &qn, &kn, &rope, &state, &kc, &vc, &eps, &a, &b, &c);
}
void k_attn(Cu *cu, int B, int ctx, CUdeviceptr q, CUdeviceptr kc, CUdeviceptr vc, CUdeviceptr state, CUdeviceptr out,
            int nh, int nkv, float scale, const Q8Buf *oq) {
    unsigned a = nkv, g = nh / nkv, c = ctx;
    CUdeviceptr zq = 0, xq = oq ? oq->q : zq, xd = oq ? oq->d : zq, xs = oq ? oq->s : zq;
    if (cu->kv8) L(attn_decode_kv8, nh, B, 256, &q, &kc, &vc, &state, &out, &a, &g, &scale, &c, &xq, &xd, &xs);
    else L(attn_decode, nh, B, 256, &q, &kc, &vc, &state, &out, &a, &g, &scale, &c, &xq, &xd, &xs);
}
void k_argmax_step(Cu *cu, int B, int ctx, CUdeviceptr logits, int n, CUdeviceptr state, CUdeviceptr prompt, CUdeviceptr hist) {
    unsigned nn = n, c = ctx; L(argmax_step, B, 1, 1024, &logits, &nn, &state, &prompt, &hist, &c);
}

Q8Buf q8_at(Q8Buf b, int n, int t) {
    Q8Buf r = {b.q + (size_t)t * n, b.d + (size_t)t * (n / 32) * 4, b.s + (size_t)t * (n / 32) * 4};
    return r;
}

#ifndef QE_MV1_ROWS
#define QE_MV1_ROWS 1
#endif
static const int QE_MV_ROWS[4] = {QE_MV1_ROWS, 4, 8, 4};   // rows per warp for 1, 2, 4, 8 tokens (tools/gen_mv.py ROWS)
void k_matvec_nt(Cu *cu, int type, CUdeviceptr w, int rows, int cols, int ntok, Q8Buf x, CUdeviceptr y, int acc) {
    int i = ntok == 1 ? 0 : ntok == 2 ? 1 : ntok == 4 ? 2 : 3, nt = 1 << i;
    if (ntok % nt || rows % (4 * QE_MV_ROWS[i]) || (type != GT_Q4_K && type != GT_Q6_K)) { fprintf(stderr, "k_matvec_nt: bad shape\n"); exit(1); }
    unsigned r = rows, nb = cols / 256, a = acc, ng = ntok / nt;
    void *args[] = {&w, &x.q, &x.d, &x.s, &y, &r, &nb, &a, &ng};
    CK(cuLaunchKernel(cu->mvn[type == GT_Q6_K][i], (rows / (4 * QE_MV_ROWS[i])) * ng, 1, 1, 128, 1, 1, 0, cu->st, args, NULL));
}
void k_gemm(Cu *cu, int type, CUdeviceptr w, int rows, int cols, int ntok, Q8Buf x, CUdeviceptr y, int acc) {
    int i = ntok == 8 ? 0 : ntok == 16 ? 1 : ntok == 32 ? 2 : ntok == 64 ? 3 : -1;
    int rc = (int)cu->gemm_rows[type == GT_Q6_K][i < 0 ? 0 : i];
    if (i < 0 || rows % rc || (type != GT_Q4_K && type != GT_Q6_K)) { fprintf(stderr, "k_gemm: bad shape/type\n"); exit(1); }
    unsigned r = rows, nb = cols / 256, a = acc;
    // split-K so that every SM has enough warps in flight (>= 16 CTAs/SM for ntok<=8, >= 4 otherwise; tuned on test_gemm). Partials go to a
    // workspace and are summed in split order by splitk_reduce: deterministic, unlike float atomics.
    int ctas = rows / rc, split = 1;
    while (ctas * split < 34 * (ntok <= 8 ? 16 : 4) && split * 2 <= (int)nb) split *= 2;
    unsigned kc = (nb + split - 1) / split;
    split = (nb + kc - 1) / kc;
    CUdeviceptr dst = y;
    if (split > 1) {
        if ((size_t)split * ntok * rows * 4 > cu->ws_bytes) { fprintf(stderr, "k_gemm: workspace too small\n"); exit(1); }
        dst = cu->ws;
    }
    void *args[] = {&w, &x.q, &x.d, &x.s, &dst, &r, &nb, &a, &kc};
    CK(cuLaunchKernel(cu->gemm[type == GT_Q6_K][i], rows / rc, split, 1, 256, 1, 1, 0, cu->st, args, NULL));
    if (split > 1) {
        unsigned n = ntok * rows, ns = split;
        void *ra[] = {&cu->ws, &y, &n, &ns, &a};
        CK(cuLaunchKernel(cu->splitk_reduce, (n + 255) / 256, 1, 1, 256, 1, 1, 0, cu->st, ra, NULL));
    }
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
// Q6_K chunks land in a per-worker device scratch and repack_q6k scatters them into the SoA layout.
#define UP_CHUNK ((size_t)2 << 20)
#define UP_NBUF 4
typedef struct { const UpJob *j; size_t b0, b1; } UpChunk;
typedef struct { Cu *cu; int fd; const uint8_t *base; UpChunk *ch; int nch, next; pthread_mutex_t mu; } UpCtx;

static void read_full(int fd, void *dst, size_t n, size_t off) {
    size_t got = 0;
    while (got < n) { ssize_t r = pread(fd, (uint8_t *)dst + got, n - got, off + got); if (r <= 0) { perror("pread"); exit(1); } got += r; }
}

static void *up_worker(void *arg) {
    UpCtx *u = arg;
    CK(cuCtxSetCurrent(u->cu->ctx));
    CUstream s; CK(cuStreamCreate(&s, CU_STREAM_NON_BLOCKING));
    void *buf[UP_NBUF]; CUevent ev[UP_NBUF]; CUdeviceptr scr[UP_NBUF] = {0};
    for (int i = 0; i < UP_NBUF; i++) { buf[i] = cu_thp_alloc(UP_CHUNK); cu_thp_pin(buf[i], UP_CHUNK, 0); CK(cuEventCreate(&ev[i], CU_EVENT_DISABLE_TIMING)); CK(cuEventRecord(ev[i], s)); }
    for (int k = 0;; k++) {
        pthread_mutex_lock(&u->mu); int i = u->next++; pthread_mutex_unlock(&u->mu);
        if (i >= u->nch) break;
        const UpChunk *c = &u->ch[i]; const GTensor *t = c->j->t; size_t n = c->b1 - c->b0;
        int b = k % UP_NBUF;
        CK(cuEventSynchronize(ev[b]));   // the previous copy out of this buffer has finished
        read_full(u->fd, buf[b], n, (size_t)(t->data - u->base) + c->b0);
        if (t->type != GT_Q6_K) {
            CK(cuMemcpyHtoDAsync(c->j->dst + c->b0, buf[b], n, s));
        } else {
            if (!scr[b]) CK(cuMemAlloc(&scr[b], UP_CHUNK));
            CK(cuMemcpyHtoDAsync(scr[b], buf[b], n, s));
            CUdeviceptr dst = c->j->dst;
            unsigned nbk = (unsigned)(t->nbytes / sizeof(BlockQ6K)), i0 = (unsigned)(c->b0 / sizeof(BlockQ6K)), m = (unsigned)(n / sizeof(BlockQ6K));
            void *a[] = {&scr[b], &dst, &nbk, &i0, &m};
            CK(cuLaunchKernel(u->cu->repack_q6k, (m + 127) / 128, 1, 1, 128, 1, 1, 0, s, a, NULL));
        }
        CK(cuEventRecord(ev[b], s));
    }
    CK(cuStreamSynchronize(s));
    for (int i = 0; i < UP_NBUF; i++) { CK(cuMemHostUnregister(buf[i])); CK(cuEventDestroy(ev[i])); if (scr[i]) CK(cuMemFree(scr[i])); }
    CK(cuStreamDestroy(s));
    return NULL;
}

static const uint8_t *up_base;
static int up_cmp(const void *x, const void *y) {
    const UpChunk *a = x, *b = y;
    size_t oa = (size_t)(a->j->t->data - up_base) + a->b0, ob = (size_t)(b->j->t->data - up_base) + b->b0;
    return oa < ob ? -1 : oa > ob;
}
void cu_upload_all(Cu *cu, int fd, const uint8_t *base, const UpJob *jobs, int n, int threads) {
    int cap = 0; for (int i = 0; i < n; i++) cap += (int)(jobs[i].t->nbytes / (UP_CHUNK / 2)) + 2;
    UpCtx u = {cu, fd, base, malloc(sizeof(UpChunk) * cap), 0, 0, PTHREAD_MUTEX_INITIALIZER};
    for (int i = 0; i < n; i++) {
        const GTensor *t = jobs[i].t;
        size_t unit = t->type == GT_Q6_K ? sizeof(BlockQ6K) : 4096, step = UP_CHUNK / unit * unit;
        for (size_t b = 0; b < t->nbytes; b += step)
            u.ch[u.nch++] = (UpChunk){&jobs[i], b, b + step < t->nbytes ? b + step : t->nbytes};
    }
    up_base = base; qsort(u.ch, u.nch, sizeof(UpChunk), up_cmp);   // file order: cold reads stay sequential (1.81 -> 1.53 s)
    pthread_t th[16]; if (threads > 16) threads = 16;
    for (int i = 0; i < threads; i++) pthread_create(&th[i], NULL, up_worker, &u);
    for (int i = 0; i < threads; i++) pthread_join(th[i], NULL);
    free(u.ch);
}
