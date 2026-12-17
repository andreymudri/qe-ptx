#define _GNU_SOURCE
#include "engine.h"
#include <math.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <pthread.h>
#include <unistd.h>
#include <time.h>

// The PTX kernels, assembled by ptxas at build time (build/*.cubin), are embedded in the binary.
__asm__(".section .rodata\n.balign 8\n.global qe_ptx\nqe_ptx:\n.incbin \"build/kernels.cubin\"\n.byte 0\n"
        ".balign 8\n.global qe_ptx_mma\nqe_ptx_mma:\n.incbin \"build/kernels_mma.cubin\"\n.byte 0\n"
        ".balign 8\n.global qe_ptx_mv\nqe_ptx_mv:\n.incbin \"build/kernels_mv.cubin\"\n.byte 0\n.previous\n");
extern const char qe_ptx[], qe_ptx_mma[], qe_ptx_mv[];

static double now(void) { struct timespec t; clock_gettime(CLOCK_MONOTONIC, &t); return t.tv_sec + t.tv_nsec * 1e-9; }
static const int GRAPH_B[QE_NGRAPH] = {1, 2, 4, 8, 16, 32, 64};
// smallest graph batch >= B (B <= 64)
static int graph_round(int B) { int i = 0; while (i < QE_NGRAPH - 1 && GRAPH_B[i] < B) i++; return GRAPH_B[i]; }

// Weights are sub-allocated from one device arena; uploads are queued and run in bulk (cu_upload_all).
static UpJob up_jobs[512]; static int up_n; static CUdeviceptr up_next;
static void *cu_init_thread(void *a) { Engine *e = a; cu_init(&e->cu, qe_ptx, qe_ptx_mma, qe_ptx_mv); return NULL; }

static CUdeviceptr up(Engine *e, const GTensor *t, int *type) {
    if (type) *type = t->type;
    e->weight_bytes += t->nbytes;
    CUdeviceptr d = up_next; up_next += (t->nbytes + 255) & ~(size_t)255;
    up_jobs[up_n++] = (UpJob){t, d};
    return d;
}

// token_embd -> mapped pinned host memory (a decode step reads one 2.3 KB row of its 350 MB), filled by
// pread on its own thread while the device uploads run
static void *embd_fill(void *a) {
    Engine *e = a; const GTensor *t = e->w.embd;
    CK(cuCtxSetCurrent(e->cu.ctx));
    e->embd_host = cu_thp_alloc(t->nbytes);
    size_t off = (size_t)(t->data - e->g.base), got = 0;
    while (got < t->nbytes) {
        ssize_t r = pread(e->g.fd, (uint8_t *)e->embd_host + got, t->nbytes - got, off + got);
        if (r <= 0) { perror("pread token_embd"); exit(1); }
        got += r;
    }
    cu_thp_pin(e->embd_host, t->nbytes, 1);
    return NULL;
}

// y[B][rows] (+)= W x. B <= 8, or any B when capturing prefill: multi-token matvec (B = 1: 2 rows per warp),
// bit-identical per row to matvec_q4k/q6k in kernels.ptx; otherwise the int8 tensor-core GEMM.
static void mm(Engine *e, int B, int type, CUdeviceptr w, int rows, int cols, CUdeviceptr y, int acc) {
    if (B <= 8 || e->exact) k_matvec_nt(&e->cu, type, w, rows, cols, B, e->hq, y, acc);
    else k_gemm(&e->cu, type, w, rows, cols, B, e->hq, y, acc);
}

// QE_PROFILE: one un-captured step with an event after every launch, summed per kernel kind
static int prof_on, prof_n; static CUevent prof_ev[1024]; static const char *prof_name[1024];
static void prof(Engine *e, const char *name) {
    if (!prof_on) return;
    if (!prof_ev[prof_n]) CK(cuEventCreate(&prof_ev[prof_n], 0));
    prof_name[prof_n] = name; CK(cuEventRecord(prof_ev[prof_n++], e->cu.st));
}

// One forward step for B rows. state: [B][4] (tok, pos, ...). kvctx: KV slots per row's cache; 0 makes every
// row use row 0's cache (prefill: the rows are consecutive positions of one sequence). head: output + argmax.
static void enqueue_body(Engine *e, int B, CUdeviceptr state, int kvctx, int head) {
    Cu *cu = &e->cu; const Qwen3Cfg *c = &e->w.c;
    const int D = c->dim, F = c->ffn, HD = c->head_dim, QD = c->n_head * HD, KVD = c->n_kv * HD, ctx = kvctx;
    k_embed(cu, B, e->embd, D / 256, state, e->x);
    prof(e, "embed");
    for (int l = 0; l < c->n_layer; l++) {
        DevLayer *L = &e->L[l];
        k_rmsnorm_q8(cu, B, e->x, L->attn_norm, D, c->eps, e->hq);
        prof(e, "rmsnorm");
        mm(e, B, L->tq, L->q, QD, D, e->q, 0);
        prof(e, "mm_q");
        mm(e, B, L->tk, L->k, KVD, D, e->k, 0);
        prof(e, "mm_k");
        mm(e, B, L->tv, L->v, KVD, D, e->v, 0);
        prof(e, "mm_v");
        k_qk_norm_rope(cu, B, ctx, e->q, e->k, e->v, L->q_norm, L->k_norm, e->rope, state, e->kc[l], e->vc[l], c->eps, c->n_head, c->n_kv);
        prof(e, "qknorm_rope");
        k_attn(cu, B, ctx, e->q, e->kc[l], e->vc[l], state, e->att, c->n_head, c->n_kv, 1.0f / sqrtf((float)HD));
        prof(e, "attn");
        k_q8_act(cu, B, 0, e->att, 0, QD, e->hq);
        prof(e, "q8_act");
        mm(e, B, L->to, L->o, D, QD, e->x, 1);
        prof(e, "mm_o");
        k_rmsnorm_q8(cu, B, e->x, L->ffn_norm, D, c->eps, e->hq);
        prof(e, "rmsnorm");
        mm(e, B, L->tg, L->gate, F, D, e->gbuf, 0);
        prof(e, "mm_gate");
        mm(e, B, L->tu, L->up, F, D, e->ubuf, 0);
        prof(e, "mm_up");
        k_q8_act(cu, B, 1, e->gbuf, e->ubuf, F, e->hq);
        prof(e, "silu_q8");
        mm(e, B, L->td, L->down, D, F, e->x, 1);
        prof(e, "mm_down");
    }
    if (!head) return;
    k_rmsnorm_q8(cu, B, e->x, e->out_norm, D, c->eps, e->hq);
    prof(e, "rmsnorm");
    mm(e, B, e->t_out, e->out, c->vocab, D, e->logits, 0);
    prof(e, "mm_output");
    k_argmax_step(cu, B, e->ctx, e->logits, c->vocab, state, e->prompt, e->hist);
    prof(e, "argmax");
}
static void enqueue_step(Engine *e, int B) { enqueue_body(e, B, e->state, e->ctx, 1); }

// prefill rows for a chunk of m positions: 2, 4, or a multiple of 8 (multi-token matvec shapes)
static int prefill_rows(int m) { return m <= 2 ? 2 : m <= 4 ? 4 : (m + 7) / 8 * 8; }
// Prefill graph for B consecutive prompt positions of sequence 0 (state in e->pstate); exact (multi-token matvec)
static CUgraphExec prefill_graph(Engine *e, int B) {
    int i = B == 2 ? 0 : B == 4 ? 1 : 1 + B / 8;
    if (!e->pre[i]) {
        CUgraph graph;
        CK(cuStreamBeginCapture(e->cu.st, CU_STREAM_CAPTURE_MODE_GLOBAL));
        e->exact = 1;
        enqueue_body(e, B, e->pstate, 0, 0);
        e->exact = 0;
        CK(cuStreamEndCapture(e->cu.st, &graph));
        CK(cuGraphInstantiate(&e->pre[i], graph, 0));
        CK(cuGraphDestroy(graph));
    }
    return e->pre[i];
}

// Writes the KV cache of positions 0..n-1 of sequence 0 from tokens p[0..n-1], up to 64 positions per graph.
// Bit-identical to n single-token steps (same kernels per row, multi-token matvec). Padding rows repeat the
// last real row (same slot, same values).
static void prefill(Engine *e, const int *p, int n) {
    int st[64 * 4];
    for (int c0 = 0; c0 < n; c0 += 64) {
        int m = n - c0 < 64 ? n - c0 : 64, B = prefill_rows(m);
        for (int i = 0; i < B; i++) { int j = i < m ? i : m - 1; st[4 * i] = p[c0 + j]; st[4 * i + 1] = c0 + j; st[4 * i + 2] = 0; st[4 * i + 3] = 0; }
        CK(cuMemcpyHtoDAsync(e->pstate, st, 16 * B, e->cu.st));   // pageable: staged before return, st reusable
        CK(cuGraphLaunch(prefill_graph(e, B), e->cu.st));
    }
}

static CUgraphExec graph_for(Engine *e, int B) {
    int i = 0; while (i < QE_NGRAPH && GRAPH_B[i] != B) i++;
    if (i == QE_NGRAPH || B > e->bmax) { fprintf(stderr, "batch %d unsupported (bmax %d)\n", B, e->bmax); exit(1); }
    if (!e->step[i]) {
        CUgraph graph;
        CK(cuStreamBeginCapture(e->cu.st, CU_STREAM_CAPTURE_MODE_GLOBAL));
        enqueue_step(e, B);
        CK(cuStreamEndCapture(e->cu.st, &graph));
        CK(cuGraphInstantiate(&e->step[i], graph, 0));
        CK(cuGraphDestroy(graph));
    }
    return e->step[i];
}

// KV cache, RoPE table, prompt and history buffers for ctx positions per sequence. Sized per request by the CLI
// (prompt + tokens to generate), so a short chat does not reserve 4096 slots of KV. Re-sizing drops the graphs.
int engine_ctx(Engine *e, int ctx) {
    if (ctx > 4096) { fprintf(stderr, "ctx > 4096 not supported by attn_decode (shared-memory scores)\n"); return -1; }
    if (ctx <= e->ctx) return 0;
    const Qwen3Cfg *c = &e->w.c;
    const int HD = c->head_dim, KVD = c->n_kv * HD, bmax = e->bmax;
    if (e->ctx) {   // grow: free the old buffers and every captured graph (they hold the old pointers)
        for (int l = 0; l < c->n_layer; l++) { CK(cuMemFree(e->kc[l])); CK(cuMemFree(e->vc[l])); }
        CK(cuMemFree(e->rope)); CK(cuMemFree(e->prompt)); CK(cuMemFree(e->hist));
        for (int i = 0; i < QE_NGRAPH; i++) if (e->step[i]) { CK(cuGraphExecDestroy(e->step[i])); e->step[i] = 0; }
        for (int i = 0; i < 10; i++) if (e->pre[i]) { CK(cuGraphExecDestroy(e->pre[i])); e->pre[i] = 0; }
    } else {
        e->kc = calloc(c->n_layer, sizeof(CUdeviceptr)); e->vc = calloc(c->n_layer, sizeof(CUdeviceptr));
    }
    e->ctx = ctx;
    for (int l = 0; l < c->n_layer; l++) {   // no zeroing: attention reads only written slots
        CK(cuMemAlloc(&e->kc[l], (size_t)2 * bmax * ctx * KVD)); CK(cuMemAlloc(&e->vc[l], (size_t)2 * bmax * ctx * KVD));
    }
    // exact RoPE table, double precision on the host
    float *rope = malloc(sizeof(float) * 2 * ctx * (HD / 2));
    for (int p = 0; p < ctx; p++)
        for (int i = 0; i < HD / 2; i++) {
            double th = p * pow((double)c->rope_base, -2.0 * i / HD);
            rope[(p * (HD / 2) + i) * 2] = (float)cos(th); rope[(p * (HD / 2) + i) * 2 + 1] = (float)sin(th);
        }
    e->rope = cu_alloc(sizeof(float) * 2 * ctx * (HD / 2)); cu_h2d(e->rope, rope, sizeof(float) * 2 * ctx * (HD / 2)); free(rope);
    e->prompt = cu_alloc(4 * (size_t)bmax * ctx); e->hist = cu_alloc(4 * (size_t)bmax * ctx);
    graph_for(e, 1);
    return 0;
}

int engine_load(Engine *e, const char *path, int ctx, int bmax) {
    double t0 = now();
    memset(e, 0, sizeof *e);
    if (bmax > 64) { fprintf(stderr, "bmax > 64 unsupported\n"); return -1; }
    bmax = graph_round(bmax);
    e->bmax = bmax;
    pthread_t cth; pthread_create(&cth, NULL, cu_init_thread, e);   // driver init + context overlap the parsing below
    if (gguf_open(&e->g, path)) return -1;
    qwen3_bind(&e->w, &e->g, 4096);
    e->tok = tok_load(&e->g);
    double ta = now();
    pthread_join(cth, NULL);
    CK(cuCtxSetCurrent(e->cu.ctx));
    double tb = now();
    const Qwen3Cfg *c = &e->w.c;
    const int D = c->dim, F = c->ffn, HD = c->head_dim, QD = c->n_head * HD, KVD = c->n_kv * HD;
    size_t arena = 0;
    for (int i = 0; i < e->g.nt; i++) if (&e->g.t[i] != e->w.embd) arena += (e->g.t[i].nbytes + 255) & ~(size_t)255;
    CK(cuMemAlloc(&e->arena, arena)); up_next = e->arena; up_n = 0;
    pthread_t eth; pthread_create(&eth, NULL, embd_fill, e);
    e->out_norm = up(e, e->w.out_norm, NULL);
    e->out = up(e, e->w.out, &e->t_out);
    e->L = calloc(c->n_layer, sizeof(DevLayer));
    for (int l = 0; l < c->n_layer; l++) {
        const LayerW *W = &e->w.L[l]; DevLayer *L = &e->L[l];
        L->attn_norm = up(e, W->attn_norm, NULL); L->ffn_norm = up(e, W->ffn_norm, NULL);
        L->q_norm = up(e, W->q_norm, NULL); L->k_norm = up(e, W->k_norm, NULL);
        L->q = up(e, W->q, &L->tq); L->k = up(e, W->k, &L->tk); L->v = up(e, W->v, &L->tv); L->o = up(e, W->o, &L->to);
        L->gate = up(e, W->gate, &L->tg); L->up = up(e, W->up, &L->tu); L->down = up(e, W->down, &L->td);
    }
    double tu = now();
    cu_upload_all(&e->cu, e->g.fd, e->g.base, up_jobs, up_n, getenv("QE_UPTHREADS") ? atoi(getenv("QE_UPTHREADS")) : 2);
    double tj = now();
    pthread_join(eth, NULL);
    if (getenv("QE_TIMING")) fprintf(stderr, "[load] upload_all %.3f  embd wait %.3f\n", tj - tu, now() - tj);
    CK(cuMemHostGetDevicePointer(&e->embd, e->embd_host, 0));
    double tc = now();
    size_t B = bmax < 64 ? 64 : bmax;   // activation rows: prefill runs up to 64 positions at once
    e->x = cu_alloc(4 * B * D); e->q = cu_alloc(4 * B * QD); e->k = cu_alloc(4 * B * KVD); e->v = cu_alloc(4 * B * KVD);
    e->att = cu_alloc(4 * B * QD); e->gbuf = cu_alloc(4 * B * F); e->ubuf = cu_alloc(4 * B * F);
    e->logits = cu_alloc(4 * (size_t)bmax * c->vocab);
    e->hq = cu_q8_alloc((int)B * (F > QD ? F : QD));
    e->state = cu_alloc(16 * (size_t)bmax); e->pstate = cu_alloc(16 * 64);
    double td = now();
    if (ctx > 0 && engine_ctx(e, ctx)) return -1;
    // weights live on the GPU and the tokenizer copied its strings: drop the 5 GB file mapping
    gguf_close(&e->g);
    e->load_s = now() - t0;
    if (getenv("QE_TIMING"))
        fprintf(stderr, "[load] open+tok %.3f  cu_init %.3f  alloc+kv %.3f  upload %.3f  bufs %.3f  graph+close %.3f\n",
                ta - t0, tb - ta, tu - tb, tc - tu, td - tc, now() - td);
    return 0;
}

int engine_generate(Engine *e, const int *prompt, int np, int n_gen, int stop_eos, int *out,
                    double *t_prefill, double *t_decode, void (*on_token)(Engine *, int)) {
    if (np < 1 || n_gen < 1 || np + n_gen > e->ctx) { fprintf(stderr, "prompt+gen exceeds ctx %d\n", e->ctx); return 0; }
    Cu *cu = &e->cu;
    CUgraphExec g = graph_for(e, 1);
    int st[4] = {prompt[np - 1], np - 1, 0, np};
    cu_h2d(e->prompt, prompt, sizeof(int) * np);
    cu_h2d(e->state, st, 16);
    if (np > 1) prefill_graph(e, prefill_rows(np - 1 < 64 ? np - 1 : 64));   // capture outside the timing
    if (getenv("QE_PROFILE")) {   // one plain step at position 0 (state rewritten below), per-kernel times
        cu_h2d(e->state, st, 16);
        prof_on = 1; prof_n = 0; prof(e, "start"); enqueue_step(e, 1); prof_on = 0;
        CK(cuStreamSynchronize(cu->st));
        const char *kinds[32]; double sum[32]; int cnt[32], nk = 0; double tot = 0;
        for (int i = 1; i < prof_n; i++) {
            float ms; CK(cuEventElapsedTime(&ms, prof_ev[i - 1], prof_ev[i])); tot += ms;
            int k = 0; while (k < nk && strcmp(kinds[k], prof_name[i])) k++;
            if (k == nk) { kinds[nk] = prof_name[i]; sum[nk] = 0; cnt[nk++] = 0; }
            sum[k] += ms; cnt[k]++;
        }
        for (int k = 0; k < nk; k++) fprintf(stderr, "[prof] %-12s %4d x %8.1f us = %7.3f ms (%4.1f%%)\n", kinds[k], cnt[k], sum[k] * 1e3 / cnt[k], sum[k], 100 * sum[k] / tot);
        fprintf(stderr, "[prof] total %.3f ms (un-graphed, events between launches)\n", tot);
        cu_h2d(e->state, st, 16);
    }
    CUevent ev0, ev1, ev2; CK(cuEventCreate(&ev0, 0)); CK(cuEventCreate(&ev1, 0)); CK(cuEventCreate(&ev2, 0));
    CK(cuEventRecord(ev0, cu->st));
    prefill(e, prompt, np - 1);                 // KV of positions 0..np-2
    CK(cuGraphLaunch(g, cu->st));               // last prompt token -> hist[np] = first generated token
    CK(cuEventRecord(ev1, cu->st));
    CK(cuEventSynchronize(ev1));                // first token ready: wall-clock mark for startup measurements
    { struct timespec ts; clock_gettime(CLOCK_REALTIME, &ts); e->first_token_unix = ts.tv_sec + ts.tv_nsec * 1e-9; }
    int n = 1;
    if (on_token || stop_eos) {
        CK(cuStreamSynchronize(cu->st));
        int t; cu_d2h(&t, e->hist + 4 * np, 4); out[0] = t;
        if (on_token) on_token(e, t);
        while (n < n_gen && !(stop_eos && t == tok_eos(e->tok))) {
            CK(cuGraphLaunch(g, cu->st));
            CK(cuMemcpyDtoHAsync(&t, e->hist + 4 * (np + n), 4, cu->st));
            CK(cuStreamSynchronize(cu->st));
            out[n++] = t;
            if (on_token) on_token(e, t);
        }
    } else {
        for (; n < n_gen; n++) CK(cuGraphLaunch(g, cu->st));
    }
    CK(cuEventRecord(ev2, cu->st));
    CK(cuEventSynchronize(ev2));
    if (!on_token && !stop_eos) cu_d2h(out, e->hist + 4 * np, sizeof(int) * n);
    float a, b; CK(cuEventElapsedTime(&a, ev0, ev1)); CK(cuEventElapsedTime(&b, ev1, ev2));
    *t_prefill = a * 1e-3; *t_decode = b * 1e-3;
    cuEventDestroy(ev0); cuEventDestroy(ev1); cuEventDestroy(ev2);
    return n;
}

void engine_generate_batch(Engine *e, int B, const int *const *prompts, const int *np, int n_gen, int *out, double *t_total) {
    int Bg = graph_round(B);   // graph batch; padding sequences repeat sequence 0
    if (Bg > e->bmax) { fprintf(stderr, "batch %d > bmax %d\n", B, e->bmax); exit(1); }
    int maxnp = 0;
    for (int s = 0; s < B; s++) if (np[s] > maxnp) maxnp = np[s];
    int steps = maxnp + n_gen - 1;
    if (steps + 1 > e->ctx) { fprintf(stderr, "prompt+gen exceeds ctx %d\n", e->ctx); exit(1); }
    int *st = calloc(4 * Bg, sizeof(int)), *pr = calloc((size_t)Bg * e->ctx, sizeof(int));
    for (int s = 0; s < Bg; s++) {
        int src = s < B ? s : 0;
        memcpy(pr + (size_t)s * e->ctx, prompts[src], sizeof(int) * np[src]);
        st[4 * s] = prompts[src][0]; st[4 * s + 3] = np[src];
    }
    cu_h2d(e->prompt, pr, sizeof(int) * (size_t)Bg * e->ctx);
    cu_h2d(e->state, st, 16 * Bg);
    CUgraphExec g = graph_for(e, Bg);
    CUevent ev0, ev1; CK(cuEventCreate(&ev0, 0)); CK(cuEventCreate(&ev1, 0));
    CK(cuEventRecord(ev0, e->cu.st));
    for (int i = 0; i < steps; i++) CK(cuGraphLaunch(g, e->cu.st));
    CK(cuEventRecord(ev1, e->cu.st));
    CK(cuEventSynchronize(ev1));
    float ms; CK(cuEventElapsedTime(&ms, ev0, ev1)); *t_total = ms * 1e-3;
    int *hist = malloc(sizeof(int) * (size_t)Bg * e->ctx);
    cu_d2h(hist, e->hist, sizeof(int) * (size_t)Bg * e->ctx);
    for (int s = 0; s < B; s++) memcpy(out + (size_t)s * n_gen, hist + (size_t)s * e->ctx + np[s], sizeof(int) * n_gen);
    free(st); free(pr); free(hist);
    cuEventDestroy(ev0); cuEventDestroy(ev1);
}
