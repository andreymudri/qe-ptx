#define _GNU_SOURCE
#include "engine.h"
#include <math.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <time.h>

// The PTX kernels are assembled into the binary (no files needed at run time).
__asm__(".section .rodata\n.global qe_ptx\nqe_ptx:\n.incbin \"src/kernels.ptx\"\n.byte 0\n"
        ".global qe_ptx_mma\nqe_ptx_mma:\n.incbin \"src/kernels_mma.ptx\"\n.byte 0\n.previous\n");
extern const char qe_ptx[], qe_ptx_mma[];

static double now(void) { struct timespec t; clock_gettime(CLOCK_MONOTONIC, &t); return t.tv_sec + t.tv_nsec * 1e-9; }
static const int GRAPH_B[QE_NGRAPH] = {1, 8, 16, 32, 64};
// smallest graph batch >= B (B <= 64)
static int graph_round(int B) { int i = 0; while (i < QE_NGRAPH - 1 && GRAPH_B[i] < B) i++; return GRAPH_B[i]; }

static CUdeviceptr up(Engine *e, const GTensor *t, int *type) {
    if (type) *type = t->type;
    e->weight_bytes += t->nbytes;
    return cu_upload_tensor(t);
}

// y[B][rows] (+)= W x : matvec for one sequence, int8 tensor-core GEMM for 8..64
static void mm(Engine *e, int B, int type, CUdeviceptr w, int rows, int cols, CUdeviceptr y, int acc) {
    if (B == 1) k_matvec(&e->cu, type, w, rows, cols, e->hq, y, acc);
    else k_gemm(&e->cu, type, w, rows, cols, B, e->hq, y, acc);
}

static void enqueue_step(Engine *e, int B) {
    Cu *cu = &e->cu; const Qwen3Cfg *c = &e->w.c;
    const int D = c->dim, F = c->ffn, HD = c->head_dim, QD = c->n_head * HD, KVD = c->n_kv * HD, ctx = e->ctx;
    k_embed(cu, B, e->embd, D / 256, e->state, e->x);
    for (int l = 0; l < c->n_layer; l++) {
        DevLayer *L = &e->L[l];
        k_rmsnorm_q8(cu, B, e->x, L->attn_norm, D, c->eps, e->hq);
        mm(e, B, L->tq, L->q, QD, D, e->q, 0);
        mm(e, B, L->tk, L->k, KVD, D, e->k, 0);
        mm(e, B, L->tv, L->v, KVD, D, e->v, 0);
        k_qk_norm_rope(cu, B, ctx, e->q, e->k, e->v, L->q_norm, L->k_norm, e->rope, e->state, e->kc[l], e->vc[l], c->eps, c->n_head, c->n_kv);
        k_attn(cu, B, ctx, e->q, e->kc[l], e->vc[l], e->state, e->att, c->n_head, c->n_kv, 1.0f / sqrtf((float)HD));
        k_q8_act(cu, B, 0, e->att, 0, QD, e->hq);
        mm(e, B, L->to, L->o, D, QD, e->x, 1);
        k_rmsnorm_q8(cu, B, e->x, L->ffn_norm, D, c->eps, e->hq);
        mm(e, B, L->tg, L->gate, F, D, e->gbuf, 0);
        mm(e, B, L->tu, L->up, F, D, e->ubuf, 0);
        k_q8_act(cu, B, 1, e->gbuf, e->ubuf, F, e->hq);
        mm(e, B, L->td, L->down, D, F, e->x, 1);
    }
    k_rmsnorm_q8(cu, B, e->x, e->out_norm, D, c->eps, e->hq);
    mm(e, B, e->t_out, e->out, c->vocab, D, e->logits, 0);
    k_argmax_step(cu, B, ctx, e->logits, c->vocab, e->state, e->prompt, e->hist);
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

int engine_load(Engine *e, const char *path, int ctx, int bmax) {
    double t0 = now();
    memset(e, 0, sizeof *e);
    if (ctx > 4096) { fprintf(stderr, "ctx > 4096 not supported by attn_decode (shared-memory scores)\n"); return -1; }
    if (bmax > 64) { fprintf(stderr, "bmax > 64 unsupported\n"); return -1; }
    bmax = graph_round(bmax);
    e->ctx = ctx; e->bmax = bmax;
    if (gguf_open(&e->g, path)) return -1;
    qwen3_bind(&e->w, &e->g, ctx);
    e->tok = tok_load(&e->g);
    cu_init(&e->cu, qe_ptx, qe_ptx_mma);
    const Qwen3Cfg *c = &e->w.c;
    const int D = c->dim, F = c->ffn, HD = c->head_dim, QD = c->n_head * HD, KVD = c->n_kv * HD;
    e->embd = up(e, e->w.embd, NULL);
    e->out_norm = up(e, e->w.out_norm, NULL);
    e->out = up(e, e->w.out, &e->t_out);
    e->L = calloc(c->n_layer, sizeof(DevLayer));
    e->kc = calloc(c->n_layer, sizeof(CUdeviceptr)); e->vc = calloc(c->n_layer, sizeof(CUdeviceptr));
    for (int l = 0; l < c->n_layer; l++) {
        const LayerW *W = &e->w.L[l]; DevLayer *L = &e->L[l];
        L->attn_norm = up(e, W->attn_norm, NULL); L->ffn_norm = up(e, W->ffn_norm, NULL);
        L->q_norm = up(e, W->q_norm, NULL); L->k_norm = up(e, W->k_norm, NULL);
        L->q = up(e, W->q, &L->tq); L->k = up(e, W->k, &L->tk); L->v = up(e, W->v, &L->tv); L->o = up(e, W->o, &L->to);
        L->gate = up(e, W->gate, &L->tg); L->up = up(e, W->up, &L->tu); L->down = up(e, W->down, &L->td);
        e->kc[l] = cu_alloc((size_t)2 * bmax * ctx * KVD); e->vc[l] = cu_alloc((size_t)2 * bmax * ctx * KVD);
    }
    size_t B = bmax;
    e->x = cu_alloc(4 * B * D); e->q = cu_alloc(4 * B * QD); e->k = cu_alloc(4 * B * KVD); e->v = cu_alloc(4 * B * KVD);
    e->att = cu_alloc(4 * B * QD); e->gbuf = cu_alloc(4 * B * F); e->ubuf = cu_alloc(4 * B * F);
    e->logits = cu_alloc(4 * B * c->vocab);
    e->hq = cu_q8_alloc((int)B * (F > QD ? F : QD));
    // exact RoPE table, double precision on the host
    float *rope = malloc(sizeof(float) * 2 * ctx * (HD / 2));
    for (int p = 0; p < ctx; p++)
        for (int i = 0; i < HD / 2; i++) {
            double th = p * pow((double)c->rope_base, -2.0 * i / HD);
            rope[(p * (HD / 2) + i) * 2] = (float)cos(th); rope[(p * (HD / 2) + i) * 2 + 1] = (float)sin(th);
        }
    e->rope = cu_alloc(sizeof(float) * 2 * ctx * (HD / 2)); cu_h2d(e->rope, rope, sizeof(float) * 2 * ctx * (HD / 2)); free(rope);
    e->state = cu_alloc(16 * B); e->prompt = cu_alloc(4 * B * ctx); e->hist = cu_alloc(4 * B * ctx);
    graph_for(e, 1);
    // weights live on the GPU and the tokenizer copied its strings: drop the 5 GB file mapping
    gguf_close(&e->g);
    e->load_s = now() - t0;
    return 0;
}

int engine_generate(Engine *e, const int *prompt, int np, int n_gen, int stop_eos, int *out,
                    double *t_prefill, double *t_decode, void (*on_token)(Engine *, int)) {
    if (np < 1 || n_gen < 1 || np + n_gen > e->ctx) { fprintf(stderr, "prompt+gen exceeds ctx %d\n", e->ctx); return 0; }
    Cu *cu = &e->cu;
    CUgraphExec g = graph_for(e, 1);
    int st[4] = {prompt[0], 0, 0, np};
    cu_h2d(e->prompt, prompt, sizeof(int) * np);
    cu_h2d(e->state, st, 16);
    CUevent ev0, ev1, ev2; CK(cuEventCreate(&ev0, 0)); CK(cuEventCreate(&ev1, 0)); CK(cuEventCreate(&ev2, 0));
    CK(cuEventRecord(ev0, cu->st));
    for (int i = 0; i < np; i++) CK(cuGraphLaunch(g, cu->st));   // after these, hist[np] = first token
    CK(cuEventRecord(ev1, cu->st));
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
