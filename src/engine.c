#define _GNU_SOURCE
#include "engine.h"
#include <math.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <time.h>

// The PTX kernels are assembled into the binary (no files needed at run time).
__asm__(".section .rodata\n.global qe_ptx\nqe_ptx:\n.incbin \"src/kernels.ptx\"\n.byte 0\n.previous\n");
extern const char qe_ptx[];

static double now(void) { struct timespec t; clock_gettime(CLOCK_MONOTONIC, &t); return t.tv_sec + t.tv_nsec * 1e-9; }

static CUdeviceptr up(Engine *e, const GTensor *t, int *type) {
    if (type) *type = t->type;
    e->weight_bytes += t->nbytes;
    return cu_upload_tensor(t);
}

static void enqueue_step(Engine *e) {
    Cu *cu = &e->cu; const Qwen3Cfg *c = &e->w.c;
    const int D = c->dim, F = c->ffn, HD = c->head_dim, QD = c->n_head * HD, KVD = c->n_kv * HD;
    k_embed(cu, e->embd, D / 256, e->state, e->x);
    for (int l = 0; l < c->n_layer; l++) {
        DevLayer *L = &e->L[l];
        k_rmsnorm_q8(cu, e->x, L->attn_norm, D, c->eps, e->hq);
        k_matvec(cu, L->tq, L->q, QD, D, e->hq, e->q, 0);
        k_matvec(cu, L->tk, L->k, KVD, D, e->hq, e->k, 0);
        k_matvec(cu, L->tv, L->v, KVD, D, e->hq, e->v, 0);
        k_qk_norm_rope(cu, e->q, e->k, e->v, L->q_norm, L->k_norm, e->rope, e->state, e->kc[l], e->vc[l], c->eps, c->n_head, c->n_kv);
        k_attn(cu, e->q, e->kc[l], e->vc[l], e->state, e->att, c->n_head, c->n_kv, 1.0f / sqrtf((float)HD));
        k_q8_act(cu, 0, e->att, 0, QD, e->hq);
        k_matvec(cu, L->to, L->o, D, QD, e->hq, e->x, 1);
        k_rmsnorm_q8(cu, e->x, L->ffn_norm, D, c->eps, e->hq);
        k_matvec(cu, L->tg, L->gate, F, D, e->hq, e->gbuf, 0);
        k_matvec(cu, L->tu, L->up, F, D, e->hq, e->ubuf, 0);
        k_q8_act(cu, 1, e->gbuf, e->ubuf, F, e->hq);
        k_matvec(cu, L->td, L->down, D, F, e->hq, e->x, 1);
    }
    k_rmsnorm_q8(cu, e->x, e->out_norm, D, c->eps, e->hq);
    k_matvec(cu, e->t_out, e->out, c->vocab, D, e->hq, e->logits, 0);
    k_argmax_step(cu, e->logits, c->vocab, e->state, e->prompt, e->hist);
}

int engine_load(Engine *e, const char *path, int ctx) {
    double t0 = now();
    memset(e, 0, sizeof *e);
    if (ctx > 4096) { fprintf(stderr, "ctx > 4096 not supported by attn_decode (shared-memory scores)\n"); return -1; }
    e->ctx = ctx;
    if (gguf_open(&e->g, path)) return -1;
    qwen3_bind(&e->w, &e->g, ctx);
    e->tok = tok_load(&e->g);
    cu_init(&e->cu, qe_ptx);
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
        e->kc[l] = cu_alloc((size_t)2 * ctx * KVD); e->vc[l] = cu_alloc((size_t)2 * ctx * KVD);
    }
    e->x = cu_alloc(4 * D); e->q = cu_alloc(4 * QD); e->k = cu_alloc(4 * KVD); e->v = cu_alloc(4 * KVD);
    e->att = cu_alloc(4 * QD); e->gbuf = cu_alloc(4 * F); e->ubuf = cu_alloc(4 * F); e->logits = cu_alloc(4 * c->vocab);
    e->hq = cu_q8_alloc(F > QD ? F : QD);
    // exact RoPE table, double precision on the host
    float *rope = malloc(sizeof(float) * 2 * ctx * (HD / 2));
    for (int p = 0; p < ctx; p++)
        for (int i = 0; i < HD / 2; i++) {
            double th = p * pow((double)c->rope_base, -2.0 * i / HD);
            rope[(p * (HD / 2) + i) * 2] = (float)cos(th); rope[(p * (HD / 2) + i) * 2 + 1] = (float)sin(th);
        }
    e->rope = cu_alloc(sizeof(float) * 2 * ctx * (HD / 2)); cu_h2d(e->rope, rope, sizeof(float) * 2 * ctx * (HD / 2)); free(rope);
    e->state = cu_alloc(16); e->prompt = cu_alloc(4 * ctx); e->hist = cu_alloc(4 * (ctx + 1));
    // capture one decode step as a graph
    CUgraph graph;
    CK(cuStreamBeginCapture(e->cu.st, CU_STREAM_CAPTURE_MODE_GLOBAL));
    enqueue_step(e);
    CK(cuStreamEndCapture(e->cu.st, &graph));
    CK(cuGraphInstantiate(&e->step, graph, 0));
    CK(cuGraphDestroy(graph));
    // weights live on the GPU and the tokenizer copied its strings: drop the 5 GB file mapping
    gguf_close(&e->g);
    e->load_s = now() - t0;
    return 0;
}

int engine_generate(Engine *e, const int *prompt, int np, int n_gen, int stop_eos, int *out,
                    double *t_prefill, double *t_decode, void (*on_token)(Engine *, int)) {
    if (np < 1 || np + n_gen > e->ctx) { fprintf(stderr, "prompt+gen exceeds ctx %d\n", e->ctx); return 0; }
    Cu *cu = &e->cu;
    int st[4] = {prompt[0], 0, 0, np};
    cu_h2d(e->prompt, prompt, sizeof(int) * np);
    cu_h2d(e->state, st, 16);
    CUevent ev0, ev1, ev2; CK(cuEventCreate(&ev0, 0)); CK(cuEventCreate(&ev1, 0)); CK(cuEventCreate(&ev2, 0));
    CK(cuEventRecord(ev0, cu->st));
    for (int i = 0; i < np; i++) CK(cuGraphLaunch(e->step, cu->st));   // after these, hist[np] = first token
    CK(cuEventRecord(ev1, cu->st));
    int n = 1;
    if (on_token || stop_eos) {
        CK(cuStreamSynchronize(cu->st));
        int t; cu_d2h(&t, e->hist + 4 * np, 4); out[0] = t;
        if (on_token) on_token(e, t);
        while (n < n_gen && !(stop_eos && t == tok_eos(e->tok))) {
            CK(cuGraphLaunch(e->step, cu->st));
            CK(cuMemcpyDtoHAsync(&t, e->hist + 4 * (np + n), 4, cu->st));
            CK(cuStreamSynchronize(cu->st));
            out[n++] = t;
            if (on_token) on_token(e, t);
        }
    } else {
        for (; n < n_gen; n++) CK(cuGraphLaunch(e->step, cu->st));
    }
    CK(cuEventRecord(ev2, cu->st));
    CK(cuEventSynchronize(ev2));
    if (!on_token && !stop_eos) cu_d2h(out, e->hist + 4 * np, sizeof(int) * n);
    float a, b; CK(cuEventElapsedTime(&a, ev0, ev1)); CK(cuEventElapsedTime(&b, ev1, ev2));
    *t_prefill = a * 1e-3; *t_decode = b * 1e-3;
    cuEventDestroy(ev0); cuEventDestroy(ev1); cuEventDestroy(ev2);
    return n;
}
