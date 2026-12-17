// fp32 CPU reference of the qwen3 forward pass: the correctness oracle for the PTX kernels.
#pragma once
#include "gguf.h"

typedef struct {
    int n_layer, dim, ffn, n_head, n_kv, head_dim, vocab, max_ctx;
    float eps, rope_base;
} Qwen3Cfg;

typedef struct {
    const GTensor *attn_norm, *q, *k, *v, *q_norm, *k_norm, *o, *ffn_norm, *gate, *up, *down;
} LayerW;

typedef struct {
    Qwen3Cfg c;
    const GGUF *g;
    const GTensor *embd, *out_norm, *out;
    LayerW *L;
} Qwen3W;

int qwen3_bind(Qwen3W *w, const GGUF *g, int max_ctx);

typedef struct Ref Ref;
Ref *ref_new(const Qwen3W *w, int nthreads);
// one token at position pos (positions must be fed in order 0,1,2,...); writes vocab logits
void ref_forward(Ref *r, int token, int pos, float *logits);

// building blocks (exposed for kernel tests)
void ref_matvec(const GTensor *t, const float *x, float *y, int nthreads);  // y[rows] = W x
void ref_rmsnorm(const float *x, const float *w, float *y, int n, float eps);
void ref_rope_neox(float *v, int head_dim, int pos, float base);
void ref_embed(const GTensor *t, int token, float *y);
