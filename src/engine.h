// qe engine: weights resident on the GPU, one decode step = one CUDA graph replay.
#pragma once
#include "cu.h"
#include "ref.h"
#include "tokenizer.h"

typedef struct {
    CUdeviceptr attn_norm, q, k, v, q_norm, k_norm, o, ffn_norm, gate, up, down;
    int tq, tk, tv, to, tg, tu, td; // ggml types
} DevLayer;

typedef struct {
    Cu cu;
    GGUF g;
    Qwen3W w;
    Tokenizer *tok;
    int ctx;
    DevLayer *L;
    CUdeviceptr embd, out_norm, out; int t_out;
    // activations
    CUdeviceptr x, q, k, v, att, gbuf, ubuf, logits;
    Q8Buf hq;
    CUdeviceptr *kc, *vc, rope;
    CUdeviceptr state, prompt, hist;
    CUgraphExec step;
    double load_s;
    size_t weight_bytes;
} Engine;

int engine_load(Engine *e, const char *model_path, int ctx);
// Generate: prompt ids -> out ids (n_gen tokens). Stops early at EOS if stop_eos. Returns number generated.
// t_prefill / t_decode receive seconds spent in the prompt steps and in the generation steps.
// on_token (may be NULL) is called per generated token; it forces a per-token sync.
int engine_generate(Engine *e, const int *prompt, int n_prompt, int n_gen, int stop_eos, int *out,
                    double *t_prefill, double *t_decode, void (*on_token)(Engine *, int));
