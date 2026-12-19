// qe engine: weights resident on the GPU, one decode step (for B sequences) = one CUDA graph replay.
#pragma once
#include "cu.h"
#include "ref.h"
#include "tokenizer.h"

typedef struct {
    CUdeviceptr attn_norm, q, k, v, q_norm, k_norm, o, ffn_norm, gate, up, down;
    int tq, tk, tv, to, tg, tu, td; // ggml types
} DevLayer;

#define QE_NGRAPH 7   // batch sizes 1, 2, 4, 8, 16, 32, 64
// positions per sequence: attention keeps a head's scores in shared memory (4160 + 4 ctx' <= 65,536 bytes)
#define QE_CTX_MAX 40960   // the model's trained context (qwen3 8B)
#define QE_YARN_ORIG 32768   // qwen3's original context for YaRN (its rope_scaling.original_max_position_embeddings)
#define QE_CTX_SHARED 8176   // up to here attention keeps the scores in shared memory (two rows per CTA fit to 8,176)

typedef struct {
    Cu cu;
    GGUF g;
    Qwen3W w;
    Tokenizer *tok;
    int ctx;      // KV slots per sequence
    int bmax;     // sequences allocated (a graph batch size)
    DevLayer *L;
    CUdeviceptr arena; void *embd_host;
    CUdeviceptr embd, out_norm, out; int t_out;
    // host-fed (hfed: batches <= 8 with speculative steps): token_embd stays in the file; the row of the token at
    // position p is read into a host staging row (a ring, embd_row) and copied to a device ring row, and state[0] holds
    // that device row (not the token id). Else embd is all of token_embd.
    float invt, lminp, topp; unsigned seed, topk;   // sampling (--temp: invt = 1 / T, 0 greedy; --min-p: lminp = ln P;
    // --top-p (>= 1 off), --top-k (0 off), --seed)
    float prep, pfreq, ppres; int pwin; CUdeviceptr penw;   // repetition penalties (single stream; pwin = window, 0 off):
    // --repeat-penalty, --frequency-penalty, --presence-penalty over the last pwin tokens; penw: each row's window
    int masked; CUdeviceptr maskd; uint32_t *mask;   // token mask (engine_mask): the logits of tokens whose bit in mask
    // (vocab bits, host) is clear are -inf; uploaded before every step, so on_token can set the next step's mask
    volatile int halt;   // set (e.g. by on_token) to end engine_generate after the current step
    double yarn;   // YaRN RoPE scaling factor (--yarn F; 0: off): ctx up to F x QE_YARN_ORIG
    int kv_auto;   // no --kv8 / --kv4: engine_ctx takes int8, then int8 K / 4-bit V, when the f16 cache does not fit
    int hfed, efd, ering; size_t eoff, erowb; uint8_t *estage;   // ering: device staging rows per slot
    int hring, *hgen; CUevent *hev;   // host staging rows per slot (a ring); per 256-row block: its wrap count, last copy
    // activations, token-major [bmax][...]
    CUdeviceptr x, q, k, v, att, gbuf, ubuf, logits;
    Q8Buf hq;
    Q8Buf hx;     // q8 of the FFN-normed x for k_gemm_gu (which writes h to hq)
    CUdeviceptr *kc, *vc, rope;            // kc[l]: [bmax][ctx][n_kv*128] fp16
    CUdeviceptr kvmem;                     // every layer's K and V, one allocation (kc[l], vc[l] point into it)
    CUdeviceptr state, prompt, hist;       // [bmax][4], [bmax][ctx], [bmax][ctx]
    CUdeviceptr pstate;                    // [64][4] prefill rows
    CUgraphExec step[QE_NGRAPH], pre[10];  // pre: prefill graphs for 2, 4, 8, 16, ..., 64 positions
    // long-context step graphs: [0] speculative steps past R2_POS (prefill attention, rows share K/V; no tree leaf),
    // [1] plain batched steps past W2_POS (two heads of a kv group per CTA)
    CUgraphExec lstep[2][QE_NGRAPH];
    int lmode;                      // capturing lstep[lmode - 1]
    double load_s;
    double first_token_unix;   // CLOCK_REALTIME when the first generated token was ready (engine_generate)
    size_t weight_bytes;
    size_t res_arena, res_embd_off;   // arena bytes and token_embd's offset in it (resident mode)
    UpRun *up; double t_load0; int pipe_waited;   // pipelined load: upload still running after engine_load returns
    CUdeviceptr pbuf, pf_last;   // pipelined prefill: chunks 1.. residual streams + states; last prompt row's x
    // prefill pairs: the second chunk's residual stream, state, scratch, split-K workspace and stream (prefill_pair_graph)
    struct { CUdeviceptr x, q, k, v, att, gbuf, ubuf, state, ws, asc; Q8Buf hq, hx; CUstream st; CUevent evf, evk, evj; CUgraphExec g, gw; } p2;
    CUevent kv_rec, kv_wait;   // enqueue_layer: record after the K/V write / wait before attention (prefill pairs)
    void *draft; int dk, dpos, doff, dwin, dkept;   // draft model (an Engine, single stream): dk drafts per step; dpos: its valid
    // KV positions; it sees the history from doff on (the last dwin prompt tokens) at positions shifted by -doff
    CUevent *wev;   // [2 * layer]: around each layer's upload wait in the pipelined prefill (excluded from prefill time)
} Engine;

// qe --serve / --attach: 0 normal load, 1 load and export the weights (engine_serve), 2 map a server's weights
// (falls back to a normal load if none matches). Set before engine_load.
extern int qe_resident;
extern Cu *qe_share_cu;   // non-NULL: the next engine_load runs in that engine's CUDA context (a draft model)
extern int qe_pin_embd;   // the next engine_load keeps all of token_embd in mapped pinned memory (a draft model)
int engine_serve(Engine *e, const char *model_path);   // export the arena, wait for SIGINT/SIGTERM/SIGHUP

// ctx = KV slots per sequence; 0 defers the ctx-sized buffers to engine_ctx (e.g. after tokenizing the prompt)
int engine_load(Engine *e, const char *model_path, int ctx, int bmax);
int engine_ctx(Engine *e, int ctx);
// engine_load returns while the weights still upload (unless QE_NOPIPE, --serve or --attach); the first single-stream
// prefill runs each layer as its weights land. Generation entry points call this; load_s is set when it completes.
void engine_upload_join(Engine *e);   // allocate / grow to ctx slots (<= QE_CTX_MAX)
// Single sequence. Stops early at EOS if stop_eos. Returns number generated.
// on_token (may be NULL) is called per generated token; it forces a per-token sync.
// np0: slot 0 already holds the K/V of positions 0..np0-1 for these same prompt tokens (an earlier call's prompt and
// output, all but its last token): only the rest is prefilled. Prefill rows equal steps bit for bit, so the output is
// the one np0 = 0 gives.
int engine_generate(Engine *e, const int *prompt, int np0, int n_prompt, int n_gen, int stop_eos, int *out,
                    double *t_prefill, double *t_decode, void (*on_token)(Engine *, int));
// Sampling (invt = 1 / T, 0 greedy; lminp = ln min-p; seed; topk; topp) and penalties (pwin = window, 0 off) for the next
// single-stream calls; drops the step graphs when anything changed.
void engine_sampling(Engine *e, float invt, float lminp, unsigned seed, unsigned topk, float topp, int pwin, float rep,
                     float freq, float pres);
// A token mask for the next single-stream calls (qe --listen "format"): with on, every step's logits outside e->mask
// are -inf, one step at a time (no speculation); drops the step graphs when it changes.
void engine_mask(Engine *e, int on);
// slot 0's K/V of positions 0..n-1 to / from host memory (engine_kv_bytes(e, n) bytes); loading resets the draft's
size_t engine_kv_bytes(const Engine *e, int n);   // K/V (its window is prefilled again)
void engine_kv_save(Engine *e, int n, void *h);
void engine_kv_load(Engine *e, int n, int ns, const void *h);   // the first n of the ns positions h holds
// B independent sequences in lock-step (B <= bmax). out[s*n_gen + i] = i-th generated token of sequence s.
// *t_total = GPU time of all steps (prefill + generation).
void engine_generate_batch(Engine *e, int B, const int *const *prompts, const int *n_prompt, int n_gen, int *out,
                           double *t_total);
