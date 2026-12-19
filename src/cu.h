// Thin CUDA driver-API layer: loads the hand-written PTX, uploads tensors, launches kernels.
#pragma once
#include "gguf.h"
#include <cuda.h>
#include <stddef.h>

#define CK(x) cu_check((x), #x, __FILE__, __LINE__)
void cu_check(CUresult r, const char *what, const char *file, int line);

typedef struct {
    CUcontext ctx;
    CUstream st;
    CUmodule mod, mod_mma, mod_mv;
    CUfunction embed_q4k, embed_q6k, rmsnorm_q8, q8_act, qk_norm_rope, attn_decode, argmax_step, sample_step, penalize, mask_logits;
    CUfunction attn_prefill_r2w2, attn_prefill_r2w2_kv8; // two rows x two heads per CTA, shared K/V loads (tools/gen_attnr.py)
    CUfunction attn_decode_w2;   // two heads of a kv group per CTA (tools/gen_attnw.py)
    CUfunction attn_decode_w1, attn_decode_kv8_w1, attn_decode_leaf_w1, attn_prefill_r2, attn_prefill_r2_kv8;   // dynamic shared scores: ctx > 4096
    CUfunction attn_decode_long, attn_decode_kv8_long, attn_decode_leaf_long;   // scores in global memory (tools/gen_attnw.py)
    CUfunction attn_prefill_r2_long, attn_prefill_r2_long_kv8;   // and two rows per CTA (tools/gen_attnr.py)
    CUfunction attn_fa, attn_fa_kv8, attn_fa_w, attn_fa_w_kv8, attn_fa_comb;   // tensor-core attention, 64-position chunks (tools/gen_fa.py)
    int emb6;                    // 1: token_embd is Q6_K (embed_q6k; Qwen3-0.6B ties it to the output head)
    int fa;                      // 1: k_attn runs attn_fa + attn_fa_comb, partials in asc (4 query heads per kv head)
    int faw;                     // 1: attn_fa_w (a row quad per warp, 32 rows per CTA; same per-row results)
    CUdeviceptr asc;             // nonzero: k_attn runs the _long kernels, scores in asc ((rows + 1) x n_head x ctx' floats)
    int attn_r2;                 // k_attn uses it (prefill), before attn_w2
    int attn_w2;                 // k_attn uses it (prefill)
    CUfunction qk_norm_rope_leaf, attn_decode_leaf;   // tree-speculation leaf rows (tools/gen_leaf.py)
    int leaf;                    // 1: k_qk_norm_rope / k_attn use the _leaf variants (single stream, f16 cache)
    CUfunction attn_rope;   // qk_norm_rope + attn_decode in one launch (B = 1 decode, f16 cache; tools/gen_fuse.py)
    CUfunction repack_il[2];  // GGML blocks -> interleaved weight layout (tools/gen_ord.py) [Q4_K, Q6_K]
    CUfunction qk_norm_rope_kv8, attn_decode_kv8;   // int8 KV cache variants (tools/gen_kv8.py)
    CUfunction qk_norm_rope_kv4, attn_fa_kv4, attn_fa_w_kv4;   // --kv4 cache (tools/gen_kv4.py, gen_fa.py)
    int kv8;                 // 1: the KV cache is int8 rows of n_kv*136 bytes (see tools/gen_kv8.py), 2: K as 1, V in
                             // 4-bit rows of n_kv*72 bytes (tools/gen_kv4.py; tensor-core attention only), 0: f16
    CUfunction gemm[2][3];   // [0]=Q4_K [1]=Q6_K ; tiles of 8, 16, 32 tokens (64: two 32-token launches)
    unsigned gemm_rows[2][3];   // weight rows per CTA of each gemm kernel (its <name>_rows global)
    CUfunction gemm_gu[3];      // gate + up + silu*up + q8 for 8, 16, 32 tokens (Q4_K, 64 rows per CTA)
    CUfunction splitk_reduce;
    CUfunction ordmv_mix[3], ordmv_gu[3], ordmv_mixn, ordmv_gun;   // up to 3 Q4_K/Q6_K matrices on the same x in one launch; fused gate/up/q8 [1,2,4 tokens]
    CUfunction ordmv[2][3];  // matvecs in the GEMM's float order [Q4_K,Q6_K][1,2,4 tokens per lane]
    CUstream st2[4]; CUevent evf[2], evj[4];   // side branches of a captured step (enqueue_layer), two sets
    int set;                                 // the set in use (1: the second chunk of a prefill pair)
    CUdeviceptr ws; size_t ws_bytes;
    CUdeviceptr cnt;   // ordmv split-K arrival counters, one per row block (rows / 128 <= QE_NCNT); each launch leaves them 0
} Cu;

typedef struct { CUdeviceptr q; CUdeviceptr d; CUdeviceptr s; } Q8Buf;  // int8 values, f32 scales, f32 scaled sums

void cu_init(Cu *cu, const char *ptx, const char *ptx_mma, const char *ptx_mv);
void cu_use(Cu *cu);   // make cu's context current and route cu_h2d/cu_d2h through its stream (two engines)
void cu_ctx(Cu *cu);
void cu_ctx_share(Cu *cu, const Cu *src);   // instead of cu_init: a second engine in src's context   // cu_init = cu_ctx (driver, context, stream) + cu_modules (kernel images, functions, workspace)
void cu_modules(Cu *cu, const char *ptx, const char *ptx_mma, const char *ptx_mv);
CUdeviceptr cu_alloc(size_t bytes);
void cu_h2d(CUdeviceptr d, const void *h, size_t n);
void cu_d2h(void *h, CUdeviceptr d, size_t n);
// Upload a tensor as-is (norms, the embedding table)
CUdeviceptr cu_upload_tensor(const GTensor *t);
// Upload a matmul weight: 2-D Q4_K / Q6_K are repacked to the interleaved layout (tools/gen_ord.py), same byte count
CUdeviceptr cu_upload_weight(const GTensor *t);
Q8Buf cu_q8_alloc(int n);
// Bulk upload of tensors (file -> device) by `threads` pread workers through pinned buffers; 2-D Q4_K / Q6_K tensors
// (matmul weights; the embedding table is uploaded separately) are repacked on the GPU (repack_q{4,6}k_il). base = the file mapping the tensors' data pointers point into.
// group: -1 for tensors before the layers, else the layer; the async upload marks each group's completion when groups
// are non-decreasing in file order (else only the whole upload)
typedef struct { const GTensor *t; CUdeviceptr dst; int group; } UpJob;
// 2 MB-aligned anonymous memory advised for transparent huge pages; cu_thp_pin faults it in and registers it
void *cu_thp_alloc(size_t n);
void cu_thp_pin(void *p, size_t n, int devmap);
void cu_upload_all(Cu *cu, int fd, const uint8_t *base, const UpJob *jobs, int n, int threads);   // start + finish
typedef struct UpRun UpRun;
UpRun *cu_upload_start(Cu *cu, int fd, const uint8_t *base, const UpJob *jobs, int n, int threads, int ngroups);
// st waits on the device for every chunk of groups <= g (blocks the host until they have been issued)
void cu_upload_wait_group(UpRun *r, int g, CUstream st);
void cu_upload_finish(UpRun *r);   // join the workers (every copy and repack done), free

// launchers (all async on cu->st)
// B = number of sequences (grid.y); per-sequence buffers are contiguous. ctx = KV/prompt slots per sequence.
// k_qk_norm_rope + k_attn (q8 output) in one launch, bit-identical; decode only (rows in distinct slots), f16 cache
void k_attn_rope(Cu *cu, int B, int ctx, CUdeviceptr q, CUdeviceptr k, CUdeviceptr v, CUdeviceptr qn, CUdeviceptr kn,
                 CUdeviceptr rope, CUdeviceptr state, CUdeviceptr kc, CUdeviceptr vc, float eps, int nh, int nkv, float scale,
                 const Q8Buf *oq, CUdeviceptr out);
void k_embed(Cu *cu, int B, CUdeviceptr w, int nb, CUdeviceptr state, CUdeviceptr y);
void k_rmsnorm_q8(Cu *cu, int B, CUdeviceptr x, CUdeviceptr w, int n, float eps, Q8Buf o);
void k_q8_act(Cu *cu, int B, int op, CUdeviceptr x, CUdeviceptr y, int n, Q8Buf o);
// y[ntok][rows] (+)= W x for Q4_K / Q6_K weights in the interleaved layout (rows % 128 == 0), x token-major q8.
// k_matvec_nt (any ntok, lane-per-row dp4a) and k_gemm (ntok in {8,16,32,64}, int8 tensor cores) sum every output in
// the same fp32 order with the same split-K (split_for), so their results are bit-identical token by token.
void k_matvec(Cu *cu, int type, CUdeviceptr w, int rows, int cols, Q8Buf x, CUdeviceptr y, int acc);
void k_matvec_nt(Cu *cu, int type, CUdeviceptr w, int rows, int cols, int ntok, Q8Buf x, CUdeviceptr y, int acc);
// n <= 3 Q4_K / Q6_K k_matvec_nt (acc = 0) on the same x in one launch, bit-identical to separate calls
void k_matvec_multi(Cu *cu, int n, int ntok, int cols, Q8Buf x, const int *type, const CUdeviceptr *w, const int *rows, const CUdeviceptr *y);
// the same for one token on rmsnorm_q8(x, nw, eps) (f32 x, cols <= 4096), normalized inside the launch; bit-identical to
// k_rmsnorm_q8 + k_matvec_multi
void k_matvec_multi_norm(Cu *cu, int n, int cols, CUdeviceptr x, CUdeviceptr nw, float eps, const int *type, const CUdeviceptr *w,
                         const int *rows, const CUdeviceptr *y);
void k_gemm(Cu *cu, int type, CUdeviceptr w, int rows, int cols, int ntok, Q8Buf x, CUdeviceptr y, int acc);
// h = q8(silu(Wg x) * (Wu x)), Q4_K Wg/Wu with split_for(F) == 1, x must not alias h; bit-identical to two
// k_matvec_nt + k_q8_act op 1
void k_ffn_gu(Cu *cu, int ntok, CUdeviceptr wg, CUdeviceptr wu, int F, int D, Q8Buf x, Q8Buf h);
void k_ffn_gu_norm(Cu *cu, CUdeviceptr wg, CUdeviceptr wu, int F, int D, CUdeviceptr xf, CUdeviceptr nw, float eps, Q8Buf h);
// ntok in {8, 16, 32}, Q4_K gate and up: h = q8(silu(x Wg^T) * (x Wu^T)) in one GEMM launch, bit-identical to two k_gemm
// + k_q8_act op 1. x must not alias h.
void k_gemm_gu(Cu *cu, CUdeviceptr wg, CUdeviceptr wu, int F, int D, int ntok, Q8Buf x, Q8Buf h);
int split_for(int rows, int nb);   // split-K slices of a (rows x nb*256) matrix; a function of the shape only
// Q8Buf view of token t of a token-major q8 buffer with n values per token
Q8Buf q8_at(Q8Buf b, int n, int t);
void k_qk_norm_rope(Cu *cu, int B, int ctx, CUdeviceptr q, CUdeviceptr k, CUdeviceptr v, CUdeviceptr qn, CUdeviceptr kn,
                    CUdeviceptr rope, CUdeviceptr state, CUdeviceptr kc, CUdeviceptr vc, float eps, int nh, int nkv);
void k_attn(Cu *cu, int B, int ctx, CUdeviceptr q, CUdeviceptr kc, CUdeviceptr vc, CUdeviceptr state, CUdeviceptr out,
            int nh, int nkv, float scale, const Q8Buf *oq);   // oq != NULL: also write out as q8 (== k_q8_act op 0)
// invt > 0: sample_step (temperature 1 / invt, min-p cut lminp = ln P or -inf, seed, top-k (0: off), top-p (>= 1:
// off)) instead of the greedy argmax
// Repetition penalties on rows 0..B-1 of logits (llama.cpp's order; see penalize in kernels.ptx): row b's window of w
// tokens at win + 4 * b * w (-1: none), w <= 256.
void k_penalize(Cu *cu, int B, CUdeviceptr logits, int n, CUdeviceptr win, int w, float rep, float freq, float pres);
// Rows 0..B-1 of logits: -inf where bit i of bits (n bits) is clear (qe --listen "format": "json")
void k_mask_logits(Cu *cu, int B, CUdeviceptr logits, int n, CUdeviceptr bits);
void k_argmax_step(Cu *cu, int B, int ctx, CUdeviceptr logits, int n, CUdeviceptr state, CUdeviceptr prompt, CUdeviceptr hist,
                   float invt, float lminp, unsigned seed, unsigned topk, float topp);
