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
    CUfunction repack_q6k, embed_q4k, rmsnorm_q8, q8_act, mv_q4k, mv_q6k, qk_norm_rope, attn_decode, argmax_step;
    CUfunction qk_norm_rope_kv8, attn_decode_kv8;   // int8 KV cache variants (tools/gen_kv8.py)
    int kv8;                 // 1: the KV cache is int8 rows of n_kv*136 bytes (see tools/gen_kv8.py), 0: f16
    CUfunction gemm[2][4];   // [0]=Q4_K [1]=Q6_K ; tiles of 8,16,32,64 tokens
    unsigned gemm_rows[2][4];   // weight rows per CTA of each gemm kernel (its <name>_rows global)
    CUfunction splitk_reduce;
    CUfunction ffn_gu;       // fused gate/up matvec + silu*up + q8 (single token, Q4_K gate and up)
    CUfunction mv3[2];       // q/k/v matvecs in one launch, single token: [v is Q4_K, v is Q6_K]
    CUfunction mvn[2][4];    // multi-token matvecs [Q4_K,Q6_K][1,2,4,8 tokens per CTA]
    CUdeviceptr ws; size_t ws_bytes;
} Cu;

typedef struct { CUdeviceptr q; CUdeviceptr d; CUdeviceptr s; } Q8Buf;  // int8 values, f32 scales, f32 scaled sums

void cu_init(Cu *cu, const char *ptx, const char *ptx_mma, const char *ptx_mv);
CUdeviceptr cu_alloc(size_t bytes);
void cu_h2d(CUdeviceptr d, const void *h, size_t n);
void cu_d2h(void *h, CUdeviceptr d, size_t n);
// Upload a tensor. Q4_K/F32 as-is; Q6_K repacked to SoA (ql | qh | scales | d), same byte count.
CUdeviceptr cu_upload_tensor(const GTensor *t);
Q8Buf cu_q8_alloc(int n);
// Bulk upload of tensors (file -> device) by `threads` pread workers through pinned buffers; Q6_K tensors are
// repacked to SoA on the GPU (repack_q6k). base = the file mapping the tensors' data pointers point into.
typedef struct { const GTensor *t; CUdeviceptr dst; } UpJob;
// 2 MB-aligned anonymous memory advised for transparent huge pages; cu_thp_pin faults it in and registers it
void *cu_thp_alloc(size_t n);
void cu_thp_pin(void *p, size_t n, int devmap);
void cu_upload_all(Cu *cu, int fd, const uint8_t *base, const UpJob *jobs, int n, int threads);

// launchers (all async on cu->st)
// B = number of sequences (grid.y); per-sequence buffers are contiguous. ctx = KV/prompt slots per sequence.
void k_embed(Cu *cu, int B, CUdeviceptr w, int nb, CUdeviceptr state, CUdeviceptr y);
void k_rmsnorm_q8(Cu *cu, int B, CUdeviceptr x, CUdeviceptr w, int n, float eps, Q8Buf o);
void k_q8_act(Cu *cu, int B, int op, CUdeviceptr x, CUdeviceptr y, int n, Q8Buf o);
void k_matvec(Cu *cu, int type, CUdeviceptr w, int rows, int cols, Q8Buf x, CUdeviceptr y, int acc);
// batched: ntok in {8,16,32,64}; x token-major [ntok][cols] q8, y token-major [ntok][rows]
// multi-token dp4a matvec, bit-identical per token to k_matvec: ntok in {1,2,4} or a multiple of 8
// h = q8(silu(Wg x) * (Wu x)), Q4_K Wg/Wu, one token, rows % 32 == 0; bit-identical to 2x k_matvec + k_q8_act
void k_ffn_gu(Cu *cu, CUdeviceptr wg, CUdeviceptr wu, int rows, int cols, Q8Buf x, Q8Buf o);
// three single-token matvecs on the same x in one launch (w0, w1 Q4_K; w2 Q4_K or Q6_K); R = 1 rows per warp
void k_matvec3(Cu *cu, int type2, CUdeviceptr w0, CUdeviceptr y0, int r0, CUdeviceptr w1, CUdeviceptr y1, int r1,
               CUdeviceptr w2, CUdeviceptr y2, int r2, int cols, Q8Buf x);
void k_matvec_nt(Cu *cu, int type, CUdeviceptr w, int rows, int cols, int ntok, Q8Buf x, CUdeviceptr y, int acc);
void k_gemm(Cu *cu, int type, CUdeviceptr w, int rows, int cols, int ntok, Q8Buf x, CUdeviceptr y, int acc);
// Q8Buf view of token t of a token-major q8 buffer with n values per token
Q8Buf q8_at(Q8Buf b, int n, int t);
void k_qk_norm_rope(Cu *cu, int B, int ctx, CUdeviceptr q, CUdeviceptr k, CUdeviceptr v, CUdeviceptr qn, CUdeviceptr kn,
                    CUdeviceptr rope, CUdeviceptr state, CUdeviceptr kc, CUdeviceptr vc, float eps, int nh, int nkv);
void k_attn(Cu *cu, int B, int ctx, CUdeviceptr q, CUdeviceptr kc, CUdeviceptr vc, CUdeviceptr state, CUdeviceptr out,
            int nh, int nkv, float scale, const Q8Buf *oq);   // oq != NULL: also write out as q8 (== k_q8_act op 0)
void k_argmax_step(Cu *cu, int B, int ctx, CUdeviceptr logits, int n, CUdeviceptr state, CUdeviceptr prompt, CUdeviceptr hist);
