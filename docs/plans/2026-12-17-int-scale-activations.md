# Integer sub-block scales: q8 activations with one scale per 128 values

## Statement

"keep working on improving every single direction" (standing goal), and the user's answer to the per-256 question:
"Prototype GEMM first (Recommended)" — "Build only the Q4_K GEMM with integer sub-block scales and tensor-core min
term, time it at B=16/32 with test_gemm. Continue to the full change only if ffn_up B=32 gets below ~95 µs;
otherwise stop and record why." The prototype measured ffn_up B=32 91.5 µs (from 120.1), so the full change goes
ahead. Earlier standing decision: "Keep exact numerics" = batched output stays token-identical to single-stream.

## Acceptance

- A1: every batched run is token-identical to single-stream (tests/test_batch.py, B = 2, 3, 4, 8, 16, 24, 32, 64).
- A2: GEMM == matvec byte for byte at every shape and B (test_gemm), and GPU q8 producers match the host reference.
- A3: `make test` passes, including the greedy agreement with llama.cpp in tests/test_engine.py (f16 and --kv8)
  with its existing thresholds (no loosening).
- A4: batched B = 32 aggregate tok/s improves by at least 8% over 953.6 (bench/engine_bench.sh); otherwise the
  change is reverted and the result recorded.
- A5: single-stream decode tok/s is not worse than 79.5 by more than 1% (noise band).
- A6: docs/REPORT.md, proofs/Roofline.lean constants and the vault note reflect the measured result.

## Destination

One activation format everywhere: int8 values, one f32 scale per 128 values, one int32 sum per 32 values; every
matmul computes per 128-value half-block an exact integer dot product with the integer sub-block scales and applies
the float scales with two fmas, in the same order in the GEMM and in every matvec.

## Global Constraints

- PTX for sm_75 only; generated kernels come from tools/gen_*.py, hand kernels live in src/kernels.ptx
  (re-run tools/gen_kv8.py then tools/gen_fuse.py after editing qk_norm_rope / attn_decode).
- Bit-identity between GEMM and matvec is checked with memcmp; never loosen a test tolerance to pass.
- GPU commands run unsandboxed, one GPU process at a time, `nice -n 19` for test suites.
- Commits local on branch ptx-engine, message ends with the Co-Authored-By line; no push.
- Revert everything (git checkout) if A4 or A5 fails.

## Format (all tasks)

Per token, n values (n % 128 == 0):
- `q[n]` int8, `d[n/128]` f32 = amax/127 of the 128-block (0 if amax == 0), `q = cvt.rni(v * (127/amax))`
  (div.rn for both, as the current per-32 code),
- `s[n/32]` int32 = sum of the 32 q of each sub-block (replaces the f32 scaled sums).
Buffers keep their current sizes (d is over-allocated by 4x).

Dot product of a weight row with token x, per 256-weight block b, halves h = 0, 1 (128 values each):
- Q4_K: `I_h = sum_{j in half h} sc_j * dot_j` (dot_j = exact int dot of the 32 nibbles with q),
  `M_h = sum_{j in half h} m_j * s_j`; `a = fma(d * dx_h, cvt.rn(I_h), a); a = fma(-dmin * dx_h, cvt.rn(M_h), a)`
  for h = 0 then 1 (d, dmin = f16 block scales as f32).
- Q6_K: `I_h = sum_{i in half h} sc_i * dot16_i` (q-32 signed, 16-value sub-blocks); `a = fma(d * dx_h, cvt.rn(I_h), a)`.
Split-K slices and their ordered reduction stay as they are.

### Task 1: host reference format and quantizer

**Files:**
- Modify: `src/quant.c`
- Modify: `src/quant.h`
- Modify: `src/cu.h`

- [ ] Step 1: q8 quantizer on the host for the new format (used by test_gemm / test_kernels / ref.c) and a host dot
  product implementing the chain above for Q4_K and Q6_K (int64 checks for the int ranges).
- [ ] Step 2: update the Q8Buf comment in cu.h (s = int32 sums, d per 128).

### Task 2: q8 producers on the GPU

**Files:**
- Modify: `src/kernels.ptx`
- Modify: `tools/gen_kv8.py`
- Modify: `tools/gen_fuse.py`
- Modify: `tools/gen_ord.py`
- Test: `tests/test_kernels.c`

**Depends:** T1

- [ ] Step 1: rmsnorm_q8: per 128-block amax over 4 warps (smem), d per 128, int sums per 32.
- [ ] Step 2: q8_act (op 0 and op 1): a CTA of 256 threads quantizes two 128-blocks.
- [ ] Step 3: attn_decode q8 output (one head = one 128-block); regenerate kv8 and fuse variants.
- [ ] Step 4: ordmv_gu h output (CTA of 128 rows = one block) and ordmv_mixn in-CTA quantization (slices are
  multiples of 256), emulating the new rmsnorm_q8 order bit for bit.
- [ ] Step 5: test_kernels compares each producer with the host quantizer (exact q, d, s).

### Task 3: GEMM with integer sub-block scales

**Files:**
- Modify: `tools/gen_mma.py`
- Modify: `src/kernels_mma.ptx`
- Test: `tests/test_gemm.c`

**Depends:** T1

- [ ] Step 0: every step that edits a generator re-runs it (src/kernels_mma.ptx, src/kernels_mv.ptx are generated).
- [ ] Step 1: from docs/plans/proto2-gemm-int-scales.patch: int accumulators per half-block, sc via IMAD, min term
  by two s8 x u8 mma per half (s lo/hi bytes staged in smem from the int sums), dx per half from the d tile.
- [ ] Step 2: Q6_K the same (16-value scales, no min term).
- [ ] Step 3: test_gemm: GEMM vs host chain within float tolerance, and the existing memcmp vs matvec.

### Task 4: matvecs in the same order

**Files:**
- Modify: `tools/gen_ord.py`
- Modify: `src/kernels_mv.ptx`
- Test: `tests/test_gemm.c`

**Depends:** T1, T3

- [ ] Step 1: ordmv_q4k / ordmv_q6k / ordmv_mix / ordmv_gu / ordmv_mixn: dp4a dot products, IMAD with the integer
  scales, two fmas per half-block, same cvt.rn.
- [ ] Step 2: test_gemm memcmp GEMM == matvec at every shape, acc 0/1, B = 1..64.

### Task 5: engine, tests, measurement, docs

**Files:**
- Modify: `src/engine.c`
- Modify: `src/cu.c`
- Modify: `src/ref.c`
- Modify: `docs/REPORT.md`
- Modify: `proofs/Roofline.lean`
- Modify: `results/engine.json`
- Modify: `results/test_batch.txt`

**Depends:** T2, T3, T4

- [ ] Step 1: wiring (buffer sizes, staging pointers), `make test`, tests/test_batch.py.
- [ ] Step 2: mutation checks (swap two sub-block scales in the matvec only -> test_gemm FAIL; drop the min term
  in the GEMM only -> FAIL).
- [ ] Step 3: bench/engine_bench.sh; keep only if B = 32 >= 1.08 x 953.6 (A4) and single-stream >= 0.99 x 79.5 (A5),
  else revert; update REPORT, Lean constants, vault.

## Outcome (2026-12-17): reverted

Built in full: all producers (rmsnorm_q8, q8_act, attention q8 output and its kv8 and fused copies, ordmv_gu,
ordmv_mixn) and all consumers (gemm_q4k/q6k, ordmv_*). The diff is in `docs/plans/int-scale-activations-q128.patch`.

- test_gemm: 102/102 bit-identical (GEMM == matvec, multi == separate, gu == matvec + q8_act, rmsnorm == host).
- GEMM B = 32: ffn_up 120.1 → 112.6 µs, ffn_down 147.6 → 135.0, output 1573 → 1412. RG = 1 at NT = 4 was
  slower (131.9 µs). The 4-mma min term (lo/hi × two halves) and a 44-byte spill keep Q4_K above the
  prototype's 91.5 µs.
- End to end: B = 1 79.11 → 79.05 tok/s; B = 32 1060.8 → 1103.7 tok/s (+4.0%).
- Logits vs the fp32 CPU reference (tests/logit_gap.c, token 0 of the three chat prompts), RMS over the vocab:
  old 0.065 / 0.078 / 0.096, new 0.128 / 0.136 / 0.393; max error over the top-50 logits 0.15 / 0.31 / 0.15 →
  0.31 / 0.38 / 0.99.
- test_engine fails: prompt 1 diverges at token 0 (8420 vs llama.cpp's 39814, margin 0.048).

Reverted under the acceptance rule: test thresholds are not loosened, and the user chose exact numerics. A
4% batched gain does not pay for 2–4× the logit error.
