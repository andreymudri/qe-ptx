# qe: a hand-written PTX engine for Qwen3-8B (abliterated, Q4_K_M) vs Ollama, with Lean 4 ceilings

Machine: Ryzen 7 5700X, RTX 2060 SUPER (sm_75, 34 SMs, 8 GiB, 200 W cap), driver 620.85, Ollama 0.40.19.
Model: `richardyoung/qwen3-8b-abliterated:Q4_K_M` (the local GGUF blob, read-only, mmapped in place).
Date: 2026-12-17. Raw data: `results/*.json`.

## Short answer

1000× over Ollama is **not physically reachable on this GPU for any throughput or energy metric**.
`proofs/Roofline.lean` proves this from constants measured on this machine (table below). The only
metric that reaches 1000× is binary size: `qe` is 510,704 B (kernels embedded as cubins), against
703,507,162 B for Ollama's binary and libraries (1,377×). The engine beats Ollama single-stream by 1.23×,
batched by 1.75× (best vs best), starts 6.4× faster (0.68 s spawn → first token) and uses less VRAM
(4,586 vs 4,744 MiB), reaching 81% of the bandwidth ceiling single-stream.

## Results per metric

Ceilings are the Lean theorems in `proofs/Roofline.lean`. "Needed" is 1000 × Ollama.

| Metric | Ollama | qe | qe / Ollama | Proven ceiling | Ceiling / Ollama | 1000× reachable? | Theorem |
|---|---|---|---|---|---|---|---|
| Single-stream tok/s (one pass per token) | 63.93 | **78.39** | 1.23× | 96.26 | 1.51× | **No** (needs 63,930) | `single_ceiling`, `single_not_1000x` |
| Single-stream tok/s, any schedule (speculative decoding) | 63.93 | n/a | n/a | 9,661 | 151× | **No** | `compute_ceiling`, `single_not_1000x_any_schedule` |
| Batched aggregate tok/s (best N) | 427.4 (N=16) | **747.0** (N=32) | 1.75× | 9,661 | 22.6× | **No** (needs 427,400) | `batched_not_1000x` |
| Single-stream tok/J | 0.321 | **0.394** | 1.23× | 4.315 (one pass per token) | 13.4× | **No** (needs 320.8) | `single_energy_not_1000x` |
| Single-stream tok/J, any schedule | 0.321 | n/a | n/a | 161 | 502× | **No** | `single_energy_not_1000x_any_schedule` |
| Batched tok/J (best N) | 2.246 (N=16) | **3.762** (N=32) | 1.67× | 161 | 72× | **No** (needs 2,246) | `batched_energy_not_1000x` |
| Start → first token (spawn, warm page cache) | 4.358 s | **0.678 s** | 6.4× faster | ≥ 46.6 ms | 94× | **No** (needs 4.4 ms) | `startup_floor`, `startup_not_1000x` |
| VRAM (per process) | 4,744 MiB (ctx 512/slot) | **4,588 MiB** (ctx sized per request) | 0.97× | 1000× less forces ≤ 3.44 tok/s | n/a | **No** at ≥ 1/10 of Ollama's speed | `vram_1000x_ceiling`, `vram_not_1000x` |
| Host RSS | 1.02 GB | **579 MB** (includes the 350 MB token_embd, kept in pinned host memory) | 1.8× smaller | no proof (mostly the CUDA driver context) | n/a | not decided | n/a |
| Binary + libraries | 703.5 MB | **510.7 KB** | **1,377× smaller** | witness | n/a | **Yes** | `binary_1000x_witness` |

Batched sweep (aggregate tok/s and tok/J, same 3 prompts cycled, 256 tokens each):

| N | Ollama tok/s | qe tok/s | ratio | Ollama tok/J | qe tok/J |
|---|---|---|---|---|---|
| 1 | 63.4 | 76.2 | 1.20 | 0.318 | 0.384 |
| 2 | 108.2 | 124.9 | 1.15 | 0.545 | 0.628 |
| 4 | 140.3 | 194.5 | 1.39 | 0.707 | 0.986 |
| 8 | 164.9 | 308.9 | 1.87 | 0.838 | 1.566 |
| 16 | 427.4 | 522.8 | 1.22 | 2.246 | 2.638 |
| 32 | 254.9 | 747.0 | 2.93 | 2.026 | 3.762 |

Startup detail (qe, `QE_TIMING=1`): file open + tokenizer 0.03 s, waiting for cuInit + context 0.07–0.16 s
(runs on its own thread from t = 0), weight upload 0.42 s (4.32 GB at 10.2 GB/s, PCIe measured 13.14 GB/s),
graph capture < 1 ms, prefill of the prompt in 64-token exact chunks (~300 tok/s). Floor: context 0.12 s +
4.32 GB / 13.14 GB/s = 0.45 s. With a cold page cache (model evicted with `posix_fadvise(DONTNEED)`) load
is 1.66 s against a disk floor of 1.40 s (5.02 GB at 3.6 GB/s through LUKS).

## Energy: clocks and power limits (`bench/power_sweep.sh`, `results/power.json`)

At stock settings the card runs at its 200 W cap even for single-stream decode. Locking the SM clock
(`nvidia-smi -lgc 300,<MHz>`, root) or lowering the power limit trades a little speed for much less power.
Memory stays at 6801 MHz in every row. The stock settings were restored after the sweep.

| Setting | Single tok/s | W | tok/J | B=32 tok/s (128 tok) | W | tok/J |
|---|---|---|---|---|---|---|
| stock (~1800 MHz) | 78.64 | 198.8 | 0.396 | 826.5 | 198.4 | 4.17 |
| SM ≤ 1650 MHz | 77.94 | 175.9 | 0.443 | 810.8 | 189.7 | 4.27 |
| SM ≤ 1500 MHz | 76.16 | 155.9 | 0.489 | 752.7 | 157.2 | 4.79 |
| SM ≤ 1350 MHz | 73.06 | 136.8 | 0.534 | 691.0 | 134.2 | 5.15 |
| SM ≤ 1200 MHz | 68.42 | 123.4 | 0.555 | 624.5 | 117.8 | 5.30 |
| SM ≤ 1000 MHz | 58.50 | 106.1 | 0.551 | 522.6 | 100.7 | 5.19 |
| power limit 150 W | 75.56 | 148.6 | 0.508 | 733.0 | 147.9 | 4.96 |
| power limit 125 W | 68.46 | 122.1 | **0.561** | 648.0 | 122.0 | **5.31** |

SM ≤ 1500 MHz costs 3.2% single-stream speed for +24% tok/J. The best single-stream tok/J (0.561 at 125 W)
is 1.75× Ollama's stock 0.321, and the best B = 32 figure is 5.31 tok/J; Ollama was not re-measured under these settings and would gain too. Decode
speed follows the core clock below ~1500 MHz, so it is not purely memory-bound: the small kernels and the
matvec tails are clock-bound.

## Where the ceilings come from

All constants are integers in the theorems, with their sources:

| Constant | Value | Source |
|---|---|---|
| Bytes read per token W | 4,671,768,832 | `tools/model_counts.py` → `results/model_counts.json` |
| MACs per token P | 7,568,097,280 | same |
| On-chip storage C | 16,449,536 B | L2 + register files + L1/smem, generous |
| DRAM bandwidth | 448.06 GB/s pin rate (measured 425.3) | `bench/hw.sh` → `results/hw.json` |
| int8 tensor-core peak | 130.49 TOPS measured; bound uses 146.2 at max clock 2100 MHz | same |
| int4 / 1-bit tensor-core peak | 260.98 / 1043.96 TOPS measured | same |
| Idle board power | 22.31 W | same |
| Sustained int8 power | 180.96 W at 128.48 TOPS → 2.47 pJ/MAC marginal | same |
| PCIe | 16 GB/s bound (gen3 x16 15.75; measured 13.14) | same |

The proven ceilings use the *larger* of measured and device-attribute peak values (pin bandwidth, max-clock
tensor rate, PCIe gen3 x16), so they are upper bounds even if a better kernel beats our probes. With the
measured constants alone the ceilings are tighter: 91.4 tok/s single-stream (425.3 GB/s) and 8,621 tok/s
for any schedule (130.49 TOPS). Every "No" verdict holds under both.

Model assumptions, stated as hypotheses of each theorem:

1. **One pass per token reads the weights.** Only on-chip storage (C) can survive between passes,
   so each token moves ≥ W − C bytes from DRAM. Batch-1 decode is therefore memory-bound at 96.26 tok/s.
2. **Exact computation costs ≥ P MACs per emitted token, whatever the schedule.** Batching and
   speculative decoding only reuse weight reads; they still compute every weight for every token.
   The fastest exact q4×q8 path on this chip is int8 MMA. int4 needs 2 passes for an 8-bit activation
   and 1-bit needs 32 bit-plane passes (`int8_is_fastest_exact`), so the MAC rate is ≤ 73.1 T/s.
   That gives 9,661 tok/s for any schedule, 22.6× above Ollama's best batched number.
3. **Energy (empirical axioms).** The board draws ≥ idle power while running. Each MAC costs ≥ 1/3
   of the measured 2.47 pJ marginal energy; the factor 3 is a margin for lower voltage and clocks.
   The probe uses constant operands, which toggle little, so the measured pJ/MAC is itself optimistic.
   These two axioms are the weakest premises: they are measurements, not physics. Even so, the
   single-stream verdict has 2× margin (161 vs 320.8 tok/J needed) and the batched verdict 14×.
4. **Startup.** The first token needs one full pass of weights delivered from host memory. That is
   at most 100 GB/s on any path; the real DDR4 limit is ≤ 51.2 GB/s and PCIe is 16 GB/s. A server that
   keeps weights resident doesn't have a "cold start"; that is a different metric.

Quantization or distillation to a smaller model changes the model, so it is out of scope.
Changing the model would move W and P; the proofs are about this model's weights.

## How the engine works

- About 1,200 lines of C (including the tokenizer and GGUF reader) on the CUDA driver API (no runtime, cuBLAS or llama.cpp). Kernels are 1,118 lines of hand-written PTX (`src/kernels.ptx`),
  plus a generator for the int8 tensor-core GEMMs (`tools/gen_mma.py` → `src/kernels_mma.ptx`). Both are embedded with `.incbin`
  and JIT-compiled at start.
- Batch 1: fused RMSNorm→q8 activation quantization, then a `dp4a` matvec straight on the Q4_K / Q6_K blocks
  (377–395 GB/s on large matrices). After that come fused qk-norm + RoPE + KV write, attention, and an
  on-GPU argmax that updates the sequence state. One step is a CUDA graph with no host round trip.
- Batched: `mma.sync.m8n8k16` s8×u8 GEMMs on the quantized blocks. Activations are staged in shared
  memory with a conflict-free layout. Weights are software-pipelined through registers. The mma computes
  transposed tiles (activations as A), so a lane holds one token and two weight rows and loads that token's
  scales once for both rows; these broadcast loads were the limit (removing them cut `ffn_up` at B = 32 from
  236 to 147 µs). At 32 tokens a warp covers 16 rows. A deterministic split-K uses a workspace plus an
  ordered reduction instead of float atomics.
- Correctness: greedy output equals llama.cpp's on 3 prompts until a near-tie. `tests/logit_gap.c` shows
  the prompt-1 divergence at token 37 is a 0.19-logit tie, and there qe picks the fp32 reference's
  token while llama.cpp does not.
- Batched vs single-stream: with `--exact` (multi-token matvec for every matrix) every sequence equals its
  single-stream tokens for all 64 tokens at B = 2..32 on 32 prompts (`results/test_batch.txt`). The default
  GEMM path sums floats in another order, which flips near-tie argmaxes: 15 of 32 sequences stay identical for
  64 tokens at B = 32 (9/16 at B = 16, 6/8 at B = 8; the first divergence comes at token 6 to 63). Before this
  was measured, this report said batched output was always identical; that was checked on only 3 prompts.
  `--exact` costs speed: 297 / 320 / 329 tok/s at B = 8 / 16 / 32 against 350 / 592 / 841 for the GEMM.

## Reproduce

```sh
make qe test                                  # build + tokenizer/kernel/GEMM tests (GPU)
python3 -I tests/test_engine.py               # greedy vs llama.cpp ids (results/ref_tokens.json)
python3 -I tests/test_batch.py 8 32           # batched --exact == single-stream, token for token
make build/test_ref && python3 -I tests/ref_case.py 0 | build/test_ref <model>   # fp32 CPU reference
make build/logit_gap && python3 -I tests/ref_case.py 1 | build/logit_gap <model> 40
bench/hw.sh                                   # results/hw.json: bandwidth, tensor-core peaks, power
python3 -I tools/model_counts.py <model>      # results/model_counts.json
python3 -I bench/ollama_bench.py              # results/ollama.json (own ollama serve on :11500)
bench/engine_bench.sh                         # results/engine.json
cd proofs && lake build                       # Lean 4 theorems
```

## Known limitations

- **The Lean proofs have not been checked by `lake build` yet.** Installing Lean (elan) was blocked
  by the session's permission check. The arithmetic of every bound was checked in exact rational
  arithmetic in Python, but the Lean acceptance criterion is open until `lake build` runs.
- B = 16 is 1.22× Ollama: the int8 tensor-core GEMM runs from 16 tokens up and for Q4_K weights at B = 8
  (B < 8 and Q6_K at B = 8 use the exact multi-token matvec). It reaches 12–17% of int8 peak. Per 32-weight
  sub-block every output needs a float scale step (exact numerics), and its shared-memory scale loads and
  register pressure, not the tensor cores, set the speed (ablation in `tools/gen_mma.py`).
- Batched mode prefills in lock-step (one prompt token per step); single-stream prefill is exact and chunked.
- The attention kernel keeps all scores in shared memory: ctx ≤ 4096. The default KV cache is f16 (like
  llama.cpp), so B = 64 with 256-token generations does not fit in 8 GiB (2.87 GB of KV). `--kv8` stores K/V as
  int8 with an f16 scale per 32 dims (47% less KV memory): B = 64 then runs at 805–813 tok/s aggregate, the best
  batched number, and B = 32 needs 5,278 instead of 5,854 MiB. It costs ~1% speed (attention is not limited by
  KV bytes at these lengths) and changes attention numerics slightly: against llama.cpp's greedy ids it
  diverges at tokens 47 / 37 / 64 (f16: 47 / 37 / 56); `tests/test_engine.py --kv8` runs in `make test`.
- The tok/J rows of the main table are at stock clocks (200 W cap); see the energy section for locked clocks.
- Batched GEMMs reach 10–15% of int8 peak. There is no profiler on this machine (ncu/nsys are absent), so the
  remaining limit was found by ablation only.
- Sampling is greedy only.
- The greedy reference is llama.cpp's `llama-server` (the binary Ollama ships), not Ollama's API: Ollama
  doesn't return token ids. Ollama's response text matches that reference up to tokens 47 / 37 / 56,
  the same divergence points as qe.
- Both engines are now measured the same way: VRAM is per-process (`nvidia-smi --query-compute-apps`), and
  startup runs from spawning the process to the first generated token, with a warm page cache.
- Exactness is tested kernel by kernel: `test_gemm` checks with memcmp that the multi-token matvecs (acc 0 and 1,
  Q4_K and Q6_K `ffn_down`), the fused `ffn_gu` and `matvec3` kernels and `rmsnorm_q8` (against a host emulation
  of its float sequence) are bit-identical to the single-token kernels; `test_batch.py` checks `--exact` batches
  of B = 2..32 against single-stream token for token and reports where the default GEMM path diverges.
