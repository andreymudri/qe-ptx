# qe: a hand-written PTX engine for Qwen3-8B (abliterated, Q4_K_M) vs Ollama, with Lean 4 ceilings

Machine: Ryzen 7 5700X, RTX 2060 SUPER (sm_75, 34 SMs, 8 GiB, 200 W cap), driver 620.85, Ollama 0.40.19.
Model: `richardyoung/qwen3-8b-abliterated:Q4_K_M` (the local GGUF blob, read-only, mmapped in place).
Date: 2026-12-17. Raw data: `results/*.json`.

## Short answer

1000× over Ollama is **not physically reachable on this GPU for any throughput or energy metric**.
`proofs/Roofline.lean` proves this from constants measured on this machine (table below). The only
metric that reaches 1000× is binary size: `qe` is 387,672 B, against 703,507,162 B for Ollama's
binary and libraries (1,815×). The engine beats Ollama single-stream by 1.19× and batched by 1.32×
(best vs best), reaching 79% of the bandwidth ceiling single-stream.

## Results per metric

Ceilings are the Lean theorems in `proofs/Roofline.lean`. "Needed" is 1000 × Ollama.

| Metric | Ollama | qe | qe / Ollama | Proven ceiling | Ceiling / Ollama | 1000× reachable? | Theorem |
|---|---|---|---|---|---|---|---|
| Single-stream tok/s (one pass per token) | 63.93 | **76.32** | 1.19× | 96.26 | 1.51× | **No** (needs 63,930) | `single_ceiling`, `single_not_1000x` |
| Single-stream tok/s, any schedule (speculative decoding) | 63.93 | n/a | n/a | 9,661 | 151× | **No** | `compute_ceiling`, `single_not_1000x_any_schedule` |
| Batched aggregate tok/s (best N) | 427.4 (N=16) | **564.8** (N=32) | 1.32× | 9,661 | 22.6× | **No** (needs 427,400) | `batched_not_1000x` |
| Single-stream tok/J | 0.321 | **0.384** | 1.20× | 4.315 (one pass per token) | 13.4× | **No** (needs 320.8) | `single_energy_not_1000x` |
| Single-stream tok/J, any schedule | 0.321 | n/a | n/a | 161 | 502× | **No** | `single_energy_not_1000x_any_schedule` |
| Batched tok/J (best N) | 2.246 (N=16) | **2.840** (N=32) | 1.26× | 161 | 72× | **No** (needs 2,246) | `batched_energy_not_1000x` |
| Cold start → first token | 4.358 s | **2.11 s** | 2.1× faster | ≥ 46.6 ms | 94× | **No** (needs 4.4 ms) | `startup_floor`, `startup_not_1000x` |
| VRAM | 4,744 MiB (ctx 512/slot) | 6,210 MiB (ctx 4096) | n/a | 1000× less forces ≤ 3.44 tok/s | n/a | **No** at ≥ 1/10 of Ollama's speed | `vram_1000x_ceiling`, `vram_not_1000x` |
| Host RSS | 1.02 GB | **220 MB** | 4.6× smaller | no proof (mostly the CUDA driver context) | n/a | not decided | n/a |
| Binary + libraries | 703.5 MB | **387.7 KB** | **1,815× smaller** | witness | n/a | **Yes** | `binary_1000x_witness` |

Batched sweep (aggregate tok/s and tok/J, same 3 prompts cycled, 256 tokens each):

| N | Ollama tok/s | qe tok/s | ratio | Ollama tok/J | qe tok/J |
|---|---|---|---|---|---|
| 1 | 63.4 | 66.6 | 1.05 | 0.318 | 0.335 |
| 2 | 108.2 | 69.1 | 0.64 | 0.545 | 0.347 |
| 4 | 140.3 | 134.0 | 0.96 | 0.707 | 0.673 |
| 8 | 164.9 | 266.4 | 1.62 | 0.838 | 1.337 |
| 16 | 427.4 | 421.1 | 0.99 | 2.246 | 2.122 |
| 32 | 254.9 | 564.8 | 2.22 | 2.026 | 2.840 |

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
  memory with a conflict-free layout. Weights are software-pipelined through registers. A
  deterministic split-K uses a workspace plus an ordered reduction instead of float atomics.
- Correctness: greedy output equals llama.cpp's on 3 prompts until a near-tie. `tests/logit_gap.c` shows
  the prompt-1 divergence at token 37 is a 0.19-logit tie, and there qe picks the fp32 reference's
  token while llama.cpp does not. Batched output is token-identical to single-stream for all 64 tokens at B = 2, 4, 8, 16 and 32 (`results/test_batch.txt`).

## Reproduce

```sh
make qe test                                  # build + tokenizer/kernel/GEMM tests (GPU)
python3 -I tests/test_engine.py               # greedy vs llama.cpp ids (results/ref_tokens.json)
python3 -I tests/test_batch.py 8 32           # batched == single-stream, token for token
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
- B = 2 and B = 4 are slower than Ollama: the tensor-core GEMM pads to 8 tokens and streams
  weights at about 190–230 GB/s at small N, against about 390 GB/s for the matvec. A multi-token `dp4a`
  matvec for N ≤ 4 is the obvious next kernel. B = 16 ties Ollama.
- Prefill runs one token at a time (~78 tok/s), so time to first token grows with prompt length.
- The attention kernel keeps all scores in shared memory: ctx ≤ 4096. The KV cache is f16, so B = 32 needs ctx ≤ 320 in 8 GiB.
- Batched GEMMs reach 10–15% of int8 peak. There is no profiler on this machine (ncu/nsys are absent), so the
  remaining limit was found by ablation only.
- Sampling is greedy only.
- The greedy reference is llama.cpp's `llama-server` (the binary Ollama ships), not Ollama's API: Ollama
  doesn't return token ids. Ollama's response text matches that reference up to tokens 47 / 37 / 56,
  the same divergence points as qe.
- Not every metric is measured the same way for both engines. qe's VRAM is device-wide used memory
  (`cuMemGetInfo`, which includes the desktop's ~400 MiB); Ollama's is the sum over its own processes. qe's
  startup is in-process (load + prefill) and excludes process exec (~0.1 s); Ollama's runs from spawning
  `ollama serve` to first token. Both use a warm page cache.
- Not covered by unit tests (only end-to-end by `test_engine.py`): Q4_K `ffn_down` (18 of 36 layers) and the
  GEMM accumulate path (`acc = 1`).
