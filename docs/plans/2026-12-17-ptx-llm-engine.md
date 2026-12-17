# PTX LLM engine for qwen3-8b-abliterated, with roofline proofs

## Statement

"i'd like you to build an llm engine as efficienctly as possible. 1000 times more efficient than
ollama, you will need to study and also prove to me what is possible or not, i will not accept
unjustified with nothing to show denials. you are allowed to research as much as needed, use lean
and build in assembly. youll use the abliterated model that is local"

Clarified (AskUserQuestion, 2026-12-17): "lean" = Lean 4 machine-checked proofs; target = GPU
(RTX 2060 SUPER) with hand-written PTX; metrics = single-stream tok/s, batched throughput,
footprint & startup, tokens per joule.

## Destination

A working inference engine (C host + hand-written PTX kernels) that runs
`richardyoung/qwen3-8b-abliterated:Q4_K_M` on the RTX 2060 SUPER and produces the same greedy
tokens as Ollama. Every claim about how much faster it is than Ollama, or can be, rests on a
measurement in `results/` or a Lean 4 theorem in `proofs/` that checks with `lake build`.

## Acceptance

- The engine generates text from the local abliterated GGUF on the GPU; greedy output matches Ollama (temperature 0) on the first 32 tokens of 3 fixed prompts.
- Ollama is measured on the same machine for all four metrics: single-stream tok/s, batched aggregate tok/s, footprint and startup, and tokens per joule.
- The engine is measured on the same four metrics with the same prompts.
- Hardware ceilings (GPU memory bandwidth, tensor-core FLOP/s) are measured on this GPU by our own PTX probes, not taken from spec sheets.
- Lean 4 theorems, checked by `lake build`, prove the single-stream upper bound and the batched upper bound from those measured constants, and prove whether 1000× over the measured Ollama number is reachable for each metric.
- `docs/REPORT.md` reports, per metric: Ollama, the engine, the proven ceiling, and the ratio, with the commands to reproduce them.

## Global Constraints

- Engine GPU code: hand-written PTX only (`.ptx` files loaded with `cuModuleLoadData`), no CUDA C kernels; `ptxas` may be used only to validate and inspect.
- Engine host: C11, links only libc, libm, pthreads and `libcuda.so` (driver API); no cudart, no cuBLAS.
- Target: sm_75 (RTX 2060 SUPER, 8 GiB, 448 GB/s spec), driver 620.85, CUDA 13.5 toolchain at /opt/cuda.
- Model: `/var/lib/ollama/blobs/sha256-d3d1f4bba1791055f8906f95aa63fc80d03ddde9ae2ef8a78f46654892a8720b` (read-only; never copied into the repo).
- Heavy jobs (benchmarks, builds) run with `nice -n 19`, one at a time, never alongside another GPU benchmark; check `uptime` and record it in each results file.
- Benchmarks record date, GPU clocks, power limit and load average next to every number.
- Python only for bench/tooling scripts, stdlib only, run with `python3 -I`.
- Lean 4 via elan in ~/.elan, no Mathlib (Nat/Int arithmetic with `decide`/`omega`/`norm_num`-free proofs).
- Commit messages: single-line, conventional-commit style, English.

## Out of Scope

- CPU (AVX2) execution path — the user chose the GPU target; the CPU reference in T4 exists only to check correctness.
- Other models (qwen3-coder 30B) — the request names the abliterated model.
- An HTTP/OpenAI-compatible server — the efficiency claims don't depend on it; the CLI is enough to measure them.
- Changing the system Ollama service configuration — baselines run a separate user-owned `ollama serve` on another port.

## Not Yet Specified

- Can a fused Q4_K matvec beat ~85% of measured bandwidth on Turing (T5/T6 measurements will tell)?

### Task 1: hardware ceilings probe

**Files:**
- Create: `bench/probe.c`
- Create: `bench/probe_bw.ptx`
- Create: `bench/probe_mma.ptx`
- Create: `results/hw.json`

- [ ] **Step 1:** PTX streaming-read kernel (`ld.global.nc.v4.u32`, grid-stride, 1 GiB buffer, XOR reduce to defeat DCE); time 20 runs with cuEvents; report best and median GB/s.
- [ ] **Step 2:** PTX `mma.sync.aligned.m16n8k8.row.col.f32.f16.f16.f32` loop kernel from registers; report peak tensor TFLOP/s (fp16 in, fp32 acc), plus fp32 FMA peak.
- [ ] **Step 3:** Sample board power (nvidia-smi, 10 Hz) at idle and during the bandwidth probe; measure PCIe host→device upload GB/s and page-cache read GB/s of the model file.
- [ ] **Step 4:** Write `results/hw.json` with bandwidth, TFLOP/s, idle and busy power, PCIe and page-cache GB/s, clocks, power limit, uptime.

### Task 2: Ollama baseline

**Files:**
- Create: `bench/ollama_bench.py`
- Create: `results/ollama.json`

- [ ] **Step 1:** Start a user-owned `ollama serve` (`OLLAMA_HOST=127.0.0.1:11500`, `OLLAMA_MODELS` pointing at a dir with symlinked manifests/blobs, `OLLAMA_NUM_PARALLEL=N`, `OLLAMA_FLASH_ATTENTION=1`, default KV f16) and stop it at the end.
- [ ] **Step 2:** Single stream: 3 fixed prompts, `raw:true`, temperature 0, `num_predict 256`; tok/s = eval_count/eval_duration; save greedy token ids (`context` field) as the correctness reference.
- [ ] **Step 3:** Batched: N concurrent requests for N in 1,2,4,8,16 with `OLLAMA_NUM_PARALLEL=N`; aggregate tok/s.
- [ ] **Step 4:** Footprint/startup: installed binary + libs size, server+runner RSS and VRAM after load, cold time-to-first-token (page cache dropped not possible without root: report warm-cache load time instead, and say so).
- [ ] **Step 5:** Energy: sample `nvidia-smi --query-gpu=power.draw` at 10 Hz during single-stream and batched runs; tokens per joule (GPU board power only; idle power reported separately).

### Task 3: GGUF loader and tokenizer

**Files:**
- Create: `src/gguf.c`
- Create: `src/gguf.h`
- Create: `src/tokenizer.c`
- Create: `src/tokenizer.h`
- Test: `tests/test_tokenizer.c`

- [ ] **Step 1:** mmap the GGUF, parse v3 KV metadata and tensor table, expose `gguf_tensor(name) -> {type, dims, ptr, nbytes}`.
- [ ] **Step 2:** byte-level BPE (gpt2 byte↔unicode map, merges ranks hash table), qwen2 pre-tokenizer regex hand-coded, special tokens `<|im_start|>`, `<|im_end|>`, `<think>` matched first.
- [ ] **Step 3:** Test: token ids equal the prompt ids recorded by T2 for the 3 prompts; decode(encode(s)) == s on a UTF-8 corpus.

**Depends:** T2

### Task 4: CPU reference forward (correctness oracle)

**Files:**
- Create: `src/ref.c`
- Create: `src/ref.h`
- Create: `src/quant.c`
- Create: `src/quant.h`
- Test: `tests/test_ref.c`

- [ ] **Step 1:** Q4_K and Q6_K block dequant identical to ggml (`block_q4_K` 144 B / 256 w, `block_q6_K` 210 B / 256 w).
- [ ] **Step 2:** fp32 qwen3 forward: RMSNorm, Q/K/V, per-head q_norm/k_norm, NeoX RoPE (base 1e6), GQA 32/8, causal softmax, SwiGLU FFN, output norm + LM head.
- [ ] **Step 3:** Test: greedy decode of prompt 1 matches Ollama's first 32 tokens.

**Depends:** T3

### Task 5: PTX kernels, single stream

**Files:**
- Create: `src/kernels.ptx`
- Create: `src/cu.c`
- Create: `src/cu.h`
- Test: `tests/test_kernels.c`

- [ ] **Step 1:** Fused dequant matvec for Q4_K and Q6_K: one warp per output row group, 128-bit non-coherent loads, int8 dot (`dp4a`) on q8-quantized activations, warp shuffle reduce.
- [ ] **Step 2:** rmsnorm, qk-norm+rope, KV append (fp16), decode attention (one CTA per head, online softmax), swiglu, residual add, argmax.
- [ ] **Step 3:** Test each kernel against `src/ref.c` on real layer-0 weights: max relative error < 1e-2 (matvec) / 1e-3 (others).

**Depends:** T4

### Task 6: engine binary, single-stream decode

**Files:**
- Create: `src/main.c`
- Create: `src/engine.c`
- Create: `src/engine.h`
- Create: `Makefile`
- Create: `bench/engine_bench.sh`
- Create: `results/engine.json`

- [ ] **Step 1:** Upload weights once, keep raw GGUF blocks on GPU; capture a whole decode step in a CUDA graph (stream capture via driver API) and replay per token.
- [ ] **Step 2:** CLI `./qe -p "<prompt>" -n 256 --greedy --bench`; prints tok/s, TTFT, load time.
- [ ] **Step 3:** Greedy output matches T2 reference on the 3 prompts (first 32 tokens); measure all four metrics the same way as T2.

**Depends:** T5, T1

### Task 7: batched decode with tensor cores

**Files:**
- Create: `src/kernels_mma.ptx`
- Modify: `src/engine.c`
- Modify: `src/main.c`
- Modify: `results/engine.json`

- [ ] **Step 1:** Q4_K/Q6_K × fp16 activation GEMM for B sequences: dequant tile to shared memory, `mma.sync m16n8k8` fp16→fp32.
- [ ] **Step 2:** Per-sequence KV slots; batched attention; `--batch B` mode generating B independent streams.
- [ ] **Step 3:** Using T2's 3 prompts and T2's N grid (1,2,4,8,16) plus 32 and 64 while VRAM fits: aggregate tok/s, VRAM, and tokens per joule (same 10 Hz power sampling as T2 Step 5); check each stream's greedy output matches its single-stream output.

**Depends:** T6

### Task 8: Lean 4 proofs

**Files:**
- Create: `proofs/lakefile.lean`
- Create: `proofs/lean-toolchain`
- Create: `proofs/Roofline.lean`

- [ ] **Step 1:** Model: decoding n tokens at batch 1 reads ≥ n·(W − C) bytes (W = weight bytes touched per token, C = on-chip storage: L2 + registers + smem), so time ≥ n·(W−C)/BW. Batched: time ≥ 2·P·n/F. Energy: energy ≥ P_floor·time (P_floor = measured idle board power, stated as an empirical axiom), so tokens/J ≤ BW/((W−C)·P_floor) single-stream and ≤ F/(2·P·P_floor) batched. Footprint: VRAM ≥ W bytes resident (otherwise weights stream over PCIe and tok/s ≤ PCIe/W); startup ≥ W/min(page-cache, PCIe) GB/s; binary size has no lower bound beyond the code, so it is decided by a constructive witness (measured sizes).
- [ ] **Step 2:** Instantiate with measured constants (scaled to integers) and prove: single-stream ceiling, batched ceiling, and the decision for "1000× Ollama" per metric (`theorem not_1000x_single : ¬ ...` or a constructive witness where it is reachable).
- [ ] **Step 3:** `lake build` passes with no `sorry`.

**Depends:** T1, T2, T7

### Task 9: report

**Files:**
- Create: `docs/REPORT.md`

- [ ] **Step 1:** Table per metric: Ollama, engine, proven ceiling, engine/Ollama ratio, ceiling/Ollama ratio; link the Lean theorem for each.
- [ ] **Step 2:** Reproduction commands; known limitations.

**Depends:** T8
