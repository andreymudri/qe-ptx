# qe: a hand-written PTX engine for Qwen3-8B (abliterated, Q4_K_M) vs Ollama, with Lean 4 ceilings

Machine: Ryzen 7 5700X, RTX 2060 SUPER (sm_75, 34 SMs, 8 GiB, 200 W cap), driver 620.85, Ollama 0.40.19.
Model: `richardyoung/qwen3-8b-abliterated:Q4_K_M` (the local GGUF blob, read-only, mmapped in place).
Date: 2026-12-17. Raw data: `results/*.json`.

## Short answer

1000× over Ollama is **not physically reachable on this GPU for any throughput or energy metric**.
`proofs/Roofline.lean` proves this from constants measured on this machine (table below). The only
metric that reaches 1000× is binary size: `qe` is 628,728 B (kernels and an n-gram draft table embedded LZMA-compressed; 572,336 B before the HTTP server), against
703,507,162 B for Ollama's binary and libraries (1,119×). The engine beats Ollama single-stream by 1.57× (1.24× at
one pass per token, without its exact speculative decoding),
batched by 2.96× (best vs best; 2.66× without prompt-prefix sharing), starts 8.9× faster (0.49 s spawn → first token), uses less VRAM
(4,598 vs 4,744 MiB) and 7.8× less host memory single-stream (130 MB vs 1.02 GB RSS), reaching 83% of the one-pass-per-token bandwidth ceiling single-stream. Batched output is token-identical
to single-stream output at every batch size (32 prompts × 64 tokens, B = 2..64).

## Results per metric

Ceilings are the Lean theorems in `proofs/Roofline.lean`. "Needed" is 1000 × Ollama.

| Metric | Ollama | qe | qe / Ollama | Proven ceiling | Ceiling / Ollama | 1000× reachable? | Theorem |
|---|---|---|---|---|---|---|---|
| Single-stream tok/s (one pass per token) | 63.93 | **79.54** | 1.24× | 96.26 | 1.51× | **No** (needs 63,930) | `single_ceiling`, `single_not_1000x` |
| Single-stream tok/s, any schedule (speculative decoding) | 63.93 | **100.18** (prompt lookup + n-gram table, exact) | 1.57× | 9,661 | 151× | **No** | `compute_ceiling`, `single_not_1000x_any_schedule` |
| Batched aggregate tok/s (best N) | 427.4 (N=16) | **1265.6** (N=32) | 2.96× | 9,661 | 22.6× | **No** (needs 427,400) | `batched_not_1000x` |
| Single-stream tok/J | 0.321 | **0.400** | 1.25× | 4.315 (one pass per token) | 13.4× | **No** (needs 320.8) | `single_energy_not_1000x` |
| Single-stream tok/J, any schedule | 0.321 | **0.515** (prompt lookup + n-gram table) | 1.61× | 161 | 502× | **No** | `single_energy_not_1000x_any_schedule` |
| Batched tok/J (best N) | 2.246 (N=16) | **6.388** (N=32) | 2.84× | 161 | 72× | **No** (needs 2,246) | `batched_energy_not_1000x` |
| Start → first token (spawn, warm page cache) | 4.358 s | **0.490 s** | 8.9× faster | ≥ 46.6 ms | 94× | **No** (needs 4.4 ms) | `startup_floor`, `startup_not_1000x` |
| VRAM (per process) | 4,744 MiB (ctx 512/slot) | **4,598 MiB** (ctx sized per request) | 0.97× | 1000× less forces ≤ 3.44 tok/s | n/a | **No** at ≥ 1/10 of Ollama's speed | `vram_1000x_ceiling`, `vram_not_1000x` |
| Longest context fully on the GPU (one sequence) | 24,576 with a q4_0 KV cache (28,672 already runs 9% on the CPU; measured 2026-12-10, vault note on Ollama with CUDA on this card) | **40,960**, the model's trained maximum (`--kv4`, or automatic with no flag; f16 19,134, `--kv8` 35,631); 46,355 with `--kv4 --yarn 1.42` (YaRN, opt-in) | 1.67× (1.89× with YaRN) | 40,960 (`QE_CTX_MAX`, trained context) | 1.67× | n/a | n/a |
| Host RSS | 1.02 GB | **130 MB** single-stream (one hardware work queue, `CUDA_DEVICE_MAX_CONNECTIONS=1` set by qe before `cuInit`: 223 → 130 MB, the driver's context 193 → 98 MB, load −45 ms, decode and batched unchanged; the upload staging buffers are unmapped after load, 248 → 232 MB; tokenizer pieces in one blob and its hash tables at ~0.58 load, 232 → 223 MB; a bare CUDA context alone was 193 MB with the driver's default queues; token_embd rows read from the file per position; also batches ≤ 8: 589 → 249 MB at B = 4, 602 → 272 MB at B = 8; larger batches kept the 350 MB table pinned: 596–608 MB; all about 93 MB lower with one hardware queue, B = 8 164 MB, B = 32 487 MB; larger batches now move the table to VRAM when it fits after the cache: B = 16 and 32 141 MB) | 7.8× smaller | no proof (mostly the CUDA driver context) | n/a | not decided | n/a |
| Binary + libraries | 703.5 MB | **628.7 KB** | **1,119× smaller** | witness | n/a | **Yes** | `binary_1000x_witness` |

Batched sweep (aggregate tok/s and tok/J, same 3 prompts cycled, 256 tokens each; run-to-run spread ~1.5%; N = 1 is
the single-stream path with speculative decoding, prompt 0 only, prefill included):

| N | Ollama tok/s | qe tok/s | ratio | Ollama tok/J | qe tok/J |
|---|---|---|---|---|---|
| 1 | 63.4 | 98.7 | 1.56 | 0.318 | 0.501 |
| 2 | 108.2 | 177.4 | 1.64 | 0.545 | 0.911 |
| 4 | 140.3 | 329.1 | 2.35 | 0.707 | 1.683 |
| 8 | 164.9 | 587.6 | 3.56 | 0.838 | 2.968 |
| 16 | 427.4 | 949.6 | 2.22 | 2.246 | 4.798 |
| 32 | 254.9 | 1263.7 | 4.96 | 2.026 | 6.419 |

Long context (single stream, `--raw` prompt of repeated words, 128 generated tokens; f16 KV): attention reads
147 KB of K/V per position per token, and the one-CTA-per-head attention kernel was latency-bound, not
bandwidth-bound (all 32 heads reading one kv head from L2 was only 6% faster). Its score and V loops now take 8
positions per warp pass in two register sets, so pass i+1's loads are in flight while pass i computes. Every
position's arithmetic and each warp's V accumulation order are unchanged, so tokens and logits are bit-identical
(`test_kernels` checks 333 positions against a double-precision reference; a mutation in the second register set
fails only that check).

| context (prompt tokens) | decode: one position per pass | pipelined | + transposed butterfly | prefill (same three) |
|---|---|---|---|---|
| 140 | 78.3 tok/s | 79.8 | 80.5 | 811–960 → 905–942 → 895–973 tok/s |
| 1,062–1,090 | 66.6 | 74.2–74.3 | 76.7 | 864 → 913 → 961–974 |
| 3,380–3,400 | 48.9 | 63.1 | 68.5 (+40% in all) | 454 → 553 → 595–600 |

The pipelined score loop still ran 260 cycles per position and warp: each position's sum is a 5-level butterfly of
dependent shuffles, and ptxas keeps every `shfl.sync` group in its own convergence region, so the 8 positions of a
pass did not overlap. The score loop now reduces its 8 positions together in one transposed butterfly: at xor 16, 8
and 4 a lane keeps the half of its positions selected by one lane bit and adds its partner's partials of that half;
xor 2 and 1 finish inside 4-lane groups, and lane l ends with position (l >> 2) & 7. Each position's sum combines
exactly the subtrees of its own butterfly (float addition commutes), so scores, tokens and logits are unchanged (top-2
logits printed identical to 6 decimals at 2,600 positions, f16 and int8 KV); 9 shuffles replace 40. Attention at 3,800
positions: 225 → 111 → 73 µs per layer. Attention CTAs now run the heads of a kv group first, then rows, then groups, so CTAs running together read the
same K/V from L2: 3,400-token prefill 5.61 → 5.39 s (scheduling only; B = 32 decode unchanged within noise, while
rows-first was 2% slower there). Prefill rows use `attn_decode_w2` (`tools/gen_attnw.py`): two copies of the kernel in one 512-thread CTA, each half
running one head of the same kv group with its own shared arrays and named barrier, so both read each K/V row at
the same time and L1 serves the second. Same instructions per (row, head): `test_kernels` checks it against
`attn_decode` with memcmp. Prefill 1,062 tokens 1.085 → 1.031 s, 3,400 tokens 5.30 → 4.47 s; attention was 55% of
that prefill (2.96 of 5.35 s). Four heads per CTA need 1,024 threads at ≤ 64 registers: capped, it spilled and was
slower (3.34 vs 3.05 s at 2,580 tokens). Decode keeps one head per CTA (B = 32 −1% with two). Two other attempts on the loops were bit-identical but not kept: 16-byte K/V loads (a
half-warp per 256-byte row, the score butterfly re-derived for two lane partials per lane and checked symbolically
against the original tree) took the score loop from 34 to 30 µs, but the V loop, which then has 4 warps for its 8
ordered chains, went from 36 to 40 µs; and 4 heads per CTA at 63 registers measured the same as 2. What remains is one SM's load throughput (score and V loops ~35 µs each):
32 or 8 active CTAs take the same time, and 16 positions per pass, other cache operators, or dropping the f16
conversions changed it by ≤ 3%. Two heads per CTA for B = 1 decode at 3,490 tokens was slower too (68.3 → 67.9 tok/s).

Speculative steps at long context (2026-12-18): a verification step is 2–8 rows of one sequence at consecutive
positions, and each row's CTA loaded the same K/V. Past position 512 (`R2_POS`), single-stream steps of 2–8 rows run
a second set of graphs (`lstep`, captured on first use) whose attention is the prefill kernel `attn_prefill_r2w2`:
two rows × two heads per CTA, sharing every K/V load. These steps run without the tree leaf. The tree's kernels alone
cost 1.6% there, its leaf rows another 1%, and r2 + tree came out 88.6 vs 91.2 tok/s. The ids are bit-identical
(`test_spec` forces these graphs with `QE_R2POS=0` against `QE_NOSPEC`; keeping leaves in them changes the ids).

| prompt | before | after |
|---|---|---|
| ~300 tokens* | 137.9 tok/s | 139.3 |
| ~700 tokens* | 109.3 | 110.8 |
| ~1,200 tokens* | 97.8 | 105.3 (+7.7%) |
| ~2,270 tokens | 80.7 | 90.7 (+12.3%) |

\* measured with `QE_R2POS=0`.

Batched speculation (B ≤ 8, each sequence's rows adjacent) uses the same graphs once every running sequence is past
position 512. A row pair that straddles two sequences runs two passes. Decode only (total time at `-n 384` minus
`-n 64`):

| B | context | before | after |
|---|---|---|---|
| 2 | ~1,400 | 167.2 tok/s | 195.3 (+17%) |
| 4 | ~1,400 | 263.2 | 306.3 (+16%) |
| 8 | ~1,100 | 398.8 | 472.3 (+18%) |

`test_spec` forces these graphs for B = 2, 3 and 4 against `QE_NOSPEC`.

B = 16 with 32-row speculative steps still loses at long context. With 16 prompts of ~560 tokens (KV for longer ones
does not fit next to the weights), decode ran at 701.0 tok/s without speculation, 629.4 with it, and 571.2 with it
but without row sharing.

Plain batched decode (rows of different sequences, so nothing to share between rows) switches to step graphs with
`attn_decode_w2` once every row is past position 320 (`W2_POS`). That kernel puts two heads of a kv group in one CTA,
so L1 serves the second head's K/V. Decode-only rates, identical ids:

| B | context | before | after |
|---|---|---|---|
| 16 | ~600–900 | 697.6 tok/s | 739.2 (+6%) |
| 32 | ~300–420 | 1024.2 | 1053.9 (+2.9%) |
| 32 | ~150–280 | 1137.7 | 1142.2 (neutral) |
| 16 | short (bench prompts) | 933.4 | 928.1 (−0.5%) |

This is why the switch waits for position 320. `test_spec` runs B = 2–8 and 16 with `QE_W2POS=0` against the step
graphs; a 1% scale error in the w2 launch fails B ≥ 4.

`--kv8` gets `attn_prefill_r2w2_kv8`, generated by the same `tools/gen_attnr.py` from gen_kv8.py's loads: an int8
word plus its block's f16 scale, dequantized once and fed to both rows. It is equal to `attn_decode_kv8` byte for byte
(`test_kernels`; swapping two bytes of the unpack fails it, and fails the new `--kv8` prefill == stepwise check in
`test_prefill`). It serves kv8 prefill and kv8 speculative steps past position 512 (the int8 cache has no tree). At
2,400 prompt tokens: prefill 2.69 → 2.46 s (−8.5%), decode 86.0 → 88.2 tok/s (+2.5%), ids identical. The gains are
smaller than with f16: 32 B of spill, and twice the load instructions per position. Binary 490,408 → 498,600 B.
The same two-heads-per-CTA transformation applied to `attn_decode_kv8` (bit-identical, tested) made kv8 plain batched
decode slower: B = 16 at ~1,000–1,400 context, 594.0 → 536.4 tok/s (−10%). It is not used. kv8 batches keep
`attn_decode_kv8`.

Short contexts lose, and the bench prompts never reach position 512. Always on, the mean dropped 99.51 → 98.32 with
the threshold at 128 and → 99.24 at 256. The 512-thread CTA is slower than `attn_decode`'s while attention is small.
Not kept:
- a leaf variant of the r2 kernel (scratch-row index picked by `selp`, 40 B of spill) at 88.6 tok/s;
- a one-head (256-thread) leaf variant at 85.1;
- generalized row/head/position shapes: see Known limitations.

Prefill pairs: after the upload, two full 32-row chunks run in one graph on parallel branches. The second chunk has its
own residual stream, state, scratch, split-K workspace and side streams, and its layer-l attention waits on an event
recorded after the first chunk's layer-l K/V write; nothing else is shared, so each row's arithmetic is the one-chunk
graph's. One chunk's GEMMs then overlap the other's attention. 3,490-token prefill 4.57 → 4.36 s (+5%), the same ids
and the same top-2 logits. `tests/test_prefill.py` covers pairs, a lone full chunk and a tail (420 words; 150 under
`QE_NOPIPE`) and, with `QE_PAIR_DELAY` holding each pair's first chunk back, catches a missing wait between the
branches through the last token's logits: the ids of its repeated phrase did not change. Costs 20 MiB of VRAM, only
for prompts with two or more full chunks after the pipelined first 256 rows. `QE_NOPAIR=1` turns it off. Groups of 3
or 4 chunks (each chunk's K/V event recorded after its wait for the previous one) measured the same as pairs
(4.31–4.38 s, as pairs) for 26 and 64 MiB more VRAM, and were not kept.

Splitting the scores over 2–8 CTAs per head (scores are independent per position; the last CTA to finish runs the
unchanged softmax and V sum) was built and measured bit-identical, but gained at most 1.3% more, because the
per-position instruction count (a 5-step shuffle per score, 4 conversions, the V chain that must stay in one CTA
per head for identical sums) is the limit. It was dropped. The unrolled kernels grew the cubins past the 1000×
binary margin (748 KB), so the cubins were embedded LZ4-compressed (645 → 225 KB). They are now a raw LZMA1 stream (`tools/pack_cubin.py`,
639 → 111 KB; lc=0 lp=4 pb=4 suits 16-byte SASS instructions better than the defaults, 116 KB; xz -9e gives 116 KB,
zstd -19 145 KB, gzip -9 190 KB), decoded by a 90-line range decoder (`lzma_dec` in `src/engine.c`) on a thread of
its own while the context is created (~8 ms against ~140 ms, off the critical path; startup unchanged). The host C is built `-Os` with section GC (`QEFLAGS` in the
Makefile): it only parses, tokenizes and enqueues, so startup and tok/s stay within noise of `-O2`, and the binary
drops 224 → 183 KB.

Speculative decoding, exact (single stream, default; `QE_NOSPEC=1` turns it off). Draft tokens come from the
text itself (prompt lookup): the tokens that followed the latest earlier occurrence of the last 4..2 tokens of
prompt + output (3 draft tokens), else the most frequent follower of the last token (1 draft token; +0.6% over its
latest follower). One step of 2 or 4 rows (positions pos..pos+d of
the same sequence) checks them, and the matching prefix plus one token is kept. Rows of a step are bit-identical to
single-row steps (the batch identity above), and a rejected row's K/V is rewritten by the step that next reaches
its position before any row attends to it, so the output is exactly the plain greedy output (`tests/test_spec.py`:
ids and streamed text against `QE_NOSPEC=1`, f16 and int8 KV; accepting a rejected draft, or a row one position
off, fails it). A 2-row step costs about 6% more than a 1-row step and a 4-row step 18%, and the host round trip
per step costs 0.05%. Bench prompts: 80.2/80.2/80.0 → 87.3/92.3/83.8 tok/s (+9% median). The gain depends on how
much the output repeats itself and the prompt, from about +5% on free prose up to the 1.5–2× of copying tasks.
Drafting 7 tokens into 8-row steps (the GEMM path) on every match, or drafting on 1-token matches longer, was slower.
8-row steps on long in-text matches (2026-12-18): with gemm_gu and the RG = 2 GEMMs, a step of 2/4/8 rows costs
1.057/1.138/1.19 of a 1-row step (`QE_NOSPEC=1 QE_PROFILE=1`, pos 150), so a 4..7-token draft from an in-text match of
≥ 3 tokens now runs an 8-row step (table chains and 2-token matches keep 4 rows; batches keep 4 per sequence). Simulated
on recorded ids (`build/sim11.py`): held-out corpus 1.364 → 1.397 tokens per step-cost (+2.4%), no bench prompt worse;
8 rows from table chains too gave +3.2% held-out but −0.5% on the bench, so not used. Measured, interleaved: 12 new
held-out prompts (stories, code, SQL, lists, translation; `build/ho_prompts.json`, 3 runs) 101.89 → 102.68 tok/s mean
of medians (+0.8%; the code prompts +1.6% and +4.3%, the worst −0.3%), bench prompts 98.30 → 98.41 (7 runs). Match
length ≥ 4 instead of 3 (102.41) or 8 rows only from 6 drafts (102.68) were no better. The 2-, 4- and 8-row graphs
are now captured while the device runs the prefill (1.1–2.9 ms each of host time that was inside the timed decode);
spawn → first token 0.516 → 0.519 s (9 runs). `QE_NOLONG=1` keeps 4-row steps.
Tree speculation, one leaf (2026-12-18). When the first draft token is wrong, another source often has the right one.
Each step with a draft can add one leaf row: an alternative first token at position P + 1 (from the n-gram table,
else the last token's in-text follower; after an in-text draft only the table's, as the others hit 7% in simulation).
The leaf would overwrite the K/V that the draft's row writes at P + 1, so it writes to a scratch row instead
(`tools/gen_leaf.py`: copies `qk_norm_rope_leaf` and `attn_decode_leaf`, used single-stream only; a leaf is
flagged by bit 31 of its state's slot field, and its attention reads position pos from the scratch row through one
`selp` per K/V load address, a no-op for every other row, so rows stay bit-identical). If the leaf's token was the
right one, its own next token is exact too and is taken, and the scratch K/V is copied to position P + 1 (72 copies
of 2 KB). With a leaf, a step holds 2 drafts in 4 rows: 3 drafts drop the last, and a table chain of 2 keeps its
second. Simulated (`build/sim14-16.py`): held-out 1.402 → 1.417 tokens per step-cost, all bench prompts up; a leaf
without the row fitting gained less (1.415, two bench prompts −0.5% measured). Measured: leaves are taken 15–20% of
the time on the bench prompts (break-even ≈ 5–8%), bench prompt medians 97.82/97.16/100.25 → 97.57/99.03/101.01 tok/s
(+0.8%, 7 interleaved runs), 12 held-out prompts 102.67 → 103.16 (+0.5%); bench script 97.94 → 99.06 tok/s, 0.4997 →
0.5092 tok/J. The selp costs batched decode 0.4% at B = 32, hence separate kernels (batched unchanged: 1202.0).
Binary +8 KB. `QE_NOTREE=1` turns it off; `tests/test_spec.py` checks that leaves are taken, and dropping the copy or
reading the cache row instead of the scratch row breaks its ids comparisons. Host drafting costs ~12 µs per step.
Not kept: the table's second most frequent next token as a further leaf candidate (≥ 10% of the time, ≥ 3 times;
5,895 + 5,802 + 2,078 contexts, +46 KB compressed; generator kept as `build/gen_ngram_second.py`). Simulated on a
held-out split of the corpus +1.2% (1.4165 → 1.4332), but measured on new prompts it was flat: bench 99.33 → 99.79
(+0.46%, all from the Portuguese prompt, the other two −0.2/−0.4%), the 12 held-out prompts 103.14 → 103.07. A
second leaf (two alternatives) simulated +0.05%.

N-gram draft table (2026-12-18). When the text has no 4..2-token match (101–145 of ~200 steps per bench prompt), the
draft comes from a table embedded in the binary: the most frequent next token after 3 tokens, else 2, else 1, in qe's
own greedy output on 2,921 prompts (`tools/ngram_prompts.json`: other topics and tasks than `bench/prompts.json`'s,
with every prompt about caches, CPUs, latency, CSV or Curitiba removed; `make ngram` regenerates it, ~10 min of GPU;
1.12M tokens), kept where it followed the context in ≥ 25% of ≥ 3 occurrences (15,615 + 61,446 contexts; 3-token contexts at ≥ 35% of
≥ 5: 19,970; minus the 30,665 that predict what their fallback does: 15,615 + 45,380 + 5,371, 330.0 KB raw,
~230 KB compressed). A chain of 3 confident tokens drafts a 4-row step, else 1 token a
2-row step; with no table entry the in-text follower of the last token is drafted as before. The output is unchanged
(the same verification); `QE_NONGRAM=1` turns the table off. Simulated on recorded ids first (`build/sim_tab*.py`,
cost model 1 / 1.041 / 1.12 per 1/2/4-row step): bench 1.080 → 1.119 tokens per step-cost, held-out corpus halves
1.094 → 1.177, and the gain grows with the corpus (¼, ½, all of it: +1.2%, +2.9%, +4.2%). Measured, interleaved,
7 runs each: bench prompt medians 88.95/92.62/84.51 → 94.96/93.47/86.52 tok/s (+3.3% mean); the bench script's
median went 88.84 → 93.54 (first table: 592 prompts, ≥ 4 occurrences). Growing the corpus to 1,051 prompts with
≥ 6 occurrences kept the size (−4 KB) and gave +1.2% more (91.57 → 92.66 mean of the bench prompt medians; bench script
95.30). A third round (1,528 prompts, adding how-to, business, arithmetic and code tasks) gave +1.0% more
(92.66 → 93.55) for +12 KB of binary. A fourth (2,087 prompts: biographies, science and history topics, travel,
recipes, comparisons, letters, more code) gave +0.6% (93.53 → 94.09, 7 interleaved runs; held-out simulation
1.293 → 1.313 tokens per step-cost) and batched B = 4 287.7 → 294.4 tok/s for +20 KB; NMIN 8 or 10, or TH 0.4, to keep
the size lost most of the gain in simulation. A fifth round (2,435 prompts) added 348, mostly in Portuguese (school
topics, how-tos, small code tasks; nothing on cities, immigration, caches or CPUs): +2.1% (94.21 → 96.21, 7 interleaved
runs), but mostly on the Portuguese bench prompt (90.39 → 94.66; the others +0.3% and +1.5%). On held-out output of
the earlier prompts alone the simulated gain is +0.3% (1.3188 → 1.3230), so this round buys Portuguese coverage rather
than a general improvement. Batched B = 4 297.5 → 310.0 tok/s; +12.3 KB of binary. Removing the 15 prompts near the bench's topics (8 on caching, 7 on CSV files)
changed the simulated bench gain by −0.2% only (1.1321 → 1.1302 on the previous corpus). `tests/test_spec.py` also checks that the table loads and that its drafts are taken and
accepted on prose (an off-by-one table value, or accepting table drafts unchecked, fails it). A sixth round (2,921 prompts) added 486: Portuguese history, science and civics topics,
how-tos, code tasks in 12 languages, and English explanations. 55 generated prompts were dropped before use because
they were close to the Portuguese bench prompt (other cities' histories, immigration, colonization, urban topics), which
alone had lifted its simulated rate 1.16 → 1.32. At ≥ 30% of ≥ 6 the round gave +0.1% measured (96.34 → 96.47; held-out
simulation +0.8%). The larger corpus supports looser pruning: ≥ 25% of ≥ 4 simulates +1.7% over ≥ 30% of ≥ 6 on
held-out output (1.3343 → 1.3564), and measured +1.0% (96.19 → 97.12 mean of the bench prompt medians, 7 interleaved
runs: 95.42/98.54/94.62 → 95.52/96.36/99.49; the CSV prompt loses 2.2%, the Portuguese one gains 5.1%), batched B = 4
309.5 → 312.3 (5 runs), startup unchanged (0.610 vs 0.613 s, 7 runs). Pruning at ≥ 25% of ≥ 3 then simulated +0.7% more (1.3653) and measured
+0.4% (97.09 → 97.47; 95.51/96.27/99.48 → 96.29/96.74/99.38, no prompt slower beyond noise), B = 4 312.0 → 313.6,
startup +2 ms (0.612 → 0.614 s, 15 alternating runs). ≥ 2 occurrences gained a little more on average (97.62 at 25%,
97.71 at 20%) but cost the cache prompt 0.6–1.9% and would put the binary at 601–613 KB, 85% of the 703.5 KB that the
1000× size witness allows. Adding 3-token contexts (tried first, then 2, then 1; ≥ 35% of ≥ 5 occurrences, 19,970
contexts, +135 KB raw) simulated +1.2% on held-out output (1.3653 → 1.3816; ≥ 25% of ≥ 3 would give +1.9% for 50k
contexts, too large for the size budget) and measured +0.8% (97.60 → 98.36; 96.44/96.84/99.52 → 97.56/96.99/100.52,
7 interleaved runs, every prompt faster), B = 4 313.8 → 315.3 (5 runs), startup +1 ms (0.610 → 0.611 s, 15 runs).
Then a context whose token equals what the lookup falls back to (3 tokens → 2 → 1) is dropped: 16,066 of the
2-token and 14,599 of the 3-token contexts. Every lookup of a context in the full table gives the same token with the
pruned one (`build/ngeq.py`: 281,337 lookups, 0 differ), and the measured speed is the same (98.22 vs 98.21); the binary
went 544 → 421 KB. The freed room was tried on 3-token contexts at ≥ 25% of ≥ 3 (+82 KB): single-stream +0.55%
(98.21 → 98.76) but B = 4 −0.4% (314.9 → 313.5), so not used. A seventh round (323 prompts: writing tasks, arithmetic
word problems, comparisons, everyday how-tos, programming concepts, SQL, Portuguese everyday questions) simulated +0.25%
on held-out output and measured +0.1% (98.36 → 98.46), B = 4 unchanged (315.0), for +20 KB: within noise, not used;
the table has stopped gaining from more of the same kind of corpus. Cost: binary 187 → 421 KB, 60% of the 703.5 KB the
1000× size witness allows.

Fallback section (2026-12-18). 18–24% of single-stream steps had no draft at all (no in-text match, no table entry,
no earlier occurrence of the last token) and ran 1 row. A 2-row step costs ~6% more, so any guess right more than ~6%
of the time pays. The table now ends with a fallback section: the most frequent next token after each of the other
16,954 corpus tokens, at any count or share (`tools/gen_ngram.py`), used only for those steps, never in a chain or as a
leaf (+36 KB compressed). Simulated on held-out output (`build/sim19.py`, 400 prompts outside the training split):
1.4165 → 1.4289 tokens per step-cost, its drafts accepted 11.5%; adding 2-token contexts would give 1.4386 but needs
100k–267k more contexts, past the size budget. Measured, interleaved: 12 held-out prompts 103.20 → 104.13 tok/s
(+0.9%, 9 of 12 faster; 3 runs each); bench prompts 97.40/98.91/100.92 → 96.62/98.42/103.34 (mean +0.4%, 7 runs). The
code and cache prompts lose 0.5–0.8% (0 of 43 and 1 of 25 fallback drafts accepted) and the Portuguese one gains 2.4%,
so the bench script's median-of-3 metric went 99.06 → 98.52 tok/s while the mean went 99.25 → 99.56. Kept for the
held-out gain. Share thresholds (5–30%), ≥ 2 occurrences, or turning it off after 8 drafts below 10% acceptance all
simulated lower held-out gains and none recovered the code prompt. Batched decoding does not use it (B = 4 327.2 →
324.6, B = 8 558.2 → 557.1 with it). `QE_NOFALLBACK=1` turns it off; `tests/test_spec.py` checks it loads and drafts.
Binary 445,344 → 482,208 B.

Batched speculative decoding (graph batches ≤ 8, default; `QE_NOSPEC=1` off). Each sequence drafts as above, and one
step runs every sequence's rows (slot s, positions len-1..len-1+d), at most 4 rows per sequence for B ≤ 2 and 2 for
B = 3..8 (`QE_BSPEC_ROWS`), padded to a graph size by repeating the last row; over budget, the longest draft is cut.
`argmax_step` writes row r's token to history row r, so the tokens are collected on the host (a sync per step: 0.3%
at B = 4 with no drafts). Output is unchanged (`tests/test_spec.py`: B = 2, 3, 4, 6, 8 at the default and the largest
budget against `QE_NOSPEC=1`; accepting unchecked, a row one position off, or every row in slot 0 fail it). B = 2
151.3 → 164.8 tok/s (+8.9%), B = 4 272.9 → 281.7 (+3.2%). Drafts are accepted ~25% of the time and the batch ends
with its slowest sequence (the Portuguese prompt drafts least), while a step costs 12.95 / 14.20 / 15.22 / 19.31 ms
at 2 / 4 / 8 / 16 rows; at B = 8 every budget was slower (12 rows: 505 → 422, 16 rows: 442).
Re-measured 2026-12-18, after the n-gram table and the 16-row GEMM speedups (gemm_gu, two row groups per warp): B = 8
with 16 rows is now faster, 537.4 → 569.4 tok/s (3 interleaved runs; 12 rows 495.3, 32 rows 456.6), B = 6 401.2 → 426.0,
so graph batches ≤ 8 speculate by default; bench B = 8 532.3 → 559.5 tok/s, 2.682 → 2.833 tok/J. B = 16 with 32 rows
stays slower (931.0 → 748.8). A 24-row step (new 3-tile GEMMs) was sized first and not built: interpolating the
16- and 32-row steps (17.2 / 26.6 ms) it costs +27%, so its 8 extra rows must yield > 4.4 accepted tokens. On held-out
output (`build/sim22.py`) a step's first-draft acceptance by source is: in-text 4-token match 81%, 3-token 50%, 2-token
42%, table 35–48%, last-token follower 14%, none for 16% of steps; picking the best 8 of 16 concurrent sequences by
source gives 4.38 expected accepted tokens: break-even before any new kernel cost. Batches ≤ 8 now also stage token_embd rows from the file (below): B = 8 RSS 602 → 272 MB,
speed the same (564.1 vs 563.0).

In-graph profile (`QE_PROFILE=1` now runs 100 warm-up steps and averages 20: a single cold step read the gate/up
kernel at 154 µs against 139 µs inside the decode graph). At B = 1 a step is 12.5 ms: gate/up 140 µs (405 GB/s),
down 89 µs (391 GB/s), output 1.24 ms (410 GB/s), q/k/v with RMSNorm 45 µs and o 30 µs (316–329 GB/s, ~4 µs launch
ramp each), attention 8 µs, RMSNorm 6 µs per layer. The argmax (one CTA of 1024 threads over 151,936 logits) did one
dependent load per loop iteration; 16 independent loads per thread (`tools/gen_argmax.py`, same lowest-index-on-ties
result, tested with a same-thread tie, a NaN and a last-element max) take it from 26 to 15.5 µs: 80.43 → 80.51 tok/s
one pass per token, higher in all 6 interleaved runs. A gate/up kernel that streams both matrices in one loop (twice
the loads in flight) measured the same 139 µs inside the graph and was dropped. At B = 1 the board also runs at
its 200 W cap (SW power cap throttle, 1815–1860 MHz).

Startup detail (qe, `QE_TIMING=1`): cuInit 0.04 s + context 0.10 s run on their own thread from t = 0, overlapped
with file open and tokenizer. Single-stream, token_embd stays in the file: every step already returns its tokens to the
host (speculative verification), so the host preads each row's 2.3 KB embedding row into a pinned staging slot for
its position and copies it to a ctx-row device buffer, and the step's state names that position instead of the token
(`embd_at`; without speculation the host stages each token the same way, one sync per step). RSS 579 → 240 MB,
startup 0.528 → 0.517 s (A/B, 15 runs each), no-speculation decode 80.60 → 80.53 tok/s (6 interleaved runs), cold
start unchanged (1.60 s, the weights' disk read). Batches of up to 8 (4 until 2026-12-18) stage rows the same way, one row per (KV slot, position), since their speculative steps
return to the host anyway: RSS at B = 4 589 → 249 MB, B = 2 167.8 vs 167.9 and B = 4 309.3 vs 309.5 tok/s (5
interleaved runs); a mutation that keys the rows by position only fails every `--batch` check of `tests/test_spec.py`.
The host side of that staging was one pinned 2.3 KB row per (slot, position), 94 MB at ctx 40,960; it is now a
ring of 4,096 rows per slot (9.4 MB), each 256-row block fenced by an event after its last copy, so the host waits
only when it reuses a block whose copy has not run (a prefill staging far ahead of the GPU). `qe --listen --kv4 --ctx
40960` idle: 211 → 128 MB RSS; a 10,826-token prompt at ctx 12,000: 183 → 166 MB, ids identical (f16, `--kv4`, no
speculation, and a batch of 2), prefill 8.64 vs 8.63 s (4 interleaved runs each). `tests/test_prefill.py` runs a
1,200-word prompt through a 100-row ring (`QE_HRING`), single and batched; without the event wait its ids change.
A batch of ≤ 8 that feeds itself on the device (`QE_NOSPEC`, `QE_STEPWISE`, one token) reads and pins the whole table
first and re-captures its graphs. Larger batches feed themselves on the device; host-feeding them too (one readback
of the new tokens, staged rows and a state upload between steps) gave identical ids but cost 0.3–0.5% (B = 8 516.5 →
514.1, B = 16 800.1 → 797.2, B = 32 1178.5 → 1174.7 tok/s, 5 interleaved runs), so they and `--serve` keep the 350 MB table, read
into host memory from t = 0 and pinned once the context exists (`QE_PINEMBD=1` forces that for any batch). Once the
cache is allocated, `engine_ctx` copies that table to VRAM if 256 MB stay free beyond it (27 ms) and drops the
host copy: interleaved, 5 runs each, B = 16 936.7 → 942.3 tok/s, B = 32 1236.9 → 1243.3, load 0.57–0.61 → 0.54–0.56 s,
RSS 475 → 141 MB, +334 MiB of process VRAM (the table) (`tests/test_spec.py` checks the same ids and the RSS against
`QE_PINEMBD=1`);
`tests/test_engine.py` fails if a staged row is the wrong token's or one position off, and `tests/test_spec.py` checks
the single-stream RSS;
weight upload 0.365 s (4.672 GB = 4.35 GiB at 12.8 GB/s: 98% of the 13.0 GB/s that 2 MB DMA copies reach alone, peak
13.14 GB/s with 256 MB copies, larger chunks measured no faster; repacks run on their own stream so copies never wait
behind them; 2 pread workers, 3 or 4 are slower; page-cache reads run at 34 GB/s and do not slow the DMA). The load is pipelined: `engine_load` returns while the
upload runs, and the prefill runs layer l as soon as layer l has landed. Upload workers mark each layer with
events; the prefill uses the same kernels un-captured, so the output is bit-identical. Up to 8 chunks of 32 positions
(256 tokens) run chunk-major inside each layer, each with its own residual stream (512 KB, freed after the first token;
the other activations are per-layer scratch, and a chunk's attention reads only earlier chunks' K/V of the same layer).
The last prompt token rides in the prefill too, and the head runs on its row, so after the last weight lands only the
last layer and the head remain: 28 → 3.8 ms on the 37–48-token bench prompts. Benchmark startup median 0.576 → 0.559
(first chunk only) → 0.533 s. `QE_NOPIPE=1` turns it off, `QE_NOFOLD=1` keeps the separate first step; the printed prompt time excludes the device's waits for the upload (`tests/test_engine.py` fails if a layer does
not wait),
graph capture < 1 ms, prefill of the prompt in chunks of up to 32 positions through the GEMM (840 tok/s on a
39-token prompt; bit-identical to one step per token). Floor: context 0.12 s +
4.672 GB / 13.14 GB/s = 0.48 s. The context cost is the driver's: cuCtxCreate, the primary context, the
spin and blocking-sync flags, and persistence mode on (`nvidia-smi -pm 1`) all measured 0.083–0.108 s.
Resident mode (opt-in) avoids the upload. `qe --serve` loads once, keeps the weights and a raw token_embd copy
(4860 MiB) and exports them through CUDA IPC. `qe --attach` maps them in 0.3 ms instead of uploading 4.3 GB. Load
drops from 0.50–0.58 s to 0.09 s. Spawn to exit with one generated token goes from 0.647 s to 0.176 s (median of
5). The client uses 148 MiB of VRAM and 198 MiB of RSS. The output is identical (`tests/test_resident.py`:
single-stream and `--batch 8` ids against a normal load, fallback to a normal load without a server, handle
removed on SIGTERM). This is the analogue of Ollama keeping a model loaded. The table's startup row stays the cold
process start, which has to move the weights over PCIe. With a cold page cache (model evicted with `posix_fadvise(DONTNEED)`) load
is 1.66 s against a disk floor of 1.40 s (5.02 GB at 3.6 GB/s through LUKS).

## Draft-model speculation (`--draft`, 2026-12-18)

`qe --draft build/draft/Qwen3-0.6B-Q4_K_M.gguf` loads a second engine with Qwen3-0.6B (Q4_K_M, the unsloth GGUF;
same vocabulary) next to the 8B. The 0.6B drafts tokens and the 8B checks them in its usual 2-, 4- or 8-row
speculative steps, so the output is still the 8B's plain greedy output (`tests/test_draft.py`: ids and streamed text
against `QE_NOSPEC=1`, also with `--kv8`). Single stream only.

Running the 0.6B needed three engine changes:
- **Q6_K token_embd.** The 0.6B ties its output head to a Q6_K token_embd. A new `embed_q6k` kernel reads it, and the
  tensor goes into the weight arena once, as the head.
- **Group-2 attention.** The tensor-core attention kernels assume 4 query heads per kv head; the 0.6B has 2. They are
  off for that model, which uses the fp32 kernels.
- **The fused gate/up kernels and a race.** These kernels need split-K 1, which holds for the 8B's 4096 × 12288 but
  not for 1024 × 3072, so they are skipped there. That also exposed a race. The un-captured pipelined prefill ran
  up's GEMM on a side stream beside gate's, assuming split 1, so both wrote the same split-K workspace. It gave
  nondeterministic garbage for the 0.6B (`QE_NOPAR=1` fixed it), and the side branch now requires split 1. The 8B's
  ids are unchanged on all 8 long-prompt runs (f16 and `--kv8`, 2.4k–15k tokens).
- **Result:** the 0.6B alone decodes at 512 tok/s (1.95 ms per token) and matches the CPU reference (`src/ref.c`)
  token for token.

How a round works:
- The draft runs as its own engine in the 8B's CUDA context, with its own streams. `cu_use` switches the transfer
  stream between the two engines.
- Its token_embd stays in mapped pinned memory, and its one-row graph feeds itself on the device. `argmax_step`
  takes prompt tokens below `n_prompt`, so one launch sequence of its graph drafts k tokens.
- When the draft lags (accepted drafts and in-text rounds), it catches up with one prefill step over the missing
  positions. That is ~1.1 one-row steps instead of one step per position.
- Positions are cut back to the first rejected draft after every verification.
- The draft sees only the last 1,024 prompt tokens (`QE_DWIN`), shifted to start at position 0. That bounds its
  prefill and its attention, and it changes nothing for the exact output. Its attention reads as many K/V bytes per
  position as the 8B's (8 kv heads × 128, 28 layers), so at 6.5k positions a draft step cost 5.2 ms.
  - Without the window, 6,565-token prompt: the draft's own prefill took 3.5 s and decode fell to 27 tok/s.
  - With the window: 73 tok/s.

Which drafter runs each round:
- An in-text match of 4+ tokens (prompt lookup) is drafted from the text, as before.
- Otherwise the round goes to whichever mode measured more tokens per second: the draft model with k = 4, or the
  n-gram table. Each mode keeps decayed sums of tokens and wall time.
- An untried mode goes first, and the other mode runs every 32nd round.
- The first draft round is not counted: it waits for the draft's prefill.

Before this choice, an always-on draft lost on long documents. At 2.4k and 6.5k tokens it accepted only 18–20% of
drafts, because the answer copies from the document and the n-gram drafts already cover that.

Measured (256 tokens, bench prompts; long prompts 128 tokens; ids identical in every run):

| prompt | n-gram only | `--draft` | change |
|---|---|---|---|
| bench 0 (CPU cache) | 101.1 tok/s | 133.6 | +32% |
| bench 1 | 98.3 | 151.3 | +54% |
| bench 2 | 105.1 | 119.1 | +13% |
| long2k (2,411 tokens) | 93.8 | 92.9 | −1.0% |
| long6k (6,565 tokens) | 84.8 | 83.4 | −1.6% |

These numbers include two later changes.
- `split_for` returns 1 for K ≤ 1,024, the 0.6B's q, k, v, gate and up; the 8B has no such shape. Gate and up
  then fuse into one launch and no reduce runs, so the 0.6B alone goes from 547 to 624 tok/s. The first version gave
  133.5 / 141.5 / 115.5 and −3.4% / −5.0%.
- The draft engine shares the 8B's CUDA context and loaded kernels (`cu_ctx_share`), and keeps its own streams and
  workspace. Startup cost drops from +0.21 to +0.12 s, and VRAM use drops by 40 MiB.

Not kept: a draft head restricted to the first 16k / 32k / 64k token ids, a fifth to a half of the head's 312 µs.
It was slower on every bench prompt (best 134.1 / 142.7 / 103.4 tok/s), because the lost drafts cost more than the
saved head time.

Also not kept: loading the draft on a host thread while the 8B prefills and decodes. This used a thread-local
transfer stream, its graphs were captured on the loader thread, and rounds used the n-gram drafter until the draft
was ready. Time to first token went from 0.63 to 0.535 s, matching plain. But the load and the draft's window prefill
then run inside the decode, on the same GPU, so the whole run took the same time or longer: long2k 3.22 vs 3.19 s,
bench prompt 0 2.18 vs 2.04 s.

On the long prompts the loss is the exploration rounds plus the draft's prefill. With the draft loaded but never
used (`QE_DMAX=0`), decode equals base (93.3 / 84.4).

Drafts per round, always drafting (bench prompts 0/1/2):

| k | 2 | 3 | 4 | 5 | 7 |
|---|---|---|---|---|---|
| tok/s | 120.5 / 125.2 / 112.1 | 129.5 / 144.6 / 117.4 | 130.5 / 148.9 / 114.7 | 129.5 / 144.8 / 111.3 | 122.5 / 139.4 / 99.2 |

Cost of the draft:
- VRAM: +416 MiB at a 103-position context (weights, workspace, the draft's K/V). `main.c` checks free
  VRAM first and runs without the draft when it does not fit.
- RSS: +310 MB (the draft's 127 MB token_embd pinned, its context); since the shared context and one hardware queue,
  +142 MB. The draft's token_embd now goes to VRAM when free VRAM holds it beside the draft's other needs (read from
  its GGUF header; +122 MiB VRAM): RSS 268 → 146 MiB, decode 135.1 vs 134.7 tok/s, ids identical (9 runs each).
  When it does not fit (e.g. `--kv4 --ctx 32000`) it stays pinned in host memory as before, so the draft loads at
  the same contexts. `tests/test_draft.py` checks the RSS drop and runs the pinned path (`QE_DRAFT_PIN=1`) with its
  acceptance.
- Startup: spawn to exit with 2 tokens goes from 0.635 to 0.754 s (median of 5). The draft loads after the 8B's
  upload finishes, because the loader's job list is shared.

The acceptance check in `tests/test_draft.py` needs at least 20% of drafts accepted when drafting every round. With
the gate/up race put back, the output stays exact but acceptance falls to 9.9%, and the check fails.

Draft length and the draft's cost (2026-12-18, measured, nothing changed). `QE_DK` 2–6 on two prompts: k = 3
was best by 2–3% there, but on the three bench prompts (2 runs each) k = 3 and k = 4 tie (131.6 / 154.8 / 118.3
vs 132.7 / 150.5 / 118.6 tok/s; no draft 100.9 / 98.1 / 104.9). On a story prompt the bandit picks the n-gram path
(draft rate 66.5 vs n-gram 87.3 tok/s) and the run still beats plain decoding (93.0 vs 89.6). Drafting is ~34% of a
draft run's time at 1.92 ms per draft token. The 0.6B step profiled without graphs (2.19 ms): gate/up 15.0 µs,
q/k/v 14.7, down 11.9, o 9.0 per layer (1–3.5 MB matvecs at 150–240 GB/s, latency-bound), the Q6_K head 313 µs
(128 MB at 408 GB/s, 14%), rmsnorm 7.9 µs × 29. What is left there is fusing small kernels or a lighter head
format for the draft only. The earlier truncated-vocabulary head was slower end to end.
The first of those is done for the rmsnorm before gate/up: `ordmv_gun` (tools/gen_ord.py) runs it inside the
gate/up launch, as `ordmv_mixn` already did for q/k/v. It is bit-identical (test_gemm, the 8B's 12,288 × 4,096 and a
random 3,072 × 1,024 Q4_K pair). It is used up to dim 1,024 (`QE_GUNORM`): the 0.6B alone goes 545 → 566 tok/s
(3 runs each, same ids). The 8B would lose 1.1% (80.1 → 79.2), as measured before. `--draft` on the bench prompts:
133.1 / 150.9 / 118.8 → 134.6 / 152.5 / 119.2 tok/s (2 runs each, same ids). The same fusion for the output head's
rmsnorm (`ordmv_mixn` with one Q6_K segment of 151,936 rows) gains nothing: 0.6B 566 → 564, 8B 80.0 → 79.9 tok/s.
Each of its 1,187 CTAs normalizes x again, and that costs about what the separate launch saved. Not used.

## Full trained context: `--kv4` (int8 K, 4-bit V, 2026-12-18)

The f16 cache holds ~18,600 positions next to the 8B's weights on this card, and `--kv8` holds ~34,000. The model's
trained context is 40,960. `--kv4` keeps K as `--kv8` stores it (int8 plus an f16 scale per 32 dims) and stores V in
4 bits (a nibble q + 8, q = rint(v / s) clamped to ±7, s = f16(amax / 7) per 32 dims). That is 1,664 bytes per
position and layer, against 2,176 for `--kv8` (−24%) and 4,096 for f16 (−59%). `qe --kv4 --ctx 40960` loads with
7,328 MiB of VRAM in use (396 MiB of it the desktop's).

Why K stays 8-bit: next-token KL divergence against the f16 cache, at 24 cut points of a 6,565-token text (raw
prompt, logits of the last position; `tools/kl_cache.py build/long6k.txt --kv8 --kv4` reproduces the first two rows
through `QE_LOGITS`; that text, untracked, is the first 18,555 bytes of an earlier version of this report, so on
another long English text expect similar, not equal, values):

| Cache | KL mean | KL max | Top-1 = f16 |
|---|---|---|---|
| `--kv8` | 0.0016 | 0.0049 | 23/24 |
| `--kv4` (int8 K, 4-bit V) | 0.0062 | 0.0147 | 23/24 |
| 4-bit K and V (first version) | 0.120 | 0.759 | 21/24 |
| 4-bit K only (V f16) | 0.114 | 1.123 | 20/24 |
| 4-bit V only (K f16) | 0.0083 | 0.047 | 24/24 |
| 4-bit K after a 128-dim Hadamard rotation of q and k | 0.025 | 0.104 | 23/24 |
| same, 16-dim scale blocks | 0.027 | 0.090 | 23/24 |

The 4-bit-K rows were measured with a scratch fake-quantizing writer (f16 cache holding q · s; not kept). Its 4-bit K + V numbers
matched the real 4-bit kernels' greedy divergences exactly. Qwen3's K has outlier channels. A rotation (exact for
q·k) spreads them out, but 15 levels per 32 dims still cost 15× `--kv8`'s divergence. The 4-bit K version failed
the llama.cpp greedy check (`tests/test_engine.py`: first divergence at tokens 8, 0 and 25). `--kv4` passes it with
the same 47 / 37 / 64 as `--kv8`.

Kernels: `qk_norm_rope_kv4` (tools/gen_kv4.py, from `qk_norm_rope_kv8`: the K stores unchanged, V packed with a
lane shuffle, each cache with its own row size) and `attn_fa_kv4` / `attn_fa_w_kv4` (tools/gen_fa.py: `--kv8`'s
K path, and V unpacked with `prmt` + `lop3` to f16 1024 + nibble, then `sub` 1032 and `mul.rn` by the scale). Both
attention kernels equal `attn_fa` bit for bit when it runs on an f16 cache holding the dequantized values
(test_kernels, 6,000 positions, two slots). The fp32 kernels (`QE_FA=0`) have no 4-bit V path, so `--kv4` refuses
that mode.

| Prompt | `--kv8` | `--kv4` |
|---|---|---|
| 2,411 tokens: prefill, decode | 1.681 s, 95.5 tok/s | 1.673 s, 94.7 tok/s |
| 6,565 tokens | 4.790 s, 86.4 tok/s | 4.789 s, 86.6 tok/s |
| 15,346 tokens | 13.215 s, 73.9 tok/s | 13.219 s, 71.3 tok/s |
| 128-token story, no speculation | 80.2 tok/s | 80.2 tok/s |
| 30,288 tokens, `--ctx 40960` | does not fit | 33.1 s, 50.5 tok/s, secret word right |
| 40,517 tokens, `--ctx 40960` | does not fit | 50.7 s (799 tok/s), 65.1 tok/s; secret word ~38k tokens back and line 3,700's number both right |

Decode differences come from different generated tokens (speculation acceptance). The 15k run stopped at EOS after
47 tokens.

Without a cache flag, a context whose f16 cache does not fit in free VRAM now takes `--kv8`, then `--kv4`, with a
note on stderr, instead of exiting with the fit message. Runs that fit are unchanged. The 30,288- and
40,517-token prompts now run with no flags (int8, then int8 K / 4-bit V; answers right). `tests/test_prefill.py`
checks that `--batch 4 --ctx 7000` with no flag gives `--kv8`'s ids.

Past the trained context: `--yarn F` (YaRN RoPE scaling, as Qwen documents it for this model: original context
32,768, `beta_fast` 32, `beta_slow` 1) builds the host RoPE table the way llama.cpp's `rope_yarn` and HF transformers'
`yarn` rope do: dims that turn fewer than once over 32,768 positions are divided by F, those that turn more than 32
times are kept, a linear ramp between, and cos and sin are scaled by 1 + 0.1 ln F (on q and k). It allows a ctx up
to max(40,960, F × 32,768), F ≤ 64. Only the table changes, so every kernel and the exactness checks are unchanged
(`tests/test_prefill.py`: the table equals HF's formula recomputed in Python to 6e-8, `--yarn 1.5` prefill ==
stepwise, ctx 41,000 refused without it and with `--yarn 1.25`, run with `--yarn 1.3`). On this card `--kv4` fitted ctx ≤ 43,737 (2,861 MiB free
after the weights; 46,355 since the fit check counts `attn_fa`'s scores at their size, below), so `--yarn 1.34` was enough: a 43,597-token prompt (the 40,517-token needle text extended to
4,060 lines) prefills in 57.4 s (760 tok/s) and answers both the secret word ~43k tokens back and line 4,000's
number; `--yarn 2` answers both too (55.4 s). The fit check had counted the attention scores at the fp32
kernels' 4 B per position and activation row (4.2 KB per position) also for `attn_fa`, whose partials take 528 B per
2,048 positions per row (and the prefill pairs' as many again, allocated later and not counted): it held back ~150
MiB at ctx 40,960. Counting them at their size, the limits with 2,860 MiB free after the weights go f16 18,675 →
19,134, `--kv8` 34,065 → 35,631 and `--kv4` 43,704 → 46,355 (the 160 MiB reserve unchanged). Each was filled
through the server (`/api/generate`, raw): f16 at ctx 19,050 with 17,945 prompt tokens, `--kv8` at 35,400 with
33,365 and `--kv4 --yarn 1.45` at 46,000 with 43,422, all 32 tokens generated, peak process VRAM 7,288–7,308 MiB. The scaling is static (every position, as in llama.cpp), so it costs
some accuracy on short texts; next-token KL against the default on the 6,565-token text above:

| RoPE | KL mean | KL max | Top-1 = default |
|---|---|---|---|
| `--yarn 1.34` | 0.0068 | 0.0315 | 24/24 |
| `--yarn 2` | 0.034 | 0.269 | 21/24 |
| `--yarn 4` | 0.095 | 0.329 | 21/24 |

so it stays opt-in, with the smallest factor that covers the context (`tools/kl_cache.py build/long6k.txt '--yarn 2'`).

## Sampling (`--temp`, 2026-12-18)

`--temp T [--top-k K] [--top-p Q] [--min-p P] [--seed S]` samples instead of taking the argmax, with llama.cpp's
defaults (top-k 40, top-p 0.95, min-p 0.05). `sample_step` (tools/gen_sample.py, beside `argmax_step`; greedy runs
still launch `argmax_step`) uses the Gumbel-max trick: the token is the argmax of logit / T + g with g = −ln(−ln u),
u uniform from a hash of (seed, KV slot, position, token id), over the tokens that pass all three cuts. The noise is a
function of the sequence and position only, not of the row that computes it, so a speculative step samples at every
row exactly what a one-token step would, and keeping drafts only where they equal the sample is the usual
speculative-sampling rule for a deterministic draft: the output is the target distribution's, and it is the same
with and without speculation, in a batch or alone, with the draft model or without (tree leaves are off while
sampling).

The cuts must be exact and order-independent too, or a speculative and a plain run could cut differently. Top-k and
top-p each keep a prefix of the logits in descending order; the kernel finds the shorter one with a 4-level radix
select on order-preserving keys (8-bit digits), with per-digit counts and masses exp((l − max) / T) in 32.32 fixed
point summed with integer atomics, so any order of the adds gives the same cut. Since every cut keeps a prefix, only
the min-p survivors are counted (one pass over the row collects them, up to 4,096, into shared memory, with the
total mass for top-p); the select and the Gumbel pass then run on that list. A first version that counted all 151,936
tokens per level in shared-memory atomics cost 2.9% per token (contention in a few top digits), one that counted
only survivors but re-read the row per level 1.5%; the list version 0.6%.

Tests: `test_kernels` draws 4,096 samples per case and checks the counts against the kept tokens' softmax(l / T)
(|z| ≤ 2 measured, 4.5 allowed): T 1 and T 0.5 with min-p 0.1; 14 top-k/top-p cases against a host oracle (the
shortest prefix by count or mass, extended over ties, intersected with min-p): top-k 3, top-p between the 4- and
5-token masses, both with top-k 7 (top-p's 5 wins) and top-k 2, each through the shared list (min-p 1e-6) and
through the row re-read (min-p off: 5,000 survivors, more than the list); no cut reached (top-k 40 of 10); top-p on
T 0.5's masses; top-p cut further by min-p 0.3 (Z over every token); logits 1 ulp apart with a tie at the cut
(the 4th radix level decides; both tied tokens stay); repeatability per (seed, slot, position) and independence
across seeds and slots. Dropping the key's sign handling fails every top-k/top-p case, stopping the select after 2
levels fails the 1-ulp cases, and reading the list slot instead of its token index fails both sampling checks. −0.0
keys as +0.0 (same weight, so a tie). `tests/test_spec.py` checks speculative == plain ids and
streamed text at T 0.8, batch sequence 0 == the single stream == the stepwise batch, and a repeated prompt sampled
apart in another slot (keying the noise by row instead of slot fails 3 of those 4 checks). tok/s, 256 tokens:

| Prompt | greedy, speculative | greedy, plain | T 0.8 defaults, speculative | T 0.8 defaults, plain | T 0.8 min-p only, plain |
|---|---|---|---|---|---|
| story | 93.3 | 80.1 | 88.6 | 79.6 | 80.0 |
| Python + C function | 118.6 | 80.0 | 114.7 | 79.5 | 79.8 |

Speculation gains less when sampling, since fewer drafts match a sample than the argmax.

Repetition penalties (2026-12-19): `--repeat-penalty R`, `--frequency-penalty F` and `--presence-penalty P` over the
last `--repeat-last-n N` tokens (default 64, at most 256; prompt and output, as llama.cpp's server counts them), in
llama.cpp's order: a token in the window with c occurrences gets l / R if l > 0 else l · R, then l − (c · F + P). All
default to off (R 1, F 0, P 0: llama.cpp's defaults; Ollama documents repeat_penalty 1.1 over 64). A `penalize`
kernel (hand-written, `src/kernels.ptx`) runs before `argmax_step` / `sample_step` on every row, the thread of a token's
first occurrence applying it, with rounded operations only. The host uploads each row's window per step: the history up
to the row's position, then the row's preceding drafts. So every row is penalized as a one-token step at that position
would be, and speculation, the draft model and `--chat` keep giving the plain run's ids. The tree leaf is off with
penalties, as when sampling. Single stream and `--chat` only (`--batch` is refused). Cost: no-speculation decode 79.7
vs 79.8 tok/s with R 1.1 (bench prompts, 256 tokens, medians of 3). Tests (`tests/test_penalty.py`, and
`test_kernels` bit-exact against a host oracle with windows of 64 and 256 tokens, repeats, −1 and out-of-range slots):
- the first token's logits equal the unpenalized logits with the penalty applied in float32, bit for bit, for a prompt of
  special tokens (known ids) with windows of 64 (past the prompt start) and 3;
- speculative == plain ids, greedy, at T 0.8, with the draft model, and in streamed text;
- `--chat` turns equal fresh runs.
A window ending one position early fails the logits checks. Speculative rows reading their drafts' positions from the
history instead of the drafts passed the ordinary checks, because a penalized draft rarely is the next argmax. A
1-token window with presence −8 makes the model repeat its input token, and that case catches it.

## Multi-turn chat with a kept KV cache (`--chat`, 2026-12-19)

`qe --chat` holds a conversation: one user message per `-p`, or per stdin line without `-p`. Each turn renders the
whole conversation in Qwen3's template (earlier replies as their text, without the empty think block, as the template
renders history), tokenizes it, keeps the longest token prefix the KV cache already holds and prefills only the rest
(`engine_generate`'s `np0`: `prefill()` starts each sequence at a given position). Prefill rows equal steps bit for bit,
so a turn's reply is the one a fresh `--raw` run of the rendered conversation gives, token for token. The context
(`--ctx`, default 4,096; the f16 → int8 → 4-bit fallback applies) holds the whole conversation, and a turn that no longer
fits ends it with a message. `--batch` and `--bench` are not combined with it. With `--draft`, the draft keeps its K/V
of the common prefix too, while its window's offset stays. The offset now moves in steps of a quarter window, so the
draft sees the last 1,024–1,279 tokens. When the offset moves, the draft prefills its whole window again. The ids
stay those without speculation (`tests/test_draft.py`, also with a 64-token window that shifts every turn). Drafting
in every round, the draft's drafts and acceptances per turn equal those of a draft that prefills its window every
turn (`QE_NODREUSE=1`), and the kept count equals the target's reused count. Keeping the whole old window instead
fails that check; keeping one position too many is caught only by the count, because one stale row did not change
the draft's argmaxes. On the conversation below, with 120-token replies
(summary, a C function, the same in Python), turns 2 and 3 decode at 98.9 / 102.2 tok/s without the draft and
145.9 / 139.3 with it, the same ids. Keeping the draft's K/V: turn 3 (offset unchanged, 1,107 positions kept) drafting
409 → 288 ms and decode 131.2 → 151.5 tok/s, the same drafts and ids; turn 2's offset moved (no gain).

Measured with a 4,555-token first message (the first 12 KB of this report) and two short follow-ups, 60 tokens each:

| Turn | Prompt tokens | Reused from the cache | Prefill (time to first token) |
|---|---|---|---|
| 1 | 4,555 | 0 | 3.213 s |
| 2 | 4,630 | 4,551 | 0.080 s |
| 3 | 4,709 | 4,626 | 0.092 s |

Each reply is re-prefilled once from its text (the cache holds it after the empty think block, the template without
it), so a follow-up costs its reply plus the new message, not the conversation. Ollama's runner also reuses a cached
prompt prefix, so this is parity for chat use, not a new margin. `tests/test_prefill.py` runs three turns after a
150-word message (166 and 281 tokens reused; the second turn prefills 118 rows from position 166, so pair graphs run
from an offset), greedy and at T 0.8, and requires every turn's ids, each a full 40 tokens or ending in `<|im_end|>`, to
equal a fresh run of its rendered conversation, under all three attention configurations of `make test`. Starting the prefill one position late (stale K/V at the boundary) fails both checks.

## Ollama-compatible HTTP API (`--listen`, 2026-12-19)

`qe --listen [HOST:]PORT` (default host 127.0.0.1; the tests use a free port, and the system Ollama on 11434 is left
alone) serves Ollama's `POST /api/chat` and `POST /api/generate`, streamed as chunked NDJSON or with `"stream": false`,
plus `GET /api/tags`, `/api/version` and `/api/ps`, on the single-stream engine, one request at a time (`src/server.c`:
a small JSON parser and writer, HTTP/1.1, no dependencies). Each request is rendered in Qwen3's template, and an
assistant message in the history is rendered as its text after any `</think>`, as the template does. The longest token
prefix already in the KV cache is kept, as in `--chat`, so a client that resends the conversation every turn pays only
for the new part. Options follow Ollama's defaults: temperature 0.8, top_k 40, top_p 0.9, min_p 0, repeat_penalty 1.1
over repeat_last_n 64 (−1 means 256 here), a random seed, and num_predict −1 (until EOS or a full context). Temperature
0 is greedy. The step graphs hold the sampling parameters, so a request whose options differ from the previous one's
re-captures them on first use (`engine_sampling`). Streamed chunks carry whole UTF-8 characters only. When the client
disconnects, the generation ends after the current step. `--ctx` (default 8,192) and `--draft` apply.
Stop strings (`options.stop`, OpenAI's `stop` as a string or an array, up to 16) end the reply before their first
occurrence, with done_reason / finish_reason `stop`. When streaming, a tail that could still become one is held back.
Tokens that a speculative step accepted after the stop are dropped. Stop strings apply to text before a tool call.
Large contexts (2026-12-19): `qe --listen PORT --kv4 --ctx 40960` serves the model's whole trained context. A
27,822-token needle prompt (6,000 numbered words around one code) prefilled in 28.8 s (967 tok/s) and answered
"PINEAPPLE-42" at 94.5 tok/s; the follow-up reused 27,818 tokens and answered in 0.2 s. A prompt longer than `--ctx` gets
a 400 ("the prompt fills the context") on `/api/generate`. A chat (`/api/chat`, `/v1/chat/completions`) longer than
the context drops its oldest messages as Ollama does: it keeps the system messages before index i and messages i..,
for the smallest i that fits, found by bisection (fewer messages, fewer tokens). The last message is always kept,
and a 400 remains when even that does not fit. The log names the cut (`context: kept messages i.. of n`). Tested
with `--ctx 512` and an 18-message conversation: it keeps 11.. (489 tokens, 512 with one more), the prompt equals the
template's for the kept messages and the reply the CLI's; an over-cautious fit test fails it.
OpenCode (1.19.6, 2026-12-19) against `qe --listen 127.0.0.1:PORT --kv4 --ctx 40960` as an `@ai-sdk/openai-compatible`
provider (isolated config under `build/oc/`, bash and edit denied): asked which files a folder holds and what
`notes.txt` says, it called `glob` and `read` in one step and answered right ("main.py, notes.txt … alpha"). Its
first request (the session title, 555 tokens) took 0.36 s of prefill; the agent's 14,128-token system prompt and tool
list prefilled in 11.6 s (1,221 tok/s); the turn after the tool results reused 14,124 tokens (0.25 s of prefill) and
decoded at 63 tok/s; 64 s for the whole run. Clients also probe `GET /` ("Ollama is running"), `HEAD /` and
`POST /api/show` (the context length and capabilities), which the server answers.
Prompt stash (2026-12-19): an agent's sessions each begin with a short title request, which overwrote the cached
14k-token system prompt, so every session's first turn prefilled it again (11.6 s). Before a request that keeps less
than half of a cached prefix of ≥ 512 positions, the server copies those positions' K/V (slot 0's first rows of each
layer, in every cache kind) to host memory (`engine_kv_save`, 0.15 s for 2,209 f16 positions, 310 MiB); a later prompt
that matches the stash by ≥ 256 more tokens than the live cache gets it back (`engine_kv_load`, 0.047 s; with a long
live cache the two swap). The draft model's K/V is reset after a restore. `QE_STASH_MB` caps it (default 4096; 0 turns
it off). A continued 2,223-token conversation after an unrelated one: prefill 1.44 → 0.038 s, the same reply.
`tests/test_server.py` runs long conversation A, long unrelated B, A continued (a swap) and B continued on the f16, the
`--draft` and the `--kv4` server; both continuations reuse > 1,000 tokens and equal the CLI. The first version loaded
n of the ns stored positions with n-position strides, garbage from the first V row on; this test caught it.
Two OpenCode sessions in a row on one `--kv4 --ctx 40960` server: the second session's title request restored its
554 positions (stashing the 15.9k live ones), and its first agent turn restored the 14,124-position system prompt in
0.153 s and prefilled 0.033 s, against 11.6 s in the first session.
The request path is fuzzed under AddressSanitizer and UBSan without a GPU (`tests/test_fuzz.py`, in `make test`):
`tests/fuzz_server.c` includes `src/server.c` with the engine and tokenizer stubbed (one token per byte; generation
emits canned replies, or random tokens the JSON mask allows, through the server's `on_token`), and
`tests/fuzz_gen.py` writes valid requests for every endpoint and feature plus mutated ones (values swapped or
deleted, bytes inserted, dropped or repeated, deep nesting). 4 seeds × 5,160 requests at ctx 300, 1,200 and 8,192
(2 s): no report, and the runs reach generation on all three endpoints, truncation, and stash saves and restores.
About 51,000 requests over 10 seeds found nothing; a planted one-int overflow in the stash's token copy is reported
at its line. The HTTP framing is its own function, `read_req` (Content-Length, duplicated only if equal;
`Transfer-Encoding: chunked`, the form streaming clients send; `Expect: 100-continue`, which curl sends for large bodies
and then waits up to a second for), fuzzed by `fuzz_server --http`: requests with random header case and spacing,
bodies up to 200 KB, half of them mutated, written into a socket in random fragments. 2 × 4,000 requests in
`make test`: each valid one decodes to exactly its body, and no sanitizer report; a planted off-by-one in the chunk
copy gives 55 wrong bodies in 3,000.
JSON mode (2026-12-19): Ollama's `"format": "json"` and OpenAI's `"response_format": {"type": "json_object"}` (not
with `think` or tools; JSON schemas below). Before every step the host builds a bit mask over the vocabulary: the tokens
whose bytes keep the reply a valid prefix of one JSON object under llama.cpp's json grammar (root an object; ws ::=
nothing, one space, or a newline and up to 20 spaces or tabs; strings of whole UTF-8 characters without control
bytes or DEL; numbers capped at 16 + 16 digits and a 3-digit exponent so a reply cannot run on), and EOS once the
object is closed. A new kernel, `mask_logits`, sets the others
to −inf between the penalties and the sampler. Masked requests decode one step at a time (no speculation, no tree
leaf), the host's `on_token` stepping the automaton and the next mask uploaded before each step. Tokens are indexed
by first byte, and inside a string, between characters, every token of whole plain characters is allowed without
simulating it, so only the few thousand tokens holding a quote, backslash, control byte or a partial character are
simulated there. That took masked decoding from
64.8–72.4 to 80.1–82.9 tok/s, the single-stream rate without speculation. "Tell me a joke." comes back as
`{"joke": "Why don't skeletons fight each other? Because they don't have the guts!"}` instead of prose with an emoji;
asked for the capital of France as JSON, the model's own greedy reply (a fenced block) becomes the bare object.
`tests/test_jsonmask.py` compiles the automaton alone from `src/server.c` and checks it against Python's `json`
module: 1,500 valid objects (compact, spaced, indented; escapes, UTF-8) are accepted and complete, their 44,019
proper prefixes accepted and not complete, 1,500 mutated objects complete exactly when Python parses an object
(outside what the grammar excludes on purpose), and 35 hand-written cases pin each rule; accepting a trailing comma
before `}` fails it.
JSON schemas: Ollama's `"format": {schema}` and OpenAI's `"response_format": {"type": "json_schema", "json_schema":
{"schema": ...}}`. The schema compiles to a table of nodes (`js_comp`), and the same automaton follows it: each open
object or array on its stack carries its node, keys and `enum` / `const` values are matched as literals (a candidate
set narrowed byte by byte, ended by the first byte no candidate continues, so `1` and `12` can both be enum values),
and `anyOf` / `oneOf` picks its branch by the value's first byte. Supported: `type` (a name or a list), `properties`
in their order with no other keys (llama.cpp's converter does the same), `required`, `items`, `minItems`,
`maxItems`, `enum` and `const` of scalars, `anyOf` / `oneOf` whose branches start with different JSON types (Pydantic's
`Optional[X]`), `$ref` into `#/$defs` or `#/definitions` (recursive ones too), and annotations (`title`,
`description`, `default`, ...). Anything else (`pattern`, `minLength`, `format`, `additionalProperties` as a schema,
tuples) is refused with a 400 naming the keyword rather than ignored. "Tell me about Japan." with a five-property
schema (an enum, an integer, an array of 1–3 objects) decodes at 79.8 tok/s, the same as `"format": "json"`.
`tests/test_jsonmask.py` checks eight schemas (one recursive, a `$ref` root beside its `$defs`, arrays of arrays):
300 generated instances each (accepted and complete), all prefixes of 60 (accepted), 600 mutations each (300 by byte,
300 dropping, swapping or adding a member; complete exactly when a Python validator of the same subset accepts them),
14 refused schemas and 62 hand-written cases, with the state copied through `jf_cp` onto a garbage-filled struct before
every byte. Mutants it kills: no required-property check, a fraction allowed in an `integer`, an array's count not
reset, `jf_cp` one frame short, a `,` allowed after the last property, a nested `anyOf` routed one level only.
`tests/test_server.py`: the greedy schema reply is valid with keys in schema order, streamed == non-streamed,
OpenAI's form == Ollama's, a sampled reply (default options) is valid too, and an `enum` root ends at one of its
values.
Tests: where the model writes such JSON anyway, the masked reply equals the CLI's byte for byte (nothing removed);
on prose, one object ends by EOS, greedy and with Ollama's default sampling, streamed equals non-streamed, and `/v1`
gives the same text; an unmasked request afterwards equals the CLI again; schemas, `think` and tools with a format
are refused. Skipping the mask kernel, or never letting a string close, fails them.
`"think": true` on `/api/chat` and `/api/generate` (Qwen3's thinking mode) ends the prompt at
`<|im_start|>assistant\n`, with no empty think block. The text between the `<think>` and `</think>` tokens comes back
as `thinking` (streamed as thinking chunks), with its newlines trimmed as the template does. The content follows with
its leading newlines dropped. History follows the whole template: an assistant message after the last user query
(a tool loop), or the last message, keeps its reasoning (`thinking`, `reasoning_content`, or the content before
`</think>`); earlier ones drop it. `/v1` refuses `think`.
Tools (function calling, 2026-12-19) work on `/api/chat` and on OpenAI's `POST /v1/chat/completions` (with
`GET /v1/models`; SSE streaming ending in `data: [DONE]`, `stream_options.include_usage`, `max_tokens`, and top-level
sampling fields, temperature and top_p 1 by default as in Ollama's OpenAI layer). Rendering follows Qwen3's template:
- the tools go in a system block, one `json.dumps` line each, after the system message if there is one;
- an assistant's tool calls render as `<tool_call>\n{"name": …, "arguments": …}\n</tool_call>`, with OpenAI's string
  arguments copied as they are;
- consecutive `tool` messages form one user turn of `<tool_response>` blocks;
- OpenAI content may be null or an array of text parts.
In the reply, `<tool_call>` and `</tool_call>` are single tokens, user-defined, which the CLI does not print. The server
keeps them when a request has tools. Text before the first call streams as content; the calls are parsed at the end
and returned as Ollama's `tool_calls` (arguments as an object) or OpenAI's (an id, arguments as a JSON string,
finish_reason `tool_calls`). A call that does not parse stays in the content as text.
Not supported: images are refused with 400, as are `format` / `response_format` together with `think` or tools,
and `"think": true` on /v1 (added later: stop strings, JSON mode and schemas, `think` on Ollama's endpoints; see
below). Empty values (`"tools": []`, `"format": ""`, null), which Ollama's clients send on every call, are accepted.
Ignored: `context`, `num_ctx` (the context is `--ctx`), `keep_alive`. A reply cut inside a UTF-8 character ends in U+FFFD. One request runs at
a time: the server is meant for 127.0.0.1. A client that stops reading (or sending) is dropped after 30 s in which a
send (or receive) makes no progress: a test client that never read a 6,000-token stream was dropped after 1,064
tokens and the next request served 103 s in; without the send timeout it waited past 240 s. An empty `messages` list
generates instead of Ollama's "load" no-op.

Against Ollama through the same API (`bench/chat_bench.py` → `results/chat.json`, 2026-12-19). Each engine runs its
own server, one at a time; Ollama's is its own `ollama serve` with flash attention, as in the main benchmark. A client
resends the whole conversation every turn: a 4,586-token first message (the first 12 KB of this report, the same
token count on both), then three short follow-ups. Greedy, 120-token replies, num_ctx 8,192:

| Turn | Ollama: time to first token | qe | Ollama: decode | qe |
|---|---|---|---|---|
| 1 (4,586 tokens) | 3.169 s | 3.213 s | 58.3 tok/s | 75.0 tok/s |
| 2 | 0.149 s | 0.131 s | 58.1 | 89.6 |
| 3 | 0.150 s | 0.131 s | 57.9 | 80.8 |
| 4 | 0.152 s | 0.127 s | 61.8 | 82.7 |

Ollama keeps its cache too. Its `prompt_eval_count` reports the whole prompt, but its 0.15 s follow-ups show the
reuse. In a conversation at ~4.7k tokens of context, qe answers follow-ups 12–15% sooner and decodes 1.3–1.5× faster.
The cold 4.6k-token prefill is at parity (1.4% slower).

`tests/test_server.py` uses the CLI as its oracle. It records the server's replies, stops the server (two copies of
the weights do not fit in 8 GiB), then runs `qe --raw` on each request's rendered conversation, and every reply must
equal the CLI's text:
- greedy, sampled (T 0.8, seed 7) and with penalties, alternating between requests, so the graphs are re-captured
  between them; then requests changing only the seed, only one penalty value and only the window; one with no options
  (Ollama's defaults, against the CLI with the same values);
- an assistant message with a think block in the history;
- a raw continuation (the previous prompt + response) that keeps 24 of 25 tokens, the generated ones' K/V included;
- empty `tools` / `format` and a null `images`;
- tools: the call (Ollama and OpenAI, streamed and not) equals the JSON the CLI generates for the conversation as the
  test renders it from Qwen3's template, written out independently of `src/server.c`. So does the reply after the
  tool result, and an OpenAI history with a tool call, two results and content parts. The server's rendered prompt
  (`QE_PROMPT=file`) must equal the test's byte for byte. Outputs alone did not catch template drift: rendering the
  tools' JSON with "," instead of ", " left every greedy reply unchanged, and only the prompt checks failed;
  the tools include floats with integer values (5.0), a 17-digit integer, 1e-05, `\f`, a tab and null, which
  `json.dumps` writes in its own way: the server keeps each number's source token, prints integers from it and
  floats as Python's `repr` (fuzzed against `json.dumps`: 40,027 numbers, 0 differences). Prompts with no system
  message and with a later one are compared too;
- a second turn that keeps 24 of 65 tokens (`prompt_eval_count` = 41);
- `/api/generate`, templated and raw;
- a prompt sent with `\u` escapes and a surrogate pair;
- the request after a client that disconnected after 5 of 1,500 streamed tokens;
- stop strings cut from the middle of a greedy reply (spanning tokens): the reply equals the CLI's text up to the
  first one, on both APIs, streamed and not; one whose prefix appears but which never completes leaves the reply
  whole. With `--draft` too. Streaming without the hold-back, or keeping the tokens a speculative step accepted
  after the stop, each fails a check;
- `think` on both endpoints (1,391 characters of reasoning, then "42"), and cut by `num_predict` 25 inside the
  reasoning: the CLI's `--ids` place `</think>`, and its text for the tokens before it is the reasoning, the rest the
  content; streamed equals non-streamed. Not detecting `</think>` (all text then lands in `thinking`) fails it, which
  an earlier, whitespace-only comparison missed. Prompts with reasoning in the history (a tool loop, a two-step loop
  whose first call has none, a last assistant message, `reasoning_content` with a `</think>` kept in the content,
  reasoning before the query), with and without `think`, equal a port of the whole jinja byte for byte;
- the server with `--draft`.
Streamed chunks must parse as NDJSON whose UTF-8 concatenation (Chinese, Japanese, Russian and Arabic text) equals
the non-streamed reply, and a streamed tool call equals the non-streamed one with no content. Bad JSON, images,
`tools` on `/api/generate`, `response_format` and unknown paths are refused.
A reply with text before its call, and one with three calls, equal the CLI's output on both APIs, streamed and not.
The first found a bug: streaming had already sent the newline before `<tool_call>`, which the non-streamed reply
trims; with tools, trailing whitespace is now held back until the next text or the end. Keeping the previous graphs when the options
change fails three of the checks.

## Energy: clocks and power limits (`bench/power_sweep.sh`, `results/power.json`)

At stock settings the card runs at its 200 W cap even for single-stream decode. Locking the SM clock
(`nvidia-smi -lgc 300,<MHz>`, root) or lowering the power limit trades a little speed for much less power.
Memory stays at 6801 MHz in every row. The stock settings were restored after the sweep.

| Setting | Single tok/s | W | tok/J | B=32 tok/s (128 tok) | W | tok/J |
|---|---|---|---|---|---|---|
| stock (~1860 MHz) | 99.13 | 194.9 | 0.509 | 1314.7 | 198.2 | 6.63 |
| SM ≤ 1650 MHz | 97.45 | 157.5 | 0.619 | 1296.5 | 193.7 | 6.69 |
| SM ≤ 1500 MHz | 95.80 | 139.3 | 0.688 | 1187.0 | 159.6 | 7.44 |
| SM ≤ 1350 MHz | 93.83 | 124.9 | 0.751 | 1078.4 | 134.0 | 8.05 |
| SM ≤ 1200 MHz | 91.16 | 114.2 | 0.798 | 968.3 | 117.2 | **8.26** |
| SM ≤ 1000 MHz | 81.83 | 101.6 | **0.806** | 803.4 | 98.9 | 8.13 |
| power limit 150 W | 96.80 | 148.9 | 0.650 | 1140.1 | 147.9 | 7.71 |
| power limit 125 W | 93.54 | 123.1 | 0.760 | 1005.0 | 122.3 | 8.22 |

Re-measured 2026-12-18 with the current engine (speculative single-stream steps; the 2026-12-02 sweep had 79.06 tok/s
and 0.401 tok/J stock, 0.671 tok/J best). SM ≤ 1500 MHz costs 3.4% single-stream speed for +35% tok/J. SM ≤ 1200 MHz
costs 8.0% for +57% (0.798 tok/J, 2.49× Ollama's stock 0.321); the best single-stream figure is 0.806 tok/J at
≤ 1000 MHz and the best B = 32 figure 8.26 tok/J at ≤ 1200 MHz. Ollama was not re-measured under these settings and
would gain too. Single-stream decode stays close to memory-bound down to ~1200 MHz (−8% speed for −36% clock; the
speculative steps add some compute); batched decode follows the core clock.

`qe --eco[=MHz]` applies this per run: it locks the SM clock to ≤ 1200 MHz (or the given value) with
`sudo -n nvidia-smi -lgc 300,<MHz>` before loading and resets it (`-rgc`) on exit and on fatal signals (checked:
clocks back to 1875 MHz after a normal exit and after SIGINT; without passwordless sudo it warns and runs at stock
clocks). Measured in the sweep above (≤ 1200 MHz): 91.2 tok/s single-stream at ~114 W (0.80 tok/J), against
99.1 tok/s at ~195 W stock. The default was 1350 MHz until the 2026-12-18 re-measurement: 1200 gives the best B = 32
tok/J (8.26) and 98% of the best single-stream tok/J (≤ 1000 MHz: 0.806, but −10% speed against 1200).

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
5. **VRAM.** Measured with an allocation tracer (`cuMemAlloc`/`cuMemFree` interposed, single-stream, 256 tokens,
   2026-12-18): of the 4,600 MiB per-process figure, 4,455 MiB is the weight arena (every tensor but token_embd,
   which stays in the file), 39 MiB the f16 KV cache for the request's 280 positions, ~15 MiB the logits, hist and
   staging buffers, and ~91 MiB the driver's own context (stack, printf and heap limits already set to 0). The
   weights are 97% of it and cannot shrink without changing the model, so VRAM stays within a few percent of any
   engine that holds the same weights on the GPU.

Quantization or distillation to a smaller model changes the model, so it is out of scope.
Changing the model would move W and P; the proofs are about this model's weights.

## How the engine works

- About 1,650 lines of C (including the tokenizer and GGUF reader) on the CUDA driver API (no runtime, cuBLAS or
  llama.cpp). Kernels are 911 lines of hand-written PTX (`src/kernels.ptx`) plus three PTX generators: the int8
  tensor-core GEMMs (`tools/gen_mma.py` → `src/kernels_mma.ptx`), the matvecs and weight repack (`tools/gen_ord.py`
  → `src/kernels_mv.ptx`) and the int8-KV attention (`tools/gen_kv8.py`); `tools/gen_attn.py`, `gen_fuse.py`,
  `gen_attnw.py` and `gen_argmax.py` patch `src/kernels.ptx` in place. All are embedded as LZMA-compressed cubins
  (`.incbin`).
- Weights are repacked once at upload into an interleaved layout (`tools/gen_ord.py`): 32 rows per group, each
  block stored chunk-major, so a warp's 16-byte loads cover 512 contiguous bytes in the matvec and an 8-row mma
  fragment 128 contiguous bytes in the GEMM. Same byte count; the repack runs on the GPU during the upload.
- Batch < 8: fused RMSNorm→q8 activation quantization, then a lane-per-row `dp4a` matvec straight on the Q4_K /
  Q6_K blocks (380–420 GB/s on large matrices; q, k and v in one launch, which at B = 1 also does the RMSNorm: every
  CTA replays `rmsnorm_q8`'s 1024-thread float sequence with 128 threads; gate, up, silu·up and the q8 of the
  result in one launch, with a warp quantizing its 32 rows; split-K is summed in order by the last CTA of each row block). After that come fused qk-norm + RoPE + KV write,
  attention, and an on-GPU argmax that updates the sequence state. One step is a CUDA graph; single-stream
  decoding adds a host round trip per step for the speculative draft (0.05%).
- Batched: `mma.sync.m8n8k16` s8×u8 GEMMs on the quantized blocks. Activations are staged in shared
  memory with a conflict-free layout. Weights are software-pipelined through registers. The mma computes
  transposed tiles (activations as A), so a lane holds one token and two weight rows and loads that token's
  scales once for both rows; these broadcast loads were the limit (removing them cut `ffn_up` at B = 32 from
  236 to 147 µs). At 32 tokens a warp covers 16 rows. A deterministic split-K uses a workspace plus an
  ordered reduction instead of float atomics.
- Correctness: greedy output equals llama.cpp's on 3 prompts until a near-tie. `tests/logit_gap.c` shows
  the prompt-1 divergence at token 37 is a 0.19-logit tie, and there qe picks the fp32 reference's
  token while llama.cpp does not.
- Batched vs single-stream: the matvec and the GEMM compute every output with the same fp32 operations in the
  same order (per 32-weight sub-block: the same scale products and fma chain; split-K a function of the matrix
  shape only, slices added in order). `test_gemm` checks GEMM == matvec with memcmp on every weight shape at
  B = 8..64, and every sequence of a batch equals its single-stream tokens for all 64 tokens at B = 2, 3, 4, 8,
  16, 24, 32 and 64 on 32 prompts (`results/test_batch.txt`), with no flag. Earlier builds summed in another
  order in the GEMM and flipped near-tie argmaxes (15 of 32 sequences identical at B = 32); the `--exact`
  workaround (2.6× slower) is now a no-op. With a different split in the matvec than in the GEMM the test fails
  (3 of 8 identical at B = 8), so it does detect order differences.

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
cd proofs && lake build                       # Lean 4 theorems (Lean v4.37.1, pinned; checked, no sorry)
```

## Known limitations

- Long-prompt prefill attention (2026-12-18): attention was ~55% of a 3,400-token prefill, bound by one SM's
  load-instruction throughput, with every prompt row's CTA issuing its own loads of the same K/V rows (the two-head
  CTA lets L1 serve the second head but halves no load instruction). `attn_prefill_r2w2` (`tools/gen_attnr.py`, a
  fresh generator) computes two prompt rows × two heads of a kv group per 512-thread CTA: each loaded K/V row and its
  f16 conversion feed both rows. Every row keeps `attn_decode`'s arithmetic (lane partials, the 8-position transposed
  butterfly, max, the per-thread exp chains, the warp and block sum orders, each warp's V fma chain, the cross-warp
  combine, `div.rn` and the q8 epilogue), so it equals `attn_decode` byte for byte (`test_kernels`: rows of one slot,
  a pair split over two slots, which runs in two passes with each row's own K/V, an odd row count, positions 3–332,
  q8 output included; reading slot 0's K in the second pass, or summing the denominator in reverse warp order, fails
  it). `part` aliases the score array after the V loop (a barrier first), so shared memory is 2 × (128 + max(8 ctx',
  8,192)) bytes, ≤ 64 KB up to ctx 4,080 (beyond it, the two-head kernel); 128 registers, 16 B of spill. Prefill
  3,202 tokens 3.73 → 3.26 s (−13%), 1,183 tokens 1.02 → 0.96 s (−6%), the same ids; short prompts and B = 32
  unchanged (1220.5 vs 1216.6 tok/s, 5 interleaved runs). The bound measured first (attention launched for half the
  rows, wrong output): 2.86 s. `QE_NOR2=1` turns it off. Binary +8 KB.
  Other shapes were built from one generator with rows RW, heads W and positions per pass U as parameters. Every
  shape passed the same byte-for-byte test. Prefill times for 3,202 tokens, best of 2 runs:

  | RW | W | U | regs / spill | prefill |
  |---|---|---|---|---|
  | 2 | 2 | 8 | 128 / 24 B | 3.31 s |
  | 4 | 1 | 8 | 250 / 0 | 3.38 s |
  | 3 | 1 | 8 | 185 / 0 | 3.60 s |
  | 4 | 1 | 4 | 167 / 0 | 3.66 s |
  | 4 | 2 | 4 | 128 / 92 B | 3.76 s |

  Even its 2 × 2 shape ran 3.35 vs 3.25 s for the fixed kernel (3 runs each, the same session). The general row
  indexing costs registers. The kernel was kept as committed.
- Where `attn_fa_w`'s time goes (2026-12-19, `build/fa_bench`, one 32-row prefill step at position 15,000; variants
  that compute wrong output, timed only): shipped 617.7 µs (f16 cache) / 604.0 µs (int8); with the shared stores
  but no global loads 553.2 / 538.2; with no staging (the prefetch registers then die, so ptxas likely drops the loads
  too) 486.1 / 491.5; also without the two barriers 454.7 / 454.7. So up to 26% is the per-chunk staging phase, not
  the math. The int8 dequantisation is not the cost (f16 loses as much). At 239 registers one CTA fits per SM, so
  all 8 warps stage and wait together. The lead: double-buffer K and V in shared memory, one barrier per chunk.
  Without padding that is 2 × 32 KB, exactly the 64 KB per-block limit, so the row tables (384 B) must leave shared
  memory and the conflict-free padding must become an XOR swizzle. Built and measured, then not used
  (`build/patch_db.py` on a copy of `tools/gen_fa.py`, `build/cu_db.c`): 64 KB of dynamic shared memory, K and V
  rows of 256 B with the 16 B unit XOR-ed by f(row) = ((row & 1) << 2) | ((row >> 1) & 3) (conflict-free for the K
  fragment loads and the V `ldmatrix.trans` rows, checked by simulation: 4 phases each, as with the padding), the row
  tables in lanes (`shfl`), each chunk storing the next one into the other buffer from registers loaded one chunk
  earlier, then computing, then one barrier. Output bit-identical (`fa_bench`: same hash, == `attn_fa`), but slower:
  617.7 → 633.5 µs (f16), 604.0 → 632.0 µs (int8); 247 / 255 registers instead of 239. Without the in-loop stores it
  runs 519.8 µs against 486.1 for the shipped kernel without staging, so the rewritten addressing and register
  allocation cost more than the second barrier saved. The staging phase's cost is then not barrier skew but each
  warp's own issue and latency around the stores and loads.
- B = 16 is 2.15× Ollama (Ollama's best point). The int8 tensor-core GEMM runs at B = 8, 16, 32 and 64 (other
  B use the matvec in groups of 4, 2 and 1 tokens). It reaches 8–20% of int8 peak: per 32-weight sub-block every
  output needs a float scale step (exact numerics), and its shared-memory scale loads and register pressure, not
  the tensor cores, set the speed (ablation in `tools/gen_mma.py`).
  Removing that step was built and measured, then rejected. The change used one activation scale per 128 values
  instead of per 32, integer sub-block scales, and the min term on the tensor cores
  (`docs/plans/int-scale-activations-q128.patch`). It was bit-exact between the GEMM and the matvec, and the GEMMs
  got faster (ffn_up B = 32 120 → 113 µs, ffn_down 148 → 135 µs, output 1573 → 1412 µs). End to end that is
  B = 32 1061 → 1104 tok/s (+4%), and single-stream unchanged. But the coarser activations doubled to quadrupled the logit error
  against the fp32 CPU reference: RMS 0.065 / 0.078 / 0.096 → 0.128 / 0.136 / 0.393 on the three prompts. Prompt 1
  then flipped a near-tie at token 0. The per-32 activation scale is what keeps qe as close to fp32 as llama.cpp.
- The B = 32 Q4_K GEMM was issue-bound, not tensor-bound: its SASS loop issued ~1,600 instructions per 128 `IMMA`
  (256 FFMA, 192 FMUL, 144 FADD, 170 IADD3, …), about 39 TOPS at one instruction per cycle per scheduler against
  24.6 achieved. Each int32 → float conversion was `IADD` (+0x4B400000) + `FADD`. Starting every `mma` chain from
  0x4B400000 instead of 0 puts the bias in the accumulator itself (the sums stay below 2^22), which removes 128 IADDs
  per block. The results are bit-identical (`test_gemm` memcmp), ffn_up/gate/down_q4k at B = 32 are 2–5% faster,
  and the model is 1165 → 1184 tok/s at B = 32 (+1.6%, 4 interleaved runs), 792 → 796 at B = 16. In the Q6_K GEMM
  the same change made the output head 4% slower (1568 → 1638 µs) and is not used.
  The 6-bit sub-block scales and mins were unpacked one bit-field extract each (SHF + SGXT, or 9 ops for sub-blocks
  4..7) before their I2F. Masking them as one word of four clean bytes (`and 0x3F3F3F3F`, or 3–4 ops for sub-blocks
  4..7) lets ptxas fold the shift into the conversion: `shr` + `cvt.rn.f32.u8` is one byte-selecting `I2F.U8`. Same
  values, so the same bits (`test_gemm`). The B = 32 loop went 1,201 → 1,030 SASS instructions per block (spills
  16 → 4 bytes), ffn_up/gate 118 → 110 µs, down 121 → 116 µs; the model 1176.5 → 1205.6 tok/s at B = 32 (+2.5%),
  790 → 801 at B = 16, 507 → 513 at B = 8 (5 interleaved runs each). The ordered matvecs (2/4-row speculative steps)
  got the same unpacking: B = 4 down 84.6 → 82.2 µs, single-stream speculative +0.2%. Q6_K's int8 scales already
  compiled to `I2F.S8` with a byte select.
  CUPTI PC sampling (the `pc_sampling_continuous` sample as root, B = 32 decode) then gave the stall mix. gemm_q4k_nt4
  is 59% of GPU samples: issuing or ready behind another warp 32%, FP32 pipe busy 16%, fixed-latency dependencies
  16% (mostly the FFMA chains), MIO queue full 10% (the header SHFLs and LDS), the per-block barrier 7%, and the
  activation tile's store waiting on its global load 5%. gemm_q6k_nt4 (21%) looks the same. With 4 warps per
  scheduler, "selected" at 15–17% means the issue slots are ~60% used, and no single pipe is saturated. Three
  rebalancing attempts, all bit-identical, measured within noise or slower: half of the Q4_K conversions on I2F
  instead of FADD (FP pipe → XU), the bias trick in the Q6_K GEMM (834 → 713 instructions, output head 1584 →
  1637 µs), and paired v2 loads of the Q6_K activation scales (ptxas had already merged them into LDS.64).
  Measured ceilings for scale (2026-12-18, a microbenchmark of independent mma chains, 4–8 warps per SM): int8
  `mma.m8n8k16` 100 TOPS, f16 `mma.m16n8k8` with f32 accumulation 25 TFLOP/s. The B = 32 gate/up GEMMs (6.44 GOP in
  245 µs) run at 26 TOPS: the int8 tensor pipe is a quarter used, so the fp32 epilogue per 32-weight block (8 FP32
  instructions per row, token and 2 blocks, on Turing's half-rate FP32 pipe) and the stalls above, not the tensor
  cores, set the GEMM's time. The FP32 count itself is not the limit: a scratch gemm_gu (build/gen_mma_x.py, not
  bit-exact, speed only) that scales the integer sum by the 6-bit scale with one IMAD, keeps d and dmin out of the
  loop and folds two per-block accumulators once per 256 weights (6 FP32 instructions instead of 8, two independent
  FMA chains, 188 vs 168 registers, no spills) ran 142/150/239 µs at B = 8/16/32 vs 141–142/149–150/223–231 µs for
  the shipped kernel. So the joint GEMM + matvec arithmetic change it would need (new ids, new llama.cpp agreement) was
  not made.
  The gate/up GEMMs launch 96 CTAs of 128 rows (RG = 2) onto 68 resident slots, so the last wave is part-empty. Smaller CTAs
  don't help: RG = 1 (64 rows, 192 CTAs) is 25–28% slower on every Q4_K shape (ffn_up 116 → 147 µs, attn_q 50 → 59 µs),
  because each activation fragment read from shared memory then feeds one 8-row group instead of two. Bigger CTAs don't fit:
  RG = 3 needs 128 registers with 408 B of spills, and 4096 rows don't divide by 192.
  Folding the split-K reduction into the GEMM (the last CTA of each row tile, found with an atomic counter after a
  `membar.gl`, sums the slices in order, as the ordered matvecs do) removes the separate `splitk_reduce` launches
  (3.3% of GPU samples) and stays bit-identical (`test_gemm`), but the model is slower: B = 8 517.6 → 513.1,
  B = 16 805.0 → 800.3, B = 32 1181.1 → 1154.6 tok/s (5 interleaved runs each). The reduction then runs in one CTA per
  tile at the kernel's tail, where the separate launch spreads it over every SM. Not used.
  A larger split for the 4096-row matrices (q, o; split 4 or 8 instead of 2, matvec and GEMM together so they stay
  identical) left the B = 1 q matvec within noise (26.8–28.7 µs) and made the B = 32 q/o GEMMs slower (45 → 50 µs at
  split 4, 60 µs at 8): the q matvec's 83% of bandwidth is not a CTA-count limit.
- Batched decode attention (B = 32, `QE_PROFILE_POS`): 43 µs per layer at position 8, 84–88 at 128, 136–140 at 256,
  170 at 320, i.e. ~40 µs fixed (1,024 CTAs of one head × sequence in ~10 waves of a ~4 µs dependent chain) plus
  0.44 µs per position (131 KB of K/V, 300 GB/s). At the bench's positions it is ~14% of a step. CUPTI PC sampling
  puts 38% of its stalls on long_scoreboard at the loop loads (load-queue throttling 7%): latency, not load
  throughput. Four exact variants were slower: two heads per CTA (`attn_decode_w2`, 43.6 → 56.2 µs at position 8,
  84 → 98 at 128, 139 → 146 at 256), an L2 prefetch of the head's K rows at kernel start (+3–4%) or K and V (+12%),
  and `.maxnreg 64` for a 4th CTA per SM (spills 24 B, +4%; the 16 KB score array also caps it at 3). Splitting the
  positions over more CTAs (flash-decoding) would change the softmax's float order, so it is out under exact numerics.
- Independent GEMMs run side by side: at B = 8..64 the k and v GEMMs go on two side branches of the step beside q's
  (each split-K in its own workspace slice), and up's beside gate's. The q GEMM's last wave and the tails of gate/up
  otherwise leave SMs idle. Same kernels and inputs, so the same bits (`build/idcmp`-style id comparison over
  single, batched, f16 and int8 KV: identical; sharing one workspace slice between k and v is caught by
  `tests/test_prefill.py`). B = 8: 499 → 503, B = 16: 782 → 790, B = 32: 1108 → 1129 tok/s, 3,490-token prefill
  4.73 → 4.67 s. `QE_NOPAR=1` keeps them serial. At B = 1 the same fork/join costs more than it saves.
- At B = 8, 16 and 32, gate, up, silu·up and the q8 of h are one GEMM launch (`gemm_gu`, `tools/gen_mma.py`):
  the Q4_K GEMM's two 8-row groups per warp read the same 64 rows of gate and of up, so each lane holds g and u of
  the same (token, row). The epilogue computes silu(g)·u with `q8_act` op 1's instructions, stages h in the idle
  activation tile, and each warp quantizes (token, 32-row block) pairs with `q8_act`'s instructions. Every output gets
  the same float operations, so h, its scales and sums equal gate GEMM + up GEMM + `q8_act` byte for byte
  (`test_gemm` at B = 8/16/32; staging the two rows of a lane swapped fails all three). The normed x is quantized to
  its own buffer, since h is written while other CTAs still read x. It removes the f32 gate/up round trip, the silu
  launch and the side branch: B = 8 517.8 → 536.3, B = 16 805.0 → 885.3 (5 interleaved runs), B = 32 1180.6 → 1189.0
  (7 runs; the 4-token-tile kernel runs uncapped at 168 registers, 1 CTA per SM: capped at 128 it spilled 44 B and
  measured 1.4% slower than the separate GEMMs). B = 2 and 4 gain too (their speculative steps run 8-row GEMMs).
  `QE_GUMAX` sets the largest B that uses it (0: off). Its B = 16 kernel was faster than two plain B = 16 GEMMs by
  more than the saved traffic (149 vs 184 µs) because each activation fragment read from shared memory feeds two row
  groups; the plain Q4_K GEMM at B = 16 then got two 8-row groups per warp as well (128-row CTAs, as at B = 32):
  q 42.7 → 39.2, o 38.4 → 34.8, down 96.1 → 84.2 µs, the model 895.0 → 933.4 tok/s (5 interleaved runs). At B = 8
  it was slower (q 31.4 → 37.1 µs) and stays at one group. The same two groups in the Q6_K GEMM at B = 32 (the second
  group's planes at fixed offsets in the same 32-row unit, so no extra pointers) were bit-identical but slower:
  168 registers and 1 CTA per SM: down 147.7 → 167.5 µs, output head 1573 → 1819 µs; capped at 128: 248 B of
  spills, output head 3146 µs. Not used. q, k and v (v only where it is Q4_K) in one segmented GEMM launch
  (`build/qkv_multi.patch`: one 1-D grid, each CTA picks its segment's weights, rows and split) were bit-identical and
  13–15% faster than three serial GEMMs in `test_gemm`, but the engine already runs k and v on side branches beside q:
  B = 8 537.0 → 539.6, B = 16 927.3 → 929.9, B = 32 1194.0 → 1191.2 (5 interleaved runs), within noise. Not used.
  Nor a larger split for the 4096 × 4096 matrices at B = 16 (split 4: q 38.9 → 40.5 µs, o 34.6 → 36.8 µs).
  Batches past 32 (2026-12-19): B = 48 rounds up to the B = 64 graphs, and the 64-token GEMMs were slower than two
  32-token ones. `k_gemm` now runs a 64-token GEMM as two 32-token launches, and B = 64 runs gate/up as two 32-row
  `k_gemm_gu` launches (gate 293 + up 291 + silu_q8 28 → 510 µs per layer; the profiled step 51.9 → 47.1 ms). The
  rows are the same bits (each row's result does not depend on the batch; `tests/test_batch.py` checks B = 64 against
  single-stream). One prompt × 256 tokens, two interleaved runs: B = 64 1173–1196 → 1276–1289 tok/s (+8%), B = 48
  880–904 → 976–984 (+10%). B = 32 (1,335 on this prompt) stays the best batch: a 64-row step still reads the weights
  twice. The `nt8` (64-token) GEMM kernels are no longer built: binary 642,328 → 634,136 B; link-time optimization with `-fno-plt -fno-ident` (`QEFLAGS`) then 628,728 B.
  `gemm_gu` at B = 32 (36% of a step) is not short of warps: its loop is 1,013 SASS instructions per block, 576 of
  them FP32 (the float operations the exact matvec order fixes), so the FMA pipe alone needs ~1,150 cycles per
  warp-block, about as long as the 56.6 MB of gate/up take from memory. 4-warp CTAs (32 rows, 166 registers, 3 CTAs
  = 12 warps per SM, bit-identical) measured 256.6 / 261.2 vs 254.8 / 254.6 µs (QE_PROFILE) and 1200.5 vs 1221.3
  tok/s end to end (5 interleaved runs). Moving half of the int32 → f32 conversions from the biased FADD to
  `cvt.rn.f32.s32` (exact; the XU pipe carries only the 64 scale I2Fs) was slower too: 253.4 / 256.6 vs 245.2 / 248.2 µs.
- Batched prefill shares prompt prefixes: a sequence whose prompt starts like an earlier one copies that sequence's
  K/V for the common positions (one device copy per layer) instead of computing them, in dependency levels (copies,
  then the sequence's own positions; ties go to the shallowest source, since each level with rows costs a pass over
  the weights). Prefill rows do not depend on what they are packed with, so the cache is bit-identical
  (`tests/test_prefill.py` checks nested prefixes over three levels against lock-step decoding, and catches a copy
  one position short). The benchmark cycles 3 prompts over the N sequences, as the Ollama run did, so at N = 32
  only 3 prompts are prefilled: prefill 0.95 → 0.13 s (N = 32: 947.3 → 1052.2 tok/s when it was added).
  `QE_NOSHARE=1` turns it off; `results/engine.json` keeps that run as `batched32_noshare` (1080.5 tok/s, 2.53× Ollama's
  best). Whether Ollama's runner reuses K/V across concurrent requests was not measured, so the conservative
  like-for-like batched ratio is 2.38×.
- Prefill (single-stream and batched) packs prompt positions of all sequences into 32-row steps (a row's KV slot
  is in its state); a 64-row GEMM step costs more than two 32-row ones (49.2 vs 2 × 22.8 ms), so B = 64 is
  decode-only.
- The attention kernels keep all scores in shared memory. Up to ctx 4096 they use the fast static/2-head variants;
  above that, 1-head variants with dynamic shared memory (`attn_decode_w1`, `attn_decode_kv8_w1`,
  `attn_decode_leaf_w1`, `attn_prefill_r2`, `attn_prefill_r2_kv8`) carry ctx up to 15,344 (`QE_CTX_SHARED`; 64 KB
  shared per CTA). Past that, `attn_decode_long` / `_kv8_long` / `_leaf_long` run the same instructions with the
  scores in global memory (one ctx-float slice per row and head, 4 B per position against 512 B of K/V, L1/L2
  resident), bit-identical to the shared-memory kernels (test_kernels; test_spec forces them with `QE_ATTNLONG=1`),
  so ctx goes to the model's trained 40,960 (`QE_CTX_MAX`) as far as VRAM allows: f16 to ~19,000 positions,
  `--kv8` to ~32,500 (with 396 MiB of VRAM held by the desktop), `--kv4` to all 40,960 (section above). A 32,060-token prompt with `--kv8` prefills in 338 s (95 tok/s; every row reads all of K/V)
  and decodes at 19.3 tok/s, answer correct. `attn_prefill_r2_long` / `_kv8` (tools/gen_attnr.py, LONG) are the
  two-rows-per-CTA kernels with the same global scores (`red | part` in 8,320 B of shared memory), bit-identical
  too: on a 15,346-token prompt prefill 78.3 → 64.1 s and decode (speculative steps) 26.5 → 34.3 tok/s. They beat
  the one-row shared-memory kernels from ctx 8,177 (`QE_CTX_SHARED`, where two rows per CTA stop fitting in 64 KB):
  9,342-token prompt, prefill 31.3 → 24.5 s, decode 45.4 → 54.9 tok/s; at 6,565 tokens the shared kernels still
  win (prefill 11.7 vs 13.5 s), so they keep ctx ≤ 8,176. Capped at 128 registers (`.maxnreg`, 28–44 B of spills;
  154/168 before), two CTAs fit per SM: prefill 24.5 → 20.7 s at 9,342 tokens and 64.1 → 51.2 s at 15,346, decode
  54.9 → 58.0 and 34.3 → 37.4 tok/s. Their two rows' scores interleave in one slice per row pair (one 64-bit base).
  Ollama on the same 15,346-token prompt (its own server, flash attention, f16 KV, num_ctx 15,400): prefill 14.6 s
  (1,052 tok/s, tensor-core attention), decode 21.3 tok/s; qe: 51.2 s and 37.4 tok/s, so 1.76× faster decode and
  3.5× slower prefill at this length. qe's prefill attention is exact fp32 on CUDA cores (each row bit-equal to
  its decode step): 6.9e13 FLOP for this prompt is ≥ 9.6 s at the 7.2 TFLOP/s fp32 peak.
  Tensor-core attention (tools/gen_fa.py), now the f16 cache's attention at every ctx (`QE_FA=0`: the fp32
  kernels, with the tree speculation and the fused rope + attention launch, which the tensor-core path lacks):
  `attn_fa` computes 64-position chunks for 4 rows × the 4 query heads of a kv head (one m16n8k8 tile, f16 Q and P,
  f32 accumulation; one pass per cache slot in the row quad) and `attn_fa_comb` merges a row's chunks in chunk
  order. An mma output element is a dot product of its own row only, and chunk boundaries and every reduction order
  are fixed, so a row's result is still bit-identical alone, in a prefill quad, in a speculative step or a batch
  (test_kernels memcmp, test_prefill prefill == stepwise, test_spec); it is not equal to the fp32 kernels (rel.
  error 1.6e-4 on random data), as with llama.cpp's flash attention. Each CTA then walks 32 chunks (2,048
  positions) with a running max (online softmax, chunk order) and writes one partial: 4× fewer Q loads and 32×
  fewer partials than one per chunk. 15,346 tokens: prefill 51.2 → 28.7 (one partial per chunk) → 17.7 s, decode
  37.4 → 55.2 → 69.3 tok/s (Ollama 14.6 s, 21.3 tok/s); 9,342 tokens: 20.5 → 12.5 → 8.9 s, 58.3 → 76.7 → 85.6 tok/s.
  It also wins at short contexts: 6,565 tokens prefill 11.5 → 5.7 s, decode 64.4 → 84.4 tok/s; 2,411 tokens
  2.26 → 1.67 s (prefill pairs keep their own partial buffer); engine bench: speculative median 98.75 → 99.82
  tok/s, B = 32 1199.1 → 1263.7 tok/s, every batch size +1–5%; one pass per token 80.46 → 79.12 (−1.7%, about the
  run-to-run spread; the fused rope + attention launch is fp32-only). Agreement with llama.cpp's greedy ids
  (whose flash attention is f16 too) goes 52 / 37 / 56 → 52 / 37 / 64 tokens. The int8 cache has its own,
  `attn_fa_kv8`: the K/V loads dequantize each int8 against its 32-value block's f16 scale into the same f16 tiles
  (test_kernels: 3.9e-4 against the kv8 fp32 kernels, and a row alone == in its quad; an off-by-one scale offset
  fails at 0.29). Capped at 128 registers (16 B of spills, 132 before), 9,342 tokens with `--kv8`: prefill
  22.0 → 9.4 → 8.9 s, decode 52.4 → 82.2 → 82.4 tok/s. A 30,288-token needle-in-a-haystack prompt (numbered 4-digit lines, `build/long32k.txt`
  from a seeded generator; ctx 32,400, the most that fits beside the weights): prefill 197.6 → 56.1 s (153 → 540
  tok/s), decode 17.3 → 42.4 tok/s, needle found.
  `attn_fa` splits a chunk's 64 positions over its 8 warps, so the softmax max and sums cross warps through shared
  memory, with 3 barriers per chunk: 8.0 TFLOP/s (one 32-row prefill step at position 15,000: 979 µs per layer)
  against the 25 TFLOP/s this card's f32-accumulating mma reaches (a microbenchmark: 1 to 8 independent chains per
  warp, 4 or more warps per SM). Sharing each K/V chunk over 4 row quads per CTA (K/V read once, still cross-warp
  reductions) and prefetching the next chunk's K/V changed nothing (956 / 942 µs): the barriers' phases leave the
  tensor pipe idle, not the loads. `attn_fa_w` gives each warp one row quad and all 64 positions (FA2's layout): S is
  8 tiles of the same k-chain, the max is exact in any order, each 8-position sum uses `attn_fa`'s shuffles and the 8
  sums are added in position order, and P feeds PV from registers (the m16n8 C layout is the k8 A layout), so every
  row is bit-identical to `attn_fa` (test_kernels memcmp of f32 and q8 outputs: 2 and 3 slots, 40 rows in two
  blocks, int8 cache; a skipped chunk, an fma split into mul + add, or a wrong int8 scale block each fail it, and
  the skipped chunk fails `test_prefill` under `QE_FAW_POS=0`). 979 → 614 µs at position 15,000 (12.8 TFLOP/s), but
  its CTA covers 32 rows × 2,048 positions, so short prefixes leave SMs idle (146 → 289 µs at 2,000): prefill pairs
  use it once every row is past `QE_FAW_POS` = 2,048 (512–2,048 measured alike). 15,346 tokens: prefill 16.3 → 13.3 s
  (Ollama 14.6 s); 9,342: 8.2 → 7.3 s, `--kv8` 9.0 → 7.4 s; 6,565: 5.34 → 4.93 s; the 30,288-token `--kv8` prompt
  56.0 → 35.0 s (864 tok/s); ids identical in each pair.
  Smaller partials (G = 8 or 16 chunks instead of 32) were measured and not used. One decode row at G = 32 leaves
  the GPU part-idle at mid contexts: 8 kv heads × ⌈n / 2,048⌉ CTAs. At G = 8, attention for one row at position
  3,000 drops 82 → 45 µs, at 6,000 124 → 78 µs and at 9,000 139 → 112 µs, with 15,000 a tie (build/fa_bench_g*.c).
  A CTA can also run k consecutive groups in one loop that stores each group's partial at its boundary and keeps
  the K/V prefetch going (build/gen_fa_g.py). The grid then picks the CTA count while the bits depend only on G:
  output hashes are equal for 1–32 CTAs per head at G = 8, and at G = 32 they equal the shipped kernels. But the
  engine runs neither. Decode verifies several speculative rows per step, which already spreads the work, and the
  32-row prefill writes and re-reads 4× more partial records (rows × heads × groups × 528 B: 16 MB per layer at
  15,000 positions instead of 4). G = 8 / 16 end to end: prefill 2–6% slower at every length (15,346 tokens 13.31
  → 14.05 / 13.79 s, 9,342 7.16 → 7.43 / 7.43 s), decode +6–7% at 2,411 tokens (94.0 → 99.8 / 101.1 tok/s),
  about even at 6,565 and 9,342 tokens, and −2 to −4% at 15,346 tokens.
  At 32,048 positions (2026-12-19, `QE_PROFILE`, no speculation) one decode row's attention is 259 µs per layer with
  `--kv8` (70 MB of K/V, 269 GB/s) and 233 µs with `--kv4` (53 MB, 229 GB/s), 40–43% of the step; its 128 CTAs
  fill 1.6 waves of the 80 slots that 128 registers allow. Capping `attn_fa_kv8` / `_kv4` at 80 registers for 3 CTAs
  per SM (the same bits) spilled 144–152 B per thread and doubled it (570 / 496 µs). Loading V's raw words one chunk
  ahead as well (like K: issued right after the chunk's V reaches shared memory, dequantised at the next chunk's
  top; 128 registers, no spills, the same bits in test_kernels) was slower too: 259 → 273 µs (`--kv8`), 233 → 244
  µs (`--kv4`). Not used.
  The int8 cache's dequantisation (both FA kernels) was 18 instructions per 8 values (bfe, cvt to f32, f32 multiply,
  cvt to f16 per value) and made `--kv8` decode slower than f16 at long contexts though it reads half the bytes
  (15,346 tokens: 157 µs per layer, 210 GB/s; f16 162 µs, 388 GB/s). Now a byte b ^ 0x80 placed under 0x64 (`prmt`)
  is the f16 1152 + b, `sub.f16x2` leaves b exactly and `mul.rn.f16x2` rounds the exact product b × scale to f16
  once, which is what the f32 product (exact: 8 + 11 significant bits) then `cvt.rn.f16` did: the same bits (output
  hashes equal at 1 and 32 rows, positions 3,000 and 15,000) in 7 instructions per word. One row at position 15,000:
  192 → 160 µs; 32 rows at 3,000: 315 → 242 µs; `attn_fa_kv8` 132 → 122 registers (no spills under its 128 cap).
  `--kv8` at 9,342 tokens: prefill 7.39 → 7.00 s, decode 82.0 → 86.6 tok/s (f16: 7.3 s, 86.4); at 15,346: prefill
  12.9 s and decode 72.7 tok/s against f16's 13.3 s and 70 tok/s; ids unchanged. `attn_fa_kv8` then loads the next chunk's raw K
  right after S (those registers are free until the next chunk) and dequantises it at the next chunk, so the load
  latency hides behind the softmax and PV: one row at position 15,000 160 → 145 µs (the same early load in the f16
  kernel measured 2–7% slower, not used); `--kv8` decode 86.6 → 88.5 tok/s at 9,342 tokens, 72.7 → 74.6 at 15,346.
  Prefill against Ollama (its own server as in the 15k run, flash attention, f16 KV, num_ctx 10,000, a unique first
  line per request so its prompt cache cannot help; `build/ollama_pf.py`; two runs each) against qe f16 cache (three
  runs each): 2,4xx tokens Ollama 1.58–1.66 s, qe 1.65 s; 6,5xx 4.68–4.73 vs 4.75–4.78 s; 9,3xx 7.17–7.19 vs
  7.16–7.22 s (`--kv8` 7.00 s); 15,346 14.6 vs 13.3 s. Even (within 0–3%) up to ~9k tokens, where qe's time is the
  32-row GEMMs (gate/up 245 µs and down 146 µs per layer, issue-bound on the fp32 epilogue per 32-weight block that
  keeps them bit-equal to the matvecs; with the attention launches skipped, a timing-only hack, prefill would be 12%
  shorter at 2,411 tokens and 18% at 6,565); past that qe's attention wins. Speculative steps of 5–8 rows run `attn_fa` as two row quads that each stream the same K/V
  (8 rows at position 15,000: 266 µs, one row 163 µs); one CTA for both quads (K fragments and the staged V chunk
  shared, same per-row bits) measured 269 µs there and 140 against 101 µs at position 3,000: not used. A 9,341-token prompt (this report) prefills in 30.8 s (303 tok/s, attention is O(n²)) and
  decodes at 36.8 tok/s; at 6,720 tokens decode goes 58.3 → 67.1 tok/s with the 1-head row-sharing kernel for
  speculative steps, ids identical. `engine_ctx` checks free VRAM first and prints the largest ctx that fits
  (and the `--kv8` hint). The KV cache is one allocation: as 72 per-layer K and V buffers, each rounded up to
  2 MiB, it wasted up to 144 MiB (`--kv8` ctx 32,500 → 32,900 took 152 MiB more VRAM instead of 30), and the check
  reserved that worst case. With one allocation and a 160 MiB reserve for what is allocated after the check
  (measured: at the limit it gives, 2,411-, 15,346- and 30,288-token prompts run; 100 MiB ran out of memory), the
  largest ctx that fits beside the weights went 18,013 → 18,325–18,460 (f16) and 32,585–32,830 → 33,149–33,419
  (`--kv8`), back to back on this desktop (the free VRAM moves a little between runs). The host-fed token
  embedding rows (single stream and batches of ≤ 8) were one 2.3 KB device row per (slot, position). They are now a
  1,024-row ring per slot on the device; the host buffer keeps a row per position, so the host never overwrites a
  row before its copy runs. Copies and steps share one stream, and one launch reads at most 256 consecutive
  positions of a slot. The first version broke every prompt over 1,024 tokens at its first generated token (2 →
  671): the last prompt token was staged before the prefill, whose position np − 1 − 1,024 then took its ring row.
  It is now staged again after the prefill, single stream and batched. Ids are identical to before for the 2,411-,
  6,565-, 9,342- and 15,346-token prompts (f16 and `--kv8`) and for 3- and 2-sequence batches of 1,000+-token
  prompts. The largest ctx that fits went 18,325–18,460 → 18,585–18,737 (f16) and 33,149–33,419 → 34,037–34,315
  (`--kv8`); at those limits the 15,346- and 30,288-token prompts run. The default KV cache is f16 (like
  llama.cpp), so B = 64 with 256-token generations does not fit in 8 GiB (2.87 GB of KV). `--kv8` stores K/V as
  int8 with an f16 scale per 32 dims (47% less KV memory): B = 64 then fits and runs at 886 tok/s aggregate
  (B = 32: 924 tok/s), and B = 32 needs ~580 MiB less. It changes attention numerics (attention rel. error
  ~1e-2): against llama.cpp's greedy ids it diverges at tokens 47 / 0 / 56 (f16: 52 / 37 / 56). The token-0
  divergence on prompt 1 is a near-tie: "Here's" beats "Sure!" by 0.015 logits (old build: "Sure!" by 0.012),
  so `tests/test_engine.py --kv8` accepts an earlier divergence only where qe's two best logits are its pick and
  llama.cpp's, less than 0.05 apart, prints the margin, and allows this for at most one of the three prompts.
- Single stream runs at 83% of its 96.26 tok/s bound, and the gap is fixed cost per launch. Matvec time against bytes in
  isolation (`test_gemm`) fits a slope of 422–427 GB/s, the DRAM limit, plus an intercept of ~4 µs per launch. In a
  decode step (`QE_PROFILE`, 12.5 ms) the losses per layer are q/k/v 9.8 µs, o 6.3, gate/up 5.8, down 6.5, plus
  attention 7.1 and norm 6.1 µs with DRAM idle: 1.5 ms per token. Fewer launches pay (separate q/k/v launches:
  79.1 → 75.9 tok/s), but the next step does not. A CUDA-graph launch costs 0.92 µs and a software grid barrier
  1.06–1.15 µs (34–136 CTAs, measured), so a persistent megakernel saves nothing on synchronization. It could
  only prefetch the next matrix across the barrier, and that is bounded by the inline L2-prefetch test: ≤ 0.6 µs
  per launch, ≤ 3% per token, for a rewrite of every kernel into one. Two more placements were measured. A prefetch
  kernel on a forked graph branch, during attention or RMSNorm, made o 29.6 → 27.3 µs and gate/up 142 → 139.5 µs, but
  each fork/join cost more: −1.5% tok/s. Prefetching the next matrix's first blocks from every matvec's epilogue
  (1–4 blocks per slice, each matrix of the chain) stayed within ±0.2%: at the 200 W cap, moving DRAM traffic
  earlier buys no time.
- Removing the FFN RMSNorm launch at B = 1 would be worth at most 1.3% (skipping it outright: 80.71 → 81.75 tok/s).
  Folding it into the o matvec, whose last CTA (an arrival counter over the launch) replays `rmsnorm_q8` bit for bit
  with its 128 threads, gave identical ids and logits but ran 1.1% slower (80.72 → 79.82): that replay is on the
  critical path, where in the q/k/v launch it hides under the weight stream.
- Measured dead ends of 2026-12-18. B = 64 is slower than B = 32 even where it fits (96 tokens, f16 KV: 1184 vs 1292
  tok/s; at 256 tokens its 2,736 MiB of KV does not fit: the CUDA context alone takes ~467 MiB of the 8 GiB, the same
  as a bare driver context). In-text draft variants on recorded ids (`build/sim12.py`, 200 held-out outputs, the
  current cost model): matches up to 6 or 8 tokens instead of 4, a majority vote over the earlier occurrences, or a
  3-token table context overriding a 2-token in-text match all stay within +0.06% (1.4022 → ≤ 1.4031 tokens per
  step-cost), bench ids unchanged. Entropy-coding the weights for the upload (the warm start is PCIe-bound, 4.67 GB
  at 12.8 GB/s): Q4_K nibbles carry 3.86 of 4 bits, Q6_K quants 5.81 of 6 (output) to 5.02 (some ffn_down), so an
  order-0 coder saves ≤ ~5% of the bytes, ≤ ~20 ms of the 0.53 s, for a > 13 GB/s GPU decoder and a derived copy of
  the model on disk: not done. Decode attention occupancy: `attn_decode` declares its scores as a static 16 KB array (ctx ≤ 4096),
  which with 80 registers holds it at 3 CTAs per SM, so the earlier `.maxnreg 64` test could not reach a 4th CTA.
  Scores in dynamic shared memory sized for ctx plus `.maxnreg 64` (20 B of spills) gave 4 CTAs: B = 32 attention
  44.3 → 41.5 µs per layer at short context and 133.5 → 125 µs at position 200, but end to end B = 32 went 1203.9 →
  1195.3 tok/s (4 interleaved runs; dynamic shared memory alone 1194.8), and with the kernel's preferred carveout at
  100% shared memory (as the GEMMs need) 1200.1 vs 1199.7: no gain, not used. The same 100% carveout on every
  kernel: B = 1 80.36 vs 80.23 tok/s (nospec), B = 32 1192 vs 1184, within noise; not kept. Two-warp decode attention
  with `.maxnreg 64` at B = 16: 57.7 / 55.1 µs vs 52.9 µs per layer for the current kernel, slower.
- Self-speculation by early exit (no second model; none smaller is on this machine) was ruled out by measurement
  (2026-12-18, a temporary hook running the first L layers + final norm + head before each full step at the same
  position, teacher-forced, `QE_NOSPEC`). Agreement with the full model's greedy token: L = 20 2/18, 30 25/71,
  34 10/18, 35 58/71 (82%). Layers < L give the same K/V as the full step, so a draft costs only ≈ 0.9 · L/36 + 0.1
  (the head) of a step, but a 1-token draft verified in a 2-row step (1.057) pays only if the agreement exceeds
  that cost + 0.057: 0.86 at L = 30, 1.03 at L = 35. The intermediate layers are not trained as exits.
- An exact pruned output head was ruled out by measurement. Q6_K keeps the 2 high bits of each quant in their own
  plane, so a first pass over 39% of the bytes could give every logit ± a rigorous bound, and only rows whose bound
  reaches the best row would need the exact pass. On 189 real decode states, the bound (7.5 · Σ|d·sc·x|) has a
  median of 68.7 logits, against a 35.2 top logit and an actual error of 1.35 rms. No row is ever excluded.
  A low-rank bound fails too (2026-12-18, `build/head_study2.py`): with V_k the top k eigenvectors of WᵀW (W the
  dequantized head), each logit is (W V_k)(V_kᵀ x) ± ‖row residual‖ · ‖x − V_k V_kᵀ x‖. On 546 real decode states
  (q8 x and the engine's logits dumped per step; float W·x matches them to 5e-5), ‖x‖ has a median of 140 and stays
  spread over all directions (‖P⊥x‖ / ‖x‖ = 0.97 at k = 64, 0.875 at k = 1024), so the bound is ~156 logits at k = 1024
  against a top − 100th gap of 23.8. No row is ever excluded at any k.
- The tok/J rows of the main table are at stock clocks (200 W cap); see the energy section for locked clocks.
- Batched GEMMs reach 8–20% of int8 peak. There is no profiler on this machine (ncu/nsys are absent), so the
  remaining limit was found by ablation only.
- Sampling: greedy by default; `--temp T` samples with top-k, top-p and min-p, and repetition penalties are opt-in
  (section "Sampling"; single stream and `--chat` only).
- The greedy reference is llama.cpp's `llama-server` (the binary Ollama ships), not Ollama's API: Ollama
  doesn't return token ids. Ollama's response text matches that reference up to tokens 47 / 37 / 56,
  the same divergence points as qe.
- Both engines are now measured the same way: VRAM is per-process (`nvidia-smi --query-compute-apps`), and
  startup runs from spawning the process to the first generated token, with a warm page cache.
- Exactness is tested kernel by kernel: `test_gemm` checks with memcmp that the GEMM equals the matvec (every
  shape, B = 8..64, acc 0 and 1), that multi-token matvecs equal single-token ones, that the multi-matrix
  launches equal separate launches (Q4_K / Q6_K mixes), and `rmsnorm_q8` against a host emulation of its float
  sequence; `test_kernels` checks the matvec against the fp32 CPU reference (rel. error ≤ 3e-7); `test_gemm` also
  compares the engine's bulk upload (GPU repack, 1 and 2 threads) with the host repack byte for byte. That check failed
  intermittently on 2026-12-18 (about 1 run in 3 for ~20 minutes, then 0 in 168 uploads). Each time it was one byte of
  the 510 MB Q6_K output tensor, always at a device offset ≡ 224 (mod 512), with bit 6 cleared in the uploaded copy
  only. The repack kernel only moves 16-bit words, and 16 GB of random HtoD/DtoH round trips (pinned and pageable)
  plus uniform-pattern fills showed no error. A single fixed bit lane that depends on the data and the time points at
  the card's memory rather than the code. It would change one weight by a few quantization steps; it was never seen in
  the engine tests' output. (The test also raced: its 0xA5 fill ran on the legacy stream, unordered with the upload's
  streams. It now synchronizes first.)
  `test_prefill.py` checks chunked prefill against one-token-per-step prefill for prompts of 1 to 150 tokens
  (every padded chunk size, two and three chunks); with the chunk offset removed from the positions it fails.
