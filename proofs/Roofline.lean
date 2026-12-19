/-!
# Roofline bounds for Qwen3-8B Q4_K_M decoding on this RTX 2060 SUPER

Every constant below is an integer taken from a file in `results/`, produced by a script in this
repo on this machine (units in the comments). Core Lean 4 only: `decide` and `omega`, no Mathlib,
no `sorry`, no `native_decide`.

Each bound is a theorem of the form *physical hypotheses → rate bound*. The hypotheses are the
model; they are stated as explicit premises, so a reader can see exactly what is assumed:

* `reads`  — a forward pass reads every weight it uses; at most the on-chip storage `C` can be
             kept on the chip between passes.
* `bw`     — bytes moved from DRAM in `t` µs are at most `BW · t`.
* `work`   — computing the exact model costs at least `P` multiply-accumulates per emitted token,
             whatever the schedule (batching, speculative decoding, ...).
* `rate`   — the GPU performs at most `Fmac` such MACs per µs.
* `floor`  — while running, the board draws at least its idle power (empirical axiom).
* `emac`   — each MAC costs at least `eMac` of marginal energy (empirical axiom, see `emac_measured`).

Rates are expressed without division: "n tokens in t µs at most R tok/s" is `n * 10^6 ≤ R * t`.

## Constants
| name    | value          | unit        | source |
|---------|----------------|-------------|--------|
| W       | 4671768832     | B / token   | results/model_counts.json `W_token_bytes` |
| Wres    | 5021827072     | B           | results/model_counts.json `W_resident_bytes` |
| P       | 7568097280     | MAC / token | results/model_counts.json `P_matmul_params` |
| C       | 16449536       | B           | L2 4 MiB + RF 34·256 KiB + L1/smem 34·96 KiB (generous) |
| BW      | 448064         | B / µs      | 2 · 7001 MHz · 32 B (device attributes); measured 425300 |
| Fmac    | 73113600       | MAC / µs    | 1024 int8 MAC/clk/SM · 34 SMs · 2100 MHz (max clock); measured 65245000 |
| PCIe    | 16000          | B / µs      | gen3 x16 = 15754 rounded up; measured 13140 |
| HostBW  | 100000         | B / µs      | generous: dual-channel DDR4 is ≤ 51200 |
| Pfloor  | 22310          | mW          | results/hw.json `idle_power_w_min` |
| eMac    | 823            | fJ / MAC    | measured 2469 (see `emac_measured`) divided by 3 as a DVFS margin |
-/

namespace Roofline

/-! ## Derived constants, checked by the kernel -/

/-- On-chip storage: L2 (4 MiB) + register files (34 SMs × 64 Ki × 4 B) + L1/shared (34 × 96 KiB). -/
theorem onchip : 4194304 + 34 * 65536 * 4 + 34 * 98304 = 16449536 := by decide

/-- Bytes that must come from DRAM per token: W − C. -/
theorem w_minus_c : 4671768832 - 16449536 = 4655319296 := by decide

/-- DRAM pin bandwidth from the device attributes: 2 transfers/clk · 7001 MHz · 256 bit = 448064 B/µs. -/
theorem pin_bw : 2 * 7001 * (256 / 8) = 448064 := by decide

/-- Max-clock int8 tensor-core MAC rate: 1024 MAC/clk/SM · 34 SMs · 2100 MHz. -/
theorem fmac_def : 1024 * 34 * 2100 = 73113600 := by decide

/-- The measured int8 peak (130.49 TOPS = 65245000 MAC/µs) is below `Fmac`. -/
theorem fmac_covers_measured : 13049 * 10000 / 2 ≤ 73113600 := by decide

/-- Exact q4 × q8 products cost the same or more on the faster precisions:
    int4 (260.98 TOPS) needs 2 passes for an 8-bit activation, binary (1043.96 TOPS) needs
    4 × 8 = 32 bit-plane passes. In MAC/µs ×100: int8 = s8/2, int4 = s4/2/2, b1 = b1/2/32.
    So the int8 rate bounds every tensor-core path for this model's arithmetic. -/
theorem int8_is_fastest_exact : 26098 / 2 / 2 ≤ 13049 / 2 ∧ 104396 / 2 / 32 ≤ 13049 / 2 := by decide

/-- Measured marginal energy per MAC (results/hw.json): (180955 − 22310) mW at 128.48 TOPS sustained.
    mW / (ops/µs) = nJ/op; ×10^6 → fJ; ×2 ops per MAC. -/
theorem emac_measured : (180955 - 22310) * 2 * 1000000 / 128480000 = 2469 := by decide

theorem emac_margin : 2469 / 3 = 823 := by decide

/-! ## General lemma -/

theorem chain {a b c : Nat} (h₁ : a ≤ b) (h₂ : b ≤ c) : a ≤ c := Nat.le_trans h₁ h₂

/-- Rescale a rate bound: from `n·a ≤ b·t` and the constant check `c·b ≤ a·d`, get `n·c ≤ d·t`.
    (`omega` hits Lean's recursion limit on these 10-digit coefficients, so the step is explicit.) -/
theorem scale {n t a b c d : Nat} (h : n * a ≤ b * t) (hk : c * b ≤ a * d) (hb : 0 < b) :
    n * c ≤ d * t := by
  apply Nat.le_of_mul_le_mul_left _ hb
  calc b * (n * c) = n * (c * b) := by rw [Nat.mul_comm b, Nat.mul_assoc]
    _ ≤ n * (a * d) := Nat.mul_le_mul_left n hk
    _ = (n * a) * d := by rw [Nat.mul_assoc]
    _ ≤ (b * t) * d := Nat.mul_le_mul_right d h
    _ = b * (d * t) := by rw [Nat.mul_assoc, Nat.mul_comm t]

/-- Compose a rate bound with a linear cost: `n·a ≤ b·t` and `c·t ≤ E` give `n·(a·c) ≤ b·E`. -/
theorem compose {n t a b c E : Nat} (h₁ : n * a ≤ b * t) (h₂ : c * t ≤ E) :
    n * (a * c) ≤ b * E :=
  calc n * (a * c) = (n * a) * c := by rw [Nat.mul_assoc]
    _ ≤ (b * t) * c := Nat.mul_le_mul_right c h₁
    _ = b * (c * t) := by rw [Nat.mul_assoc, Nat.mul_comm t]
    _ ≤ b * E := Nat.mul_le_mul_left b h₂

/-! ## 1. Single-stream tok/s (one forward pass per token) -/

/-- n tokens decoded one pass per token in t µs: at most 96.26 tok/s. -/
theorem single_ceiling {n t D : Nat}
    (reads : n * 4655319296 ≤ D) (bw : D ≤ 448064 * t) :
    n * 100000000 ≤ 9626 * t :=
  scale (chain reads bw) (by decide) (by decide)

/-- 1000 × Ollama's 63.93 tok/s (= 63930 tok/s) is impossible one pass per token. -/
theorem single_not_1000x {n t D : Nat} (hn : 0 < n)
    (reads : n * 4655319296 ≤ D) (bw : D ≤ 448064 * t) :
    ¬ (6393000 * t ≤ n * 100000000) := by
  have h := single_ceiling reads bw
  omega

/-! ## 2. Any schedule: batching, speculative decoding (compute bound) -/

/-- Whatever the schedule, n exact tokens in t µs: at most 9661 tok/s on this GPU. -/
theorem compute_ceiling {n t M : Nat}
    (work : n * 7568097280 ≤ M) (rate : M ≤ 73113600 * t) :
    n * 1000000 ≤ 9661 * t :=
  scale (chain work rate) (by decide) (by decide)

/-- 1000 × Ollama single-stream (63930 tok/s) is impossible even with speculative decoding. -/
theorem single_not_1000x_any_schedule {n t M : Nat} (hn : 0 < n)
    (work : n * 7568097280 ≤ M) (rate : M ≤ 73113600 * t) :
    ¬ (63930 * t ≤ n * 1000000) := by
  have h := compute_ceiling work rate
  omega

/-- 1000 × Ollama's best batched aggregate (427.4 tok/s at N = 16 → 427400 tok/s) is impossible. -/
theorem batched_not_1000x {n t M : Nat} (hn : 0 < n)
    (work : n * 7568097280 ≤ M) (rate : M ≤ 73113600 * t) :
    ¬ (427400 * t ≤ n * 1000000) := by
  have h := compute_ceiling work rate
  omega

/-! ## 3. Tokens per joule (E in fJ; mW · µs = 10^6 fJ) -/

/-- One pass per token at ≥ idle power: at most 4.315 tok/J. -/
theorem single_energy_ceiling {n t D E : Nat}
    (reads : n * 4655319296 ≤ D) (bw : D ≤ 448064 * t) (floor : 22310000000 * t ≤ E) :
    n * 1000000000000000000 ≤ 4315 * E :=
  scale (n := n) (a := 100000000 * 22310000000) (b := 9626)
    (compose (single_ceiling reads bw) floor) (by decide) (by decide)

/-- 1000 × Ollama's 0.3208 tok/J (= 320.8 tok/J) is impossible one pass per token. -/
theorem single_energy_not_1000x {n t D E : Nat} (hn : 0 < n)
    (reads : n * 4655319296 ≤ D) (bw : D ≤ 448064 * t) (floor : 22310000000 * t ≤ E) :
    ¬ (3208 * E ≤ n * 10000000000000000) := by
  have h := single_energy_ceiling reads bw floor
  omega

/-- Any schedule, ≥ eMac fJ per MAC: at most 161 tok/J. -/
theorem energy_ceiling {n M E : Nat}
    (work : n * 7568097280 ≤ M) (emac : 823 * M ≤ E) :
    n * 1000000000000000 ≤ 161 * E :=
  scale (a := 7568097280 * 823) (b := 1)
    (compose (b := 1) (by rw [Nat.one_mul]; exact work) emac) (by decide) (by decide)

/-- 1000 × Ollama single-stream tok/J (320.8) is impossible with any schedule. -/
theorem single_energy_not_1000x_any_schedule {n M E : Nat} (hn : 0 < n)
    (work : n * 7568097280 ≤ M) (emac : 823 * M ≤ E) :
    ¬ (3208 * E ≤ n * 10000000000000000) := by
  have h := energy_ceiling work emac
  omega

/-- 1000 × Ollama's best batched tok/J (2.246 → 2246 tok/J) is impossible. -/
theorem batched_energy_not_1000x {n M E : Nat} (hn : 0 < n)
    (work : n * 7568097280 ≤ M) (emac : 823 * M ≤ E) :
    ¬ (2246 * E ≤ n * 1000000000000000) := by
  have h := energy_ceiling work emac
  omega

/-! ## 4. Footprint and startup -/

/-- VRAM 1000 × below Ollama's 4744 MiB (V ≤ 4974444 B): the weights that are neither resident nor
    on chip cross PCIe every token, so at most 3.441 tok/s. -/
theorem vram_1000x_ceiling {n t V X : Nat} (hV : V ≤ 4974444)
    (reads : n * (4671768832 - V - 16449536) ≤ X) (pcie : X ≤ 16000 * t) :
    n * 1000000000 ≤ 3441 * t := by
  have h₁ : 4650344852 ≤ 4671768832 - V - 16449536 := by omega
  have h₂ : n * 4650344852 ≤ n * (4671768832 - V - 16449536) := Nat.mul_le_mul (Nat.le_refl n) h₁
  exact scale (chain h₂ (chain reads pcie)) (by decide) (by decide)

/-- So 1000 × less VRAM than Ollama cannot keep even 1/10 of Ollama's speed (6.393 tok/s). -/
theorem vram_not_1000x {n t V X : Nat} (hn : 0 < n) (hV : V ≤ 4974444)
    (reads : n * (4671768832 - V - 16449536) ≤ X) (pcie : X ≤ 16000 * t) :
    ¬ (6393 * t ≤ n * 1000000000) := by
  have h := vram_1000x_ceiling hV reads pcie
  omega

/-- Cold start to first token: the weights of one pass (W − C bytes) must reach the processor from
    host memory, at most HostBW = 100000 B/µs on any path. So startup ≥ 46553 µs. -/
theorem startup_floor {t D : Nat} (reads : 4655319296 ≤ D) (bw : D ≤ 100000 * t) :
    46553 ≤ t := by
  have h := chain reads bw
  omega

/-- 1000 × faster than Ollama's 4.358 s cold start (4358 µs) is impossible. -/
theorem startup_not_1000x {t D : Nat} (reads : 4655319296 ≤ D) (bw : D ≤ 100000 * t) :
    ¬ (t ≤ 4358) := by
  have h := startup_floor reads bw
  omega

/-- Binary size has no lower bound beyond the code: decided by a constructive witness.
    qe (628,728 B: the build with the HTTP server, tools, JSON mode and schemas, without the 64-token GEMM
    kernels, linked with LTO, 2026-12-19; results/engine.json `binary_bytes` is the 642,328 B build before) is ≥ 1000 × smaller than Ollama's
    binary + libraries. -/
theorem binary_1000x_witness : 628728 * 1000 ≤ 41123760 + 662383402 := by decide

/-! ## 5. The measured engine is consistent with the ceilings -/

/-- qe (results/engine.json): single-stream one pass per token 79.54 tok/s ≤ 96.26, 0.3998 tok/J ≤ 4.315; with exact
speculative decoding 100.18 tok/s ≤ 9661 and 0.5152 tok/J ≤ 161; batched 1265.6 tok/s ≤ 9661. -/
theorem measured_within : 7954 ≤ 9626 ∧ 3998 ≤ 43150 ∧ 10018 ≤ 966100 ∧ 5152 ≤ 1610000 ∧ 12656 ≤ 96610 := by decide

end Roofline
