#!/usr/bin/env python3
"""One-shot: appends qk_norm_rope_leaf and attn_decode_leaf to src/kernels.ptx, copies of qk_norm_rope and attn_decode
for tree speculation (one leaf row per step; single stream only, so batched decode keeps the unchanged kernels:
the per-load selp below cost B = 32 0.4%).

A row whose state field 2 (cache slot) has bit 31 set is a leaf: it reads the cache of slot 0, and its own K/V row
(position pos) lives in a scratch row R = field & 0x7fffffff of slot 0's cache instead of row pos. So a leaf at the
same position as another row of the step (an alternative draft token) does not overwrite that row's K/V.
  qk_norm_rope: a leaf writes K/V to row R (RoPE still uses pos).
  attn_decode: a leaf reads positions < pos from slot 0 and position pos from row R: every K/V load address picks
  its base with one selp (p >= pos, only p == pos is loaded). For other rows both bases are the slot's: the loads
  and the arithmetic are unchanged, so every row stays bit-identical to a single-row step.
Run once (refuses to run twice)."""
import os, re, sys
P = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "src", "kernels.ptx")
s = open(P).read()
if "_leaf(" in s: sys.exit("gen_leaf.py: already applied")
L0 = s.split("\n")
def body(name):   # the entry's text, renamed
    i = next(k for k, l in enumerate(L0) if l.startswith(f".visible .entry {name}("))
    j = next(k for k in range(i + 1, len(L0)) if L0[k].startswith(".visible .entry"))
    while not L0[j - 1].startswith("}"): j -= 1
    return [L0[i].replace(f"{name}(", f"{name}_leaf(")] + L0[i + 1:j]
L = body("qk_norm_rope") + [""] + body("attn_decode")
def span(name):
    i = next(k for k, l in enumerate(L) if l.startswith(f".visible .entry {name}_leaf("))
    j = next((k for k in range(i + 1, len(L)) if L[k].startswith(".visible .entry")), len(L))
    return i, j
def decode(slot):   # leaf flag, scratch row, slot 0 for a leaf
    return [f"\tshr.u32 %rlf, {slot}, 31;", "\tsetp.ne.u32 %plf, %rlf, 0;",
            f"\tand.b32 %rlr, {slot}, 0x7fffffff;", f"\tselp.b32 {slot}, 0, {slot}, %plf;   // leaf: slot 0, own K/V in row %rlr"]

# qk_norm_rope
i, j = span("qk_norm_rope")
k = next(k for k in range(i, j) if L[k].strip() == "{")
L.insert(k + 1, "\t.reg .b32 %rlf, %rlr, %rwp;\n\t.reg .pred %plf;"); j += 1
k = next(k for k in range(i, j) if "ld.global.u32 %r36, [%rd7+8];" in L[k])
L[k + 1:k + 1] = decode("%r36"); j += 4
k = next(k for k in range(i, j) if L[k].strip().startswith("mul.lo.u32 %r12, %r5, %r11;"))
L[k:k + 1] = ["\tselp.b32 %rwp, %rlr, %r5, %plf;              // cache row written: pos, or the leaf's scratch row",
              "\tmul.lo.u32 %r12, %rwp, %r11;"]

# attn_decode
i, j = span("attn_decode")
k = next(k for k in range(i, j) if L[k].strip() == "{")
L.insert(k + 1, "\t.reg .b32 %rlf, %rlr, %rpos, %rtp;\n\t.reg .pred %plf, %plp;\n\t.reg .b64 %rdk2, %rdk3, %rdsel, %rdt;"); j += 1
k = next(k for k in range(i, j) if "ld.global.u32 %r45, [%rd4+8];" in L[k])
L[k + 1:k + 1] = decode("%r45"); j += 4
k = next(k for k in range(i, j) if "shl.b32 %r9, %r1, 7;" in L[k])
L[k + 1:k + 1] = ["\tsub.u32 %rpos, %r3, 1;                  // pos",
                  "\tsub.u32 %rtp, %rlr, %rpos;", "\tmul.wide.u32 %rdt, %rtp, %r9;", "\tshl.b64 %rdt, %rdt, 1;",
                  "\tadd.u64 %rdk2, %rd2, %rdt;               // leaf: base + rdt + pos*stride = scratch row",
                  "\tadd.u64 %rdk3, %rd3, %rdt;", "\tselp.b64 %rdk2, %rdk2, %rd2, %plf;", "\tselp.b64 %rdk3, %rdk3, %rd3, %plf;"]
j += 8
n = 0
for k in range(i, j):
    m = re.match(r"\tadd\.u64 (%rdu\d+), %rd([23]), (%rdu\d+);$", L[k])
    if not m: continue
    mm = re.match(r"\tmad\.lo\.u32 %ru\d+, (%ru\d+), %r9, %r12;", L[k - 2])
    assert mm, L[k - 2]
    L[k] = (f"\tsetp.ge.u32 %plp, {mm.group(1)}, %rpos; selp.b64 %rdsel, %rdk{m.group(2)}, %rd{m.group(2)}, %plp; "
            f"add.u64 {m.group(1)}, %rdsel, {m.group(3)};")
    n += 1
assert n == 48, n
open(P, "w").write(s.rstrip("\n") + "\n\n" + "\n".join(L) + "\n")
print("gen_leaf.py: qk_norm_rope_leaf + attn_decode_leaf,", n, "load addresses")
