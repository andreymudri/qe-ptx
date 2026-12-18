#!/usr/bin/env python3
"""One-shot rewrite, applied to the one-position-per-pass kernel of commit 113eac6 (git show 113eac6:src/kernels.ptx;
then run gen_kv8.py, gen_attn16.py, gen_fuse.py, gen_attnw.py), of the CTA order and of the score loop (SLOOP..SDONE) and the V loop (VLOOP..VDONE) of attn_decode in src/kernels.ptx (re-run
tools/gen_kv8.py and tools/gen_fuse.py after it: they derive their kernels from attn_decode's text).

Each loop takes US / UV positions per warp pass (t + 8u) in two register sets, software-pipelined: the loads of pass
i+1 are in flight while pass i computes. Every position's arithmetic, and each warp's V fma chain order (positions
warp, warp + 8, ...), are the one-position-per-pass loop's, so the output is bit-identical to it. The score loop
reduces its US positions' lane partials in one transposed butterfly (see score()): 9 shuffles for 8 positions instead
of 40, with no chain of 5 dependent shuffles per position (ptxas does not interleave those across positions: each
shfl.sync group sits in its own convergence region). Measured on qwen3-8B, B = 1: attention at 3,800 positions
225 -> 111 us per layer (pipelining) -> 73 us (transposed butterfly); 3,400-token decode 48.9 -> 63.1 -> 68.5 tok/s.
US = UV = 8; 16 positions per pass gained 2% for 20 KB of code, 32 was slower; the loops are then bound by one SM's
load throughput (fewer CTAs, cache operators, or no f16 conversions measured no faster).

usage: gen_attn.py [US [UV]]   (default 8 8)"""
import os, sys
US = int(sys.argv[1]) if len(sys.argv) > 1 else 8; UV = int(sys.argv[2]) if len(sys.argv) > 2 else US
U = max(US, UV)
P = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "src", "kernels.ptx")
src = open(P).read()
a = src.index(".visible .entry attn_decode(")
e = src.index("\n}\n", a)
k = src[a:e]
def rep(k, old, new):
    assert k.count(old) == 1, old
    return k.replace(old, new)
assert "%ru<" not in k, "attn_decode is already unrolled: run this on the one-position kernel (git show 113eac6:src/kernels.ptx)"
# CTA order: the heads of a kv group fastest, then rows, then groups (scheduling only)
k = rep(k, "\tmov.u32 %r41, %ctaid.y;                 // sequence\n", """\t// CTA order: the heads of a kv group fastest, then rows, then groups, so the CTAs running together share K/V in
\t// L2 (a group's heads always; prefill rows of one sequence too). Scheduling only: same arithmetic.
\tmov.u32 %r46, %ctaid.y;
\tmov.u32 %r47, %nctaid.x;
\tmov.u32 %r48, %ctaid.x;
\tmad.lo.u32 %r46, %r46, %r47, %r48;      // linear CTA index
\trem.u32 %r48, %r46, %r2;               // head within the group
\tdiv.u32 %r46, %r46, %r2;
\tmov.u32 %r47, %nctaid.y;
\trem.u32 %r41, %r46, %r47;              // sequence
\tdiv.u32 %r49, %r46, %r47;              // group
\tmad.lo.u32 %r49, %r49, %r2, %r48;      // head
""")
k = rep(k, "\tmov.u32 %r4, %ctaid.x;                  // head\n", "\tmov.u32 %r4, %r49;                      // head\n")
k = rep(k, "\t.reg .b16  %h<4>;\n", f"\t.reg .b16  %h<4>;\n\t.reg .b32  %ru<{8*U}>;\n\t.reg .b64  %rdu<{4*U}>;\n\t.reg .pred %pu<{2*U}>, %pv;\n\t.reg .f32  %fu<{2*U}>;\n"
                                         "\t.reg .f32  %fp<32>, %fs, %fk, %fr;\n\t.reg .pred %pb0, %pb1, %pb2, %pb3, %pb4, %pg0, %pl;\n\t.reg .b32  %rl8, %rpl;\n")
R = lambda s, i: f"%ru{4*U*s + i}"          # set s: u = position, U+u = offset, 2U+2u(+1) = raw
def loads(s, t, base, n, sv, UU):
    out = []
    for u in range(UU):
        p, rd = f"%pu{U*s+u}", f"%rdu{2*U*s+u}"
        out += [f"\tadd.u32 {R(s,u)}, {t}, {8*u};", f"\tsetp.lt.u32 {p}, {R(s,u)}, {n};",
                f"\tmad.lo.u32 {R(s,U+u)}, {R(s,u)}, %r9, %r12;",
                f"\tmul.wide.u32 {rd}, {R(s,U+u)}, 2;", f"\tadd.u64 {rd}, {base}, {rd};",
                f"\t@{p} ld.global.v2.u32 {{{R(s,2*U+2*u)}, {R(s,2*U+2*u+1)}}}, [{rd}];"]
        if sv:
            out += ["\tmov.u32 %r29, sc;", f"\tshl.b32 %r30, {R(s,u)}, 2;", "\tadd.u32 %r29, %r29, %r30;",
                    f"\t@{p} ld.shared.f32 %fu{U*s+u}, [%r29];"]
    return out
def conv(s, u):
    return [f"\tmov.b32 {{%h0, %h1}}, {R(s,2*U+2*u)};", f"\tmov.b32 {{%h2, %h3}}, {R(s,2*U+2*u+1)};",
            "\tcvt.f32.f16 %f5, %h0;", "\tcvt.f32.f16 %f6, %h1;", "\tcvt.f32.f16 %f7, %h2;", "\tcvt.f32.f16 %f8, %h3;"]
def score(s):
    """US = 8 positions u = 0..7: lane partials (4-term fma chains) %fp<u>, then one transposed butterfly for all 8:
    at xor 16 / 8 / 4 a lane keeps the half of its positions selected by lane bits 4 / 3 / 2 and adds the partner's
    partials of that half; xor 2 and 1 finish within 4-lane groups. Each position's sum combines exactly the subtrees
    of its own 5-level butterfly (float add commutes), so it is the one-position kernel's value bit for bit, with 9
    shuffles instead of 40 and no serial chain of dependent shuffles per position. Lane l ends with position
    u = (l >> 2) & 7; lanes with l & 3 == 0 store it."""
    assert US in (2, 4, 8, 16, 32)
    lv = US.bit_length() - 1
    out = []
    for u in range(US):
        out += conv(s, u) + [f"\tmul.f32 %fp{u}, %f1, %f5;", f"\tfma.rn.f32 %fp{u}, %f2, %f6, %fp{u};",
                             f"\tfma.rn.f32 %fp{u}, %f3, %f7, %fp{u};", f"\tfma.rn.f32 %fp{u}, %f4, %f8, %fp{u};"]
    for i in range(lv):   # split levels: xor 16 >> i, keyed on lane bit 4 - i
        half, off = US >> (i + 1), 16 >> i
        for k in range(half):
            out += [f"\tselp.f32 %fs, %fp{k}, %fp{k+half}, %pb{4-i};", f"\tselp.f32 %fk, %fp{k+half}, %fp{k}, %pb{4-i};",
                    f"\tshfl.sync.bfly.b32 %fr, %fs, {off}, 31, -1;", f"\tadd.f32 %fp{k}, %fk, %fr;"]
    for off in [16 >> i for i in range(lv, 5)]:
        out += [f"\tshfl.sync.bfly.b32 %fr, %fp0, {off}, 31, -1;", "\tadd.f32 %fp0, %fp0, %fr;"]
    out += ["\tmul.f32 %f9, %fp0, %f40;", f"\tadd.u32 %rpl, {R(s,0)}, %rl8;", "\tsetp.lt.u32 %pl, %rpl, %r3;",
            "\t@%pl max.f32 %f10, %f10, %f9;", "\tand.pred %pv, %pl, %pg0;",
            "\tmov.u32 %r17, sc;", "\tshl.b32 %r18, %rpl, 2;", "\tadd.u32 %r17, %r17, %r18;", "\t@%pv st.shared.f32 [%r17], %f9;"]
    return out
_lv = US.bit_length() - 1   # lane l ends with position u = (l >> (5 - lv)) & (US - 1); lanes with l % (32 / US) == 0 store it
SPRE = sum([[f"\tand.b32 %rl8, %r8, {1 << b};", f"\tsetp.ne.u32 %pb{b}, %rl8, 0;"] for b in range(5 - _lv, 5)], []) + [
        f"\tand.b32 %rl8, %r8, {(32 >> _lv) - 1};", "\tsetp.eq.u32 %pg0, %rl8, 0;",
        f"\tshr.u32 %rl8, %r8, {5 - _lv};", "\tshl.b32 %rl8, %rl8, 3;"]   # %rl8 = 8 u
def vacc(s):
    out = []
    for u in range(UV):
        p, f = f"%pu{U*s+u}", f"%fu{U*s+u}"
        out += conv(s, u) + [f"\t@{p} fma.rn.f32 %f20, {f}, %f5, %f20;", f"\t@{p} fma.rn.f32 %f21, {f}, %f6, %f21;",
                             f"\t@{p} fma.rn.f32 %f22, {f}, %f7, %f22;", f"\t@{p} fma.rn.f32 %f23, {f}, %f8, %f23;"]
    return out
def loop(tag, t, base, n, sv, comp, done, pr, UU):
    L = [f"\t// {UU} positions per warp pass (t + 8u), two register sets: pass i+1's loads fly while pass i computes"]
    L += SPRE if comp is score else []
    L += loads(0, t, base, n, sv, UU)
    L += [f"{tag}:", f"\tsetp.ge.u32 {pr}, {t}, {n};", f"\t@{pr} bra {done};", f"\tadd.u32 {t}, {t}, {8*UU};"]
    L += loads(1, t, base, n, sv, UU) + comp(0)
    L += [f"\tsetp.ge.u32 {pr}, {t}, {n};", f"\t@{pr} bra {done};", f"\tadd.u32 {t}, {t}, {8*UU};"]
    L += loads(0, t, base, n, sv, UU) + comp(1)
    L += [f"\tbra.uni {tag};", ""]
    return L
s0 = k.index("SLOOP:\n"); s1 = k.index("SDONE:\n")
# the score loop's lanes each hold their own positions' maxima: reduce %f10 over the warp (max is exact)
k = rep(k, "SDONE:\n", "SDONE:\n" + "".join(f"\tshfl.sync.bfly.b32 %f11, %f10, {o}, 31, -1; max.f32 %f10, %f10, %f11;\n" for o in (16, 8, 4, 2, 1)))
k = k[:s0] + "\n".join(loop("SLOOP", "%r13", "%rd2", "%r3", False, score, "SDONE", "%p1", US)) + k[s1:]
v0 = k.index("VLOOP:\n"); v1 = k.index("VDONE:\n")
k = k[:v0] + "\n".join(loop("VLOOP", "%r25", "%rd3", "%r3", True, vacc, "VDONE", "%p5", UV)) + k[v1:]
src = src[:a] + k + src[e:]
open(P, "w").write(src)
