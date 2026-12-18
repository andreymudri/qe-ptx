#!/usr/bin/env python3
"""One-shot rewrite, applied to the one-position-per-pass kernel of commit 113eac6, of the score loop (SLOOP..SDONE) and the V loop (VLOOP..VDONE) of attn_decode in src/kernels.ptx (re-run
tools/gen_kv8.py and tools/gen_fuse.py after it: they derive their kernels from attn_decode's text).

Each loop takes US / UV positions per warp pass (t + 8u) in two register sets, software-pipelined: the loads of pass
i+1 are in flight while pass i computes. Every position's arithmetic, and each warp's V fma chain order (positions
warp, warp + 8, ...), are the one-position-per-pass loop's, so the output is bit-identical to it. Measured on
qwen3-8B, B = 1, 3380-token context: attention 225 -> 97 us per layer; US = UV = 8 (16 positions of code per loop;
UV = 16 or 32, or a single set at U = 16, measured no faster).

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
k = rep(k, "\t.reg .b16  %h<4>;\n", f"\t.reg .b16  %h<4>;\n\t.reg .b32  %ru<{8*U}>;\n\t.reg .b64  %rdu<{4*U}>;\n\t.reg .pred %pu<{2*U}>, %pv;\n\t.reg .f32  %fu<{2*U}>;\n")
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
    out = []
    for u in range(US):
        p = f"%pu{U*s+u}"
        out += conv(s, u) + ["\tmul.f32 %f9, %f1, %f5;", "\tfma.rn.f32 %f9, %f2, %f6, %f9;", "\tfma.rn.f32 %f9, %f3, %f7, %f9;", "\tfma.rn.f32 %f9, %f4, %f8, %f9;",
               "\tshfl.sync.bfly.b32 %f11, %f9, 16, 31, -1; add.f32 %f9, %f9, %f11;",
               "\tshfl.sync.bfly.b32 %f11, %f9, 8, 31, -1;  add.f32 %f9, %f9, %f11;",
               "\tshfl.sync.bfly.b32 %f11, %f9, 4, 31, -1;  add.f32 %f9, %f9, %f11;",
               "\tshfl.sync.bfly.b32 %f11, %f9, 2, 31, -1;  add.f32 %f9, %f9, %f11;",
               "\tshfl.sync.bfly.b32 %f11, %f9, 1, 31, -1;  add.f32 %f9, %f9, %f11;",
               "\tmul.f32 %f9, %f9, %f40;", f"\t@{p} max.f32 %f10, %f10, %f9;",
               "\tsetp.eq.u32 %pv, %r8, 0;", f"\tand.pred %pv, %pv, {p};",
               "\tmov.u32 %r17, sc;", f"\tshl.b32 %r18, {R(s,u)}, 2;", "\tadd.u32 %r17, %r17, %r18;", "\t@%pv st.shared.f32 [%r17], %f9;"]
    return out
def vacc(s):
    out = []
    for u in range(UV):
        p, f = f"%pu{U*s+u}", f"%fu{U*s+u}"
        out += conv(s, u) + [f"\t@{p} fma.rn.f32 %f20, {f}, %f5, %f20;", f"\t@{p} fma.rn.f32 %f21, {f}, %f6, %f21;",
                             f"\t@{p} fma.rn.f32 %f22, {f}, %f7, %f22;", f"\t@{p} fma.rn.f32 %f23, {f}, %f8, %f23;"]
    return out
def loop(tag, t, base, n, sv, comp, done, pr, UU):
    L = [f"\t// {UU} positions per warp pass (t + 8u), two register sets: pass i+1's loads fly while pass i computes"]
    L += loads(0, t, base, n, sv, UU)
    L += [f"{tag}:", f"\tsetp.ge.u32 {pr}, {t}, {n};", f"\t@{pr} bra {done};", f"\tadd.u32 {t}, {t}, {8*UU};"]
    L += loads(1, t, base, n, sv, UU) + comp(0)
    L += [f"\tsetp.ge.u32 {pr}, {t}, {n};", f"\t@{pr} bra {done};", f"\tadd.u32 {t}, {t}, {8*UU};"]
    L += loads(0, t, base, n, sv, UU) + comp(1)
    L += [f"\tbra.uni {tag};", ""]
    return L
s0 = k.index("SLOOP:\n"); s1 = k.index("SDONE:\n")
k = k[:s0] + "\n".join(loop("SLOOP", "%r13", "%rd2", "%r3", False, score, "SDONE", "%p1", US)) + k[s1:]
v0 = k.index("VLOOP:\n"); v1 = k.index("VDONE:\n")
k = k[:v0] + "\n".join(loop("VLOOP", "%r25", "%rd3", "%r3", True, vacc, "VDONE", "%p5", UV)) + k[v1:]
src = src[:a] + k + src[e:]
open(P, "w").write(src)
