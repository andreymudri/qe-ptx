#!/usr/bin/env python3
"""Unroll argmax_step's scan in src/kernels.ptx (in place; asserts on the one-load-per-iteration form, so run it once,
after tools/gen_attnw.py).

The original loop had each of the 1024 threads load one logit per iteration (148 dependent iterations for the
151,936-entry vocabulary). Now a thread issues U = 16 independent loads (elements i + 1024 k, out-of-range ones read as
-inf), then folds them in increasing index order with the same strict '>' test. A thread still visits its elements in
increasing index order and keeps the first of equal maxima, and the warp/CTA reductions still prefer the lower index on
ties, so the result is the same: the lowest index of the maximum, NaNs never selected, 0x7fffffff if nothing beats
-inf. B = 1 decode: 26 -> 15.5 us (QE_PROFILE); 16-byte loads (2-8 per thread) measured the same."""
import os
P = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "src", "kernels.ptx")
U = 16
src = open(P).read()
a = src.index(".visible .entry argmax_step(")
e = src.index("\n}\n", a)
k = src[a:e]
OLD = """SCAN:
	setp.ge.u32 %p1, %r6, %r1;
	@%p1 bra SCAND;
	mul.wide.u32 %rd5, %r6, 4;
	add.u64 %rd5, %rd1, %rd5;
	ld.global.f32 %f2, [%rd5];
	setp.gt.f32 %p2, %f2, %f1;
	selp.f32 %f1, %f2, %f1, %p2;
	selp.b32 %r5, %r6, %r5, %p2;
	add.u32 %r6, %r6, 1024;
	bra.uni SCAN;
"""
assert k.count(OLD) == 1, "argmax_step is not in its one-load-per-iteration form"
NEW = ["SCAN:", "\tsetp.ge.u32 %p1, %r6, %r1;", "\t@%p1 bra SCAND;", "\tmul.wide.u32 %rd5, %r6, 4;", "\tadd.u64 %rd5, %rd1, %rd5;"]
for j in range(U):
    NEW += [f"\tadd.u32 %ra, %r6, {1024*j};", "\tsetp.lt.u32 %pa, %ra, %r1;", f"\tmov.f32 %fa{j}, 0fFF800000;",
            f"\t@%pa ld.global.f32 %fa{j}, [%rd5+{4096*j}];"]
for j in range(U):
    NEW += [f"\tsetp.gt.f32 %p2, %fa{j}, %f1;", f"\tselp.f32 %f1, %fa{j}, %f1, %p2;", f"\tadd.u32 %ra, %r6, {1024*j};",
            "\tselp.b32 %r5, %ra, %r5, %p2;"]
NEW += [f"\tadd.u32 %r6, %r6, {1024*U};", "\tbra.uni SCAN;", ""]
k = k.replace(OLD, "\n".join(NEW))
DECL = "\t.shared .align 4 .u32 si[32];\n"
assert k.count(DECL) == 1
k = k.replace(DECL, DECL + f"\t.reg .f32 %fa<{U}>;\n\t.reg .b32 %ra;\n\t.reg .pred %pa;\n")
open(P, "w").write(src[:a] + k + src[e:])
