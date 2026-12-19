#!/usr/bin/env python3
"""Generate sample_step in src/kernels.ptx (replaces the kernel and its header comment in place; run after any edit here).

sample_step is argmax_step with sampling (--temp T, --top-k K, --top-p Q, --min-p P, --seed S), one
CTA of 1,024 threads per row:
  1. the row's max logit m (max.f32 skips NaNs), U loads in flight per thread;
  2. one pass over every token: the min-p survivors (logit / T >= m / T + ln P) go to a shared list (logit, index;
     up to CAP, else the later passes read the row again), and with top-p the total mass Z = sum of exp((l - m) / T)
     in 32.32 fixed point (integer atomics: the same sum in any order);
  3. top-k / top-p: the shortest prefix of the logits in descending order holding K tokens or Q x Z of the mass,
     found exactly by a 4-level radix select on order-preserving keys (8-bit digits from the top, per-digit counts and
     masses) over the survivors. Every cut keeps a prefix, so counting only the survivors gives the same cut; tokens
     at the cut's key (ties) all stay;
  4. Gumbel-max over the kept tokens: argmax of logit / T + g, g = -ln(-ln u), u = (h + 0.5) / 2^23 from a 23-bit
     hash h of (seed, KV slot, position, token); -ln u >= 2^-24 so g stays finite. Equal scores go to the lower token
     index, in a thread as in the reductions, so the list's (atomic) order does not matter.
The noise depends on the slot and position only, not on the row or the step shape: speculative, batched and plain
steps sample the same tokens, and a speculative token is kept only where it equals the sample (the target
distribution). The epilogue (hist[pos + 1], pos, prompt forcing) is argmax_step's."""
import os
P = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "src", "kernels.ptx")
U, CAP = 8, 4096

def fmix(r, t):   # murmur3 fmix32 of %r in place, %t scratch
    return f"""	shr.u32 {t}, {r}, 16;
	xor.b32 {r}, {r}, {t};
	mul.lo.u32 {r}, {r}, 0x85ebca6b;
	shr.u32 {t}, {r}, 13;
	xor.b32 {r}, {r}, {t};
	mul.lo.u32 {r}, {r}, 0xc2b2ae35;
	shr.u32 {t}, {r}, 16;
	xor.b32 {r}, {r}, {t};
"""

def key(dst, src_f):   # order-preserving key of a float: negative -> ~bits, else bits | 0x80000000 (-0 as +0: one weight)
    return f"""	mov.b32 {dst}, {src_f};
	setp.eq.u32 %pk, {dst}, 0x80000000;
	selp.b32 {dst}, 0, {dst}, %pk;
	setp.lt.s32 %pk, {dst}, 0;
	not.b32 %rk0, {dst};
	or.b32 %rk1, {dst}, 0x80000000;
	selp.b32 {dst}, %rk0, %rk1, %pk;
"""

def weight(dst_u64, s_f):   # exp(s - m / T) in 32.32 fixed point (s = logit / T)
    return f"""	sub.f32 %fw, {s_f}, %f23;
	mul.f32 %fw, %fw, 0f3FB8AA3B;
	ex2.approx.f32 %fw, %fw;
	mul.f32 %fw, %fw, 0f4F800000;
	cvt.rzi.u64.f32 {dst_u64}, %fw;
"""

def shaddr(dst, arr, idx, sh):
    return f"""	mov.u32 {dst}, {arr};
	shl.b32 %rk0, {idx}, {sh};
	add.u32 {dst}, {dst}, %rk0;
"""

def elements(tag, body):
    """Loop over the survivors: the shared list, or (overflow) every token again with the min-p test. In the body,
    %fl = logit, %fs = logit / T, %ri = token index; branch to {tag}N to skip an element."""
    return f"""	mov.u32 %r50, %r2;
{tag}L:
	setp.ge.u32 %p1, %r50, %r42;
	@%p1 bra {tag}D;
	@%p14 bra {tag}G;
{shaddr('%r51', 'lf', '%r50', 2)}	ld.shared.f32 %fl, [%r51];
{shaddr('%r51', 'li', '%r50', 2)}	ld.shared.u32 %ri, [%r51];
	mul.f32 %fs, %fl, %f20;
	bra.uni {tag}B;
{tag}G:
	mul.wide.u32 %rd5, %r50, 4;
	add.u64 %rd5, %rd1, %rd5;
	ld.global.f32 %fl, [%rd5];
	mov.u32 %ri, %r50;
	mul.f32 %fs, %fl, %f20;
	setp.ge.f32 %p2, %fs, %f4;
	@!%p2 bra {tag}N;
{tag}B:
{body}{tag}N:
	add.u32 %r50, %r50, 1024;
	bra.uni {tag}L;
{tag}D:
"""

def unrolled_scan(tag, per):   # every token, U loads in flight; per(j) processes %fa{j} (index %r6 + 1024 j, valid if %pa{j})
    s = f"""	mov.u32 %r6, %r2;
{tag}L:
	setp.ge.u32 %p1, %r6, %r1;
	@%p1 bra {tag}D;
	mul.wide.u32 %rd5, %r6, 4;
	add.u64 %rd5, %rd1, %rd5;
"""
    for j in range(U):
        s += f"""	add.u32 %ra, %r6, {1024 * j};
	setp.lt.u32 %pa{j}, %ra, %r1;
	mov.f32 %fa{j}, 0fFF800000;
	@%pa{j} ld.global.f32 %fa{j}, [%rd5+{4096 * j}];
"""
    for j in range(U):
        s += per(j)
    s += f"""	add.u32 %r6, %r6, {1024 * U};
	bra.uni {tag}L;
{tag}D:
"""
    return s

def collect(j):
    return f"""	@!%pa{j} bra CN{j};
	mul.f32 %fs, %fa{j}, %f20;
	@!%p12 bra CZ{j};
{weight('%rd11', '%fs')}	add.u64 %rd10, %rd10, %rd11;
CZ{j}:
	setp.ge.f32 %p2, %fs, %f4;              // min-p survivor (false for NaN)
	@!%p2 bra CN{j};
	atom.shared.add.u32 %r52, [c_n], 1;
	setp.ge.u32 %p3, %r52, {CAP};
	@%p3 bra CN{j};
{shaddr('%r51', 'lf', '%r52', 2)}	st.shared.f32 [%r51], %fa{j};
	add.u32 %r53, %r6, {1024 * j};
{shaddr('%r51', 'li', '%r52', 2)}	st.shared.u32 [%r51], %r53;
CN{j}:
"""

HIST = key('%r9', '%fl') + f"""	and.b32 %r10, %r9, %r47;
	setp.ne.u32 %p2, %r10, %r46;
	@%p2 bra HN;
	shr.u32 %r10, %r9, %r43;
	and.b32 %r10, %r10, 255;
{weight('%rd11', '%fs')}{shaddr('%r51', 'cnt', '%r10', 2)}	atom.shared.add.u32 %r52, [%r51], 1;
{shaddr('%r51', 'mss', '%r10', 3)}	atom.shared.add.u64 %rd12, [%r51], %rd11;
"""

FINAL = key('%r9', '%fl') + f"""	setp.lt.u32 %p2, %r9, %r20;             // below the top-k / top-p cut
	@%p2 bra FN;
	mul.lo.u32 %r24, %ri, 0x9E3779B1;
	xor.b32 %r24, %r24, %r31;
{fmix('%r24', '%r25')}	shr.u32 %r24, %r24, 9;
	cvt.rn.f32.u32 %f6, %r24;
	fma.rn.f32 %f6, %f6, 0f34000000, 0f33800000;   // (h + 0.5) / 2^23, exact: 2^-24 .. 1 - 2^-24
	lg2.approx.f32 %f7, %f6;
	mul.f32 %f7, %f7, 0fBF317218;           // -ln u
	max.f32 %f7, %f7, 0f33800000;           // >= 2^-24: g finite
	lg2.approx.f32 %f8, %f7;
	mul.f32 %f8, %f8, 0fBF317218;           // g = -ln(-ln u)
	add.f32 %f5, %fs, %f8;
	setp.gt.f32 %p3, %f5, %f1;
	setp.eq.f32 %p4, %f5, %f1;
	setp.lt.u32 %p5, %ri, %r5;
	and.pred %p4, %p4, %p5;
	or.pred %p3, %p3, %p4;
	selp.f32 %f1, %f5, %f1, %p3;
	selp.b32 %r5, %ri, %r5, %p3;
"""

def reduce_pair(tag):
    return f"""	mov.u32 %r20b, 16;
{tag}:
	shfl.sync.bfly.b32 %f3, %f1, %r20b, 31, -1;
	shfl.sync.bfly.b32 %r7, %r5, %r20b, 31, -1;
	setp.gt.f32 %p3, %f3, %f1;
	setp.eq.f32 %p4, %f3, %f1;
	setp.lt.u32 %p5, %r7, %r5;
	and.pred %p4, %p4, %p5;
	or.pred %p3, %p3, %p4;
	selp.f32 %f1, %f3, %f1, %p3;
	selp.b32 %r5, %r7, %r5, %p3;
	shr.u32 %r20b, %r20b, 1;
	setp.ne.u32 %p6, %r20b, 0;
	@%p6 bra {tag};
"""

def max_reduce(tag):
    return f"""	mov.u32 %r20b, 16;
{tag}:
	shfl.sync.bfly.b32 %f3, %f1, %r20b, 31, -1;
	max.f32 %f1, %f1, %f3;
	shr.u32 %r20b, %r20b, 1;
	setp.ne.u32 %p6, %r20b, 0;
	@%p6 bra {tag};
"""

doc = "\n".join("// " + l if l else "//" for l in __doc__.split("\n\n", 1)[1].split("\n")).replace("// sample_step is", "// sample_step (tools/gen_sample.py) is")
K = f"""{doc}
.visible .entry sample_step(
	.param .u64 p_logits, .param .u32 p_n, .param .u64 p_state, .param .u64 p_prompt, .param .u64 p_hist,
	.param .u32 p_ctx, .param .f32 p_invt, .param .f32 p_lminp, .param .u32 p_seed, .param .u32 p_topk, .param .f32 p_topp)
{{
	.reg .pred %p<16>;
	.reg .pred %pa<{U}>;
	.reg .pred %pk;
	.reg .b32  %r<64>;
	.reg .b32  %r20b, %ra, %ri, %rk0, %rk1;
	.reg .f32  %f<32>;
	.reg .f32  %fa<{U}>;
	.reg .f32  %fl, %fs, %fw;
	.reg .b64  %rd<24>;
	.reg .f64  %x<2>;
	.shared .align 4 .f32 sm[32];
	.shared .align 4 .f32 sv[32];
	.shared .align 4 .u32 si[32];
	.shared .align 8 .u64 mss[256];
	.shared .align 4 .u32 cnt[256];
	.shared .align 4 .f32 lf[{CAP}];
	.shared .align 4 .u32 li[{CAP}];
	.shared .align 8 .u64 c_z, c_trem;
	.shared .align 4 .u32 c_n, c_krem, c_prefix, c_mask, c_nocut;
	ld.param.u64 %rd1, [p_logits];
	ld.param.u32 %r1, [p_n];
	ld.param.u64 %rd2, [p_state];
	ld.param.u64 %rd3, [p_prompt];
	ld.param.u64 %rd4, [p_hist];
	ld.param.u32 %r21, [p_ctx];
	ld.param.f32 %f20, [p_invt];
	ld.param.f32 %f21, [p_lminp];
	ld.param.u32 %r30, [p_seed];
	ld.param.u32 %r40, [p_topk];
	ld.param.f32 %f22, [p_topp];
	mov.u32 %r22, %ctaid.x;                 // row
	mul.wide.u32 %rd9, %r22, %r1;
	shl.b64 %rd9, %rd9, 2;
	add.u64 %rd1, %rd1, %rd9;
	mul.wide.u32 %rd9, %r22, 16;
	add.u64 %rd2, %rd2, %rd9;
	mul.wide.u32 %rd9, %r22, %r21;
	shl.b64 %rd9, %rd9, 2;
	add.u64 %rd3, %rd3, %rd9;
	add.u64 %rd4, %rd4, %rd9;
	mov.u32 %r2, %tid.x;
	shr.u32 %r3, %r2, 5;
	and.b32 %r4, %r2, 31;
	setp.ne.u32 %p7, %r4, 0;                // not a warp's lane 0
	setp.ne.u32 %p10, %r2, 0;               // not thread 0
	setp.ne.u32 %p11, %r40, 0;              // top-k on
	setp.lt.f32 %p12, %f22, 0f3F800000;     // top-p on
	or.pred %p13, %p11, %p12;
	@%p10 bra INIT;
	mov.u32 %r10, 0;
	st.shared.u32 [c_n], %r10;
	st.shared.u32 [c_prefix], %r10;
	st.shared.u32 [c_mask], %r10;
	st.shared.u32 [c_nocut], %r10;
	selp.b32 %r10, %r40, 0xffffffff, %p11;
	st.shared.u32 [c_krem], %r10;
	mov.u64 %rd10, 0;
	st.shared.u64 [c_z], %rd10;
	mov.u64 %rd10, 0xffffffffffffffff;
	st.shared.u64 [c_trem], %rd10;
INIT:
	// 1. max
	mov.f32 %f1, 0fFF800000;
{unrolled_scan('MX', lambda j: f"	max.f32 %f1, %f1, %fa{j};" + chr(10))}{max_reduce('MR1')}	mov.u32 %r8, sm;
	shl.b32 %r10, %r3, 2;
	add.u32 %r11, %r8, %r10;
	@!%p7 st.shared.f32 [%r11], %f1;
	bar.sync 0;
	shl.b32 %r13, %r4, 2;
	add.u32 %r14, %r8, %r13;
	ld.shared.f32 %f1, [%r14];
{max_reduce('MR2')}	mul.f32 %f23, %f1, %f20;                // m / T
	add.f32 %f4, %f23, %f21;                // min-p threshold on logit / T
	// 2. survivors to the list; the total mass (top-p)
	mov.u64 %rd10, 0;
{unrolled_scan('CL', collect)}	@%p12 atom.shared.add.u64 %rd12, [c_z], %rd10;
	bar.sync 0;
	ld.shared.u32 %r41, [c_n];
	setp.gt.u32 %p14, %r41, {CAP};          // overflow: the passes below read the row again
	selp.b32 %r42, %r1, %r41, %p14;
	// 3. top-k / top-p cut (key; 0 keeps all)
	mov.u32 %r20, 0;
	@!%p13 bra SELD;
	mov.u32 %r43, 24;                       // digit shift
SLEV:
	setp.lt.u32 %p8, %r2, 256;
	@!%p8 bra SZD;
	mov.u32 %r10, 0;
{shaddr('%r51', 'cnt', '%r2', 2)}	st.shared.u32 [%r51], %r10;
	mov.u64 %rd11, 0;
{shaddr('%r51', 'mss', '%r2', 3)}	st.shared.u64 [%r51], %rd11;
SZD:
	bar.sync 0;
	ld.shared.u32 %r46, [c_prefix];
	ld.shared.u32 %r47, [c_mask];
{elements('H', HIST)}	bar.sync 0;
	@%p10 bra SSCD;                         // thread 0 picks the digit
	setp.ne.u32 %p8, %r43, 24;
	@%p8 bra STZ;
	@!%p12 bra STZ;
	ld.shared.u64 %rd13, [c_z];             // level 0 with top-p: target mass = Q x Z
	cvt.rn.f64.u64 %x0, %rd13;
	cvt.f64.f32 %x1, %f22;
	mul.rn.f64 %x0, %x0, %x1;
	cvt.rpi.u64.f64 %rd13, %x0;
	max.u64 %rd13, %rd13, 1;
	st.shared.u64 [c_trem], %rd13;
STZ:
	ld.shared.u32 %r55, [c_krem];
	ld.shared.u64 %rd14, [c_trem];
	mov.u32 %r56, 0;
	mov.u64 %rd15, 0;
	mov.u32 %r54, 255;
SSL:                                        // digits from the top: the first where the count or the mass is reached
{shaddr('%r51', 'cnt', '%r54', 2)}	ld.shared.u32 %r57, [%r51];
{shaddr('%r51', 'mss', '%r54', 3)}	ld.shared.u64 %rd16, [%r51];
	add.u32 %r58, %r56, %r57;
	add.u64 %rd17, %rd15, %rd16;
	setp.ge.u32 %p8, %r58, %r55;
	setp.ge.u64 %p9, %rd17, %rd14;
	or.pred %p8, %p8, %p9;
	@%p8 bra SSF;
	mov.u32 %r56, %r58;
	mov.u64 %rd15, %rd17;
	setp.eq.u32 %p9, %r54, 0;
	@%p9 bra SNC;
	sub.u32 %r54, %r54, 1;
	bra.uni SSL;
SNC:
	mov.u32 %r10, 1;
	st.shared.u32 [c_nocut], %r10;          // neither reached: no cut
	bra.uni SSCD;
SSF:
	sub.u32 %r55, %r55, %r56;
	st.shared.u32 [c_krem], %r55;
	sub.u64 %rd14, %rd14, %rd15;
	st.shared.u64 [c_trem], %rd14;
	shl.b32 %r10, %r54, %r43;
	or.b32 %r46, %r46, %r10;
	st.shared.u32 [c_prefix], %r46;
	mov.u32 %r10, 255;
	shl.b32 %r10, %r10, %r43;
	or.b32 %r47, %r47, %r10;
	st.shared.u32 [c_mask], %r47;
SSCD:
	bar.sync 0;
	ld.shared.u32 %r10, [c_nocut];
	setp.ne.u32 %p8, %r10, 0;
	@%p8 bra SELD;
	setp.eq.u32 %p8, %r43, 0;
	@%p8 bra SFIN;
	sub.u32 %r43, %r43, 8;
	bra.uni SLEV;
SFIN:
	ld.shared.u32 %r20, [c_prefix];
SELD:
	// 4. Gumbel-max over the kept tokens; the row's key fmix32(seed ^ fmix32(slot * 0x27d4eb2f + pos + 1))
	ld.global.u32 %r16, [%rd2+4];           // pos (the token sampled is for pos + 1)
	ld.global.u32 %r17, [%rd2+8];           // cache slot
	add.u32 %r23, %r16, 1;
	mad.lo.u32 %r24, %r17, 0x27d4eb2f, %r23;
{fmix('%r24', '%r25')}	xor.b32 %r24, %r24, %r30;
{fmix('%r24', '%r25')}	mov.u32 %r31, %r24;
	mov.f32 %f1, 0fFF800000;
	mov.u32 %r5, 0x7fffffff;
{elements('F', FINAL)}{reduce_pair('WRED')}	mov.u32 %r8, sv;
	mov.u32 %r9, si;
	add.u32 %r11, %r8, %r10x;
	add.u32 %r12, %r9, %r10x;
	@!%p7 st.shared.f32 [%r11], %f1;
	@!%p7 st.shared.u32 [%r12], %r5;
	bar.sync 0;
	setp.ne.u32 %p1, %r3, 0;
	@%p1 bra EXIT;
	add.u32 %r14, %r8, %r13;
	add.u32 %r15, %r9, %r13;
	ld.shared.f32 %f1, [%r14];
	ld.shared.u32 %r5, [%r15];
{reduce_pair('WRED2')}	@%p7 bra EXIT;
	ld.global.u32 %r17, [%rd2+12];          // n_prompt
	mul.wide.u32 %rd6, %r23, 4;
	add.u64 %rd7, %rd4, %rd6;
	st.global.u32 [%rd7], %r5;              // hist[pos+1] = sample
	st.global.u32 [%rd2+4], %r23;           // pos
	setp.lt.u32 %p2, %r23, %r17;
	@!%p2 bra USENEXT;
	add.u64 %rd8, %rd3, %rd6;
	ld.global.u32 %r5, [%rd8];
USENEXT:
	st.global.u32 [%rd2], %r5;
EXIT:
	ret;
}}
"""
# %r10 is reused as scratch above; the warp slot offset (warp * 4) is recomputed for the final reduction
K = K.replace("	add.u32 %r11, %r8, %r10x;\n	add.u32 %r12, %r9, %r10x;\n",
              "	shl.b32 %r10, %r3, 2;\n	add.u32 %r11, %r8, %r10;\n	add.u32 %r12, %r9, %r10;\n")
src = open(P).read()
a = src.index("// sample_step")
e = src.index("\n}\n", src.index(".visible .entry sample_step(")) + 3
open(P, "w").write(src[:a] + K + src[e:])
print(f"sample_step: U = {U}, CAP = {CAP}")
