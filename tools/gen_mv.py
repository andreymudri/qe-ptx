#!/usr/bin/env python3
"""Generate src/kernels_mv.ptx: multi-token dp4a matvecs matvec_{q4k,q6k}_nt{1,2,4,8}, the fused single-token
ffn_gu_q4k (gate/up + silu + q8) and matvec3 (q/k/v in one launch).

Each kernel is the single-token matvec_q4k / matvec_q6k of src/kernels.ptx with the weight work (loads, nibble
masks, scale decoding) done once per block and the per-token work repeated NT times. For every token the float
operations and their order are exactly those of the single-token kernel (same dp4a chains, same mul/fma
sequence, same butterfly reduction), so the results are bit-identical to NT separate matvec calls: prefill and
small-batch decode reproduce single-stream decode exactly.

Params: (w, xq, xd, xs, y, rows, nb, acc, ng). Activations and outputs are token-major: token t of the launch
is t = grp*NT + i, with x at xq + t*nb*256, xd/xs at + t*nb*32 bytes, y at y + t*rows*4.
Each warp computes R rows (ROWS below), sharing every activation load among them.
Grid: (rows/(4R)) * ng CTAs of 128 threads; ctaid.x = rowblock*ng + grp, so the ng CTAs that read the same rows
are adjacent in launch order and share those rows through L2.
"""
import os

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
# rows per warp for each token count, tuned with build/test_gemm (must match QE_MV_ROWS in src/cu.c)
ROWS = {1: int(os.environ.get('MV1_ROWS', '1')), 2: 4, 4: 8, 8: 4}

HEAD = """	.param .u64 p_w, .param .u64 p_xq, .param .u64 p_xd, .param .u64 p_xs, .param .u64 p_y,
	.param .u32 p_rows, .param .u32 p_nb, .param .u32 p_acc, .param .u32 p_ng)"""


def prologue(nt):
    """Common entry: row, group, token-0 activation pointers and per-token strides."""
    return f"""	ld.param.u64 %rd1, [p_w];
	ld.param.u64 %rd2, [p_xq];
	ld.param.u64 %rd3, [p_xd];
	ld.param.u64 %rd4, [p_xs];
	ld.param.u64 %rd5, [p_y];
	ld.param.u32 %r1, [p_rows];
	ld.param.u32 %r2, [p_nb];
	ld.param.u32 %r3, [p_acc];
	ld.param.u32 %r90, [p_ng];
	mov.u32 %r4, %tid.x;
	shr.u32 %r5, %r4, 5;                    // warp
	and.b32 %r6, %r4, 31;                   // lane
	mov.u32 %r7, %ctaid.x;
	div.u32 %r91, %r7, %r90;                // row block
	rem.u32 %r92, %r7, %r90;                // token group
	shl.b32 %r8, %r91, 2;
	add.u32 %r8, %r8, %r5;                  // row
	setp.ge.u32 %p1, %r8, %r1;
	@%p1 bra EXIT;
	// per-token strides (bytes): x = nb*256, xd/xs = nb*32, y = rows*4
	mul.wide.u32 %rd40, %r2, 256;
	mul.wide.u32 %rd41, %r2, 32;
	mul.wide.u32 %rd42, %r1, 4;
	// move the activation / output pointers to token grp*NT
	mul.lo.u32 %r93, %r92, {nt};
	cvt.u64.u32 %rd43, %r93;
	mul.lo.u64 %rd44, %rd43, %rd40;
	add.u64 %rd2, %rd2, %rd44;
	mul.lo.u64 %rd44, %rd43, %rd41;
	add.u64 %rd3, %rd3, %rd44;
	add.u64 %rd4, %rd4, %rd44;
	mul.lo.u64 %rd44, %rd43, %rd42;
	add.u64 %rd5, %rd5, %rd44;
"""


def row_setup(R):
    """row r of this warp: (rowblock*4 + warp)*R + r. %r8 = first row of the warp."""
    return f"""	mul.lo.u32 %r8, %r91, 4;
	add.u32 %r8, %r8, %r5;
	mul.lo.u32 %r8, %r8, {R};               // first row of this warp
	setp.ge.u32 %p1, %r8, %r1;
	@%p1 bra EXIT;
"""


def gen_q4k(nt, R):
    name = f"matvec_q4k_nt{nt}"
    s = f"// {name}: matvec_q4k for {nt} tokens x {R} rows per warp (see header)\n.visible .entry {name}(\n{HEAD}\n{{\n"
    s += f"""	.reg .pred %p<8>;
	.reg .b32  %r<100>;
	.reg .b32  %w<{8 * R}>;
	.reg .f32  %f<40>;
	.reg .f32  %s<{6 * R}>;
	.reg .f32  %a<{nt * R}>;
	.reg .b64  %rd<48>;
	.reg .b64  %rb<{R}>;
	.reg .b16  %h<2>;
"""
    s += prologue(nt).replace("""	shl.b32 %r8, %r91, 2;
	add.u32 %r8, %r8, %r5;                  // row
	setp.ge.u32 %p1, %r8, %r1;
	@%p1 bra EXIT;
""", row_setup(R))
    s += """	shr.u32 %r9, %r6, 3;                    // g
	and.b32 %r10, %r6, 7;                   // t8
	shr.u32 %r11, %r10, 1;                  // j
	and.b32 %r12, %r10, 1;                  // half
	and.b32 %r13, %r11, 1;
	shl.b32 %r13, %r13, 4;
	add.u32 %r14, %r13, 8;
	setp.ge.u32 %p2, %r11, 2;
	shl.b32 %r16, %r10, 4;
	add.u32 %r16, %r16, 16;
	cvt.u64.u32 %rd7, %r16;                 // qs slice offset
	shl.b32 %r17, %r11, 6;
	shl.b32 %r18, %r12, 4;
	add.u32 %r17, %r17, %r18;               // x offset in block
	shl.b32 %r19, %r11, 1;                  // xd index in block (2j)
	setp.eq.u32 %p3, %r12, 0;
	selp.f32 %f30, 0f3F800000, 0f00000000, %p3;
	mul.lo.u32 %r15, %r8, %r2;
	mul.wide.u32 %rd6, %r15, 144;
	add.u64 %rd6, %rd1, %rd6;               // row 0 base
	mul.wide.u32 %rd45, %r2, 144;           // row stride
"""
    for r in range(R):
        s += f"\t{'mov.u64 %rb0, %rd6' if r == 0 else f'add.u64 %rb{r}, %rb{r-1}, %rd45'};\n"
    for i in range(nt * R):
        s += f"\tmov.f32 %a{i}, 0f00000000;\n"
    s += """	mov.u32 %r20, %r9;
LOOP:
	setp.ge.u32 %p4, %r20, %r2;
	@%p4 bra REDUCE;
	mul.wide.u32 %rd8, %r20, 144;
"""
    for r in range(R):
        W = [f"%w{8 * r + k}" for k in range(8)]
        S = [f"%s{6 * r + k}" for k in range(6)]   # sc0, sc1, m0, m1 (as float), d, -dmin
        s += f"""	// row {r}: weights of this block
	add.u64 %rd9, %rb{r}, %rd8;
	ld.global.nc.v4.u32 {{%r21, %r22, %r23, %r24}}, [%rd9];
	add.u64 %rd9, %rd9, %rd7;
	ld.global.nc.v4.u32 {{%r25, %r26, %r27, %r28}}, [%rd9];
	and.b32 {W[0]}, %r25, 0x0F0F0F0F;
	and.b32 {W[1]}, %r26, 0x0F0F0F0F;
	and.b32 {W[2]}, %r27, 0x0F0F0F0F;
	and.b32 {W[3]}, %r28, 0x0F0F0F0F;
	shr.u32 {W[4]}, %r25, 4;
	shr.u32 {W[5]}, %r26, 4;
	shr.u32 {W[6]}, %r27, 4;
	shr.u32 {W[7]}, %r28, 4;
	and.b32 {W[4]}, {W[4]}, 0x0F0F0F0F;
	and.b32 {W[5]}, {W[5]}, 0x0F0F0F0F;
	and.b32 {W[6]}, {W[6]}, 0x0F0F0F0F;
	and.b32 {W[7]}, {W[7]}, 0x0F0F0F0F;
	bfe.u32 %r44, %r22, %r13, 8;
	bfe.u32 %r45, %r22, %r14, 8;
	bfe.u32 %r46, %r23, %r13, 8;
	bfe.u32 %r47, %r23, %r14, 8;
	bfe.u32 %r48, %r24, %r13, 8;
	bfe.u32 %r49, %r24, %r14, 8;
	and.b32 %r50, %r44, 63;
	and.b32 %r51, %r45, 63;
	and.b32 %r52, %r46, 63;
	and.b32 %r53, %r47, 63;
	and.b32 %r54, %r48, 15;
	shr.u32 %r55, %r44, 6;
	shl.b32 %r55, %r55, 4;
	or.b32 %r54, %r54, %r55;
	and.b32 %r56, %r49, 15;
	shr.u32 %r57, %r45, 6;
	shl.b32 %r57, %r57, 4;
	or.b32 %r56, %r56, %r57;
	shr.u32 %r58, %r48, 4;
	shr.u32 %r59, %r46, 6;
	shl.b32 %r59, %r59, 4;
	or.b32 %r58, %r58, %r59;
	shr.u32 %r60, %r49, 4;
	shr.u32 %r61, %r47, 6;
	shl.b32 %r61, %r61, 4;
	or.b32 %r60, %r60, %r61;
	selp.b32 %r50, %r54, %r50, %p2;
	selp.b32 %r51, %r56, %r51, %p2;
	selp.b32 %r52, %r58, %r52, %p2;
	selp.b32 %r53, %r60, %r53, %p2;
	cvt.rn.f32.u32 {S[0]}, %r50;
	cvt.rn.f32.u32 {S[1]}, %r51;
	cvt.rn.f32.u32 {S[2]}, %r52;
	cvt.rn.f32.u32 {S[3]}, %r53;
	mov.b32 {{%h0, %h1}}, %r21;
	cvt.f32.f16 {S[4]}, %h0;
	cvt.f32.f16 %f3, %h1;
	neg.f32 {S[5]}, %f3;
"""
    s += """	// token-0 activation addresses for this block
	shl.b32 %r29, %r20, 8;
	add.u32 %r29, %r29, %r17;
	cvt.u64.u32 %rd10, %r29;
	add.u64 %rd10, %rd2, %rd10;
	shl.b32 %r62, %r20, 3;
	add.u32 %r62, %r62, %r19;
	mul.wide.u32 %rd11, %r62, 4;
	add.u64 %rd12, %rd3, %rd11;
	add.u64 %rd13, %rd4, %rd11;
"""
    for t in range(nt):
        if t:
            s += "\tadd.u64 %rd10, %rd10, %rd40;\n\tadd.u64 %rd12, %rd12, %rd41;\n\tadd.u64 %rd13, %rd13, %rd41;\n"
        s += f"""	// token {t}
	ld.global.nc.v4.u32 {{%r30, %r31, %r32, %r33}}, [%rd10];
	ld.global.nc.v4.u32 {{%r34, %r35, %r36, %r37}}, [%rd10+32];
	ld.global.nc.v2.f32 {{%f4, %f5}}, [%rd12];
	ld.global.nc.v2.f32 {{%f6, %f7}}, [%rd13];
"""
        for r in range(R):
            W = [f"%w{8 * r + k}" for k in range(8)]
            S = [f"%s{6 * r + k}" for k in range(6)]
            a = f"%a{t * R + r}"
            s += f"""	dp4a.u32.s32 %r42, {W[0]}, %r30, 0;
	dp4a.u32.s32 %r42, {W[1]}, %r31, %r42;
	dp4a.u32.s32 %r42, {W[2]}, %r32, %r42;
	dp4a.u32.s32 %r42, {W[3]}, %r33, %r42;
	dp4a.u32.s32 %r43, {W[4]}, %r34, 0;
	dp4a.u32.s32 %r43, {W[5]}, %r35, %r43;
	dp4a.u32.s32 %r43, {W[6]}, %r36, %r43;
	dp4a.u32.s32 %r43, {W[7]}, %r37, %r43;
	cvt.rn.f32.s32 %f12, %r42;
	cvt.rn.f32.s32 %f13, %r43;
	mul.f32 %f14, {S[0]}, %f4;
	mul.f32 %f14, %f14, %f12;
	mul.f32 %f15, {S[1]}, %f5;
	fma.rn.f32 %f14, %f15, %f13, %f14;
	mul.f32 %f16, {S[2]}, %f6;
	fma.rn.f32 %f16, {S[3]}, %f7, %f16;
	mul.f32 %f16, %f16, %f30;
	fma.rn.f32 {a}, {S[4]}, %f14, {a};
	fma.rn.f32 {a}, {S[5]}, %f16, {a};
"""
    s += "\tadd.u32 %r20, %r20, 4;\n\tbra.uni LOOP;\n"
    s += epilogue(nt, R, "%rd14")
    return s


def gen_q6k(nt, R):
    name = f"matvec_q6k_nt{nt}"
    s = f"// {name}: matvec_q6k (SoA weights) for {nt} tokens x {R} rows per warp (see header)\n.visible .entry {name}(\n{HEAD}\n{{\n"
    s += f"""	.reg .pred %p<8>;
	.reg .b32  %r<100>;
	.reg .b32  %q<{8 * R}>;
	.reg .f32  %f<40>;
	.reg .f32  %s<{5 * R}>;
	.reg .f32  %a<{nt * R}>;
	.reg .b64  %rd<48>;
	.reg .b16  %h<2>;
"""
    s += prologue(nt).replace("""	shl.b32 %r8, %r91, 2;
	add.u32 %r8, %r8, %r5;                  // row
	setp.ge.u32 %p1, %r8, %r1;
	@%p1 bra EXIT;
""", row_setup(R))
    s += """	mul.lo.u32 %r9, %r1, %r2;
	mul.wide.u32 %rd6, %r9, 128;
	add.u64 %rd7, %rd1, %rd6;               // qh base
	mul.wide.u32 %rd8, %r9, 64;
	add.u64 %rd9, %rd7, %rd8;               // sc base
	mul.wide.u32 %rd10, %r9, 16;
	add.u64 %rd11, %rd9, %rd10;             // d base
	shr.u32 %r10, %r6, 3;
	and.b32 %r11, %r6, 7;
	shr.u32 %r12, %r11, 2;
	and.b32 %r13, %r11, 3;
	shr.u32 %r14, %r13, 1;
	shl.b32 %r15, %r14, 3;
	add.u32 %r16, %r15, 16;
	setp.ne.u32 %p2, %r12, 0;
	shl.b32 %r17, %r12, 6;
	shl.b32 %r18, %r13, 3;
	add.u32 %r19, %r17, %r18;
	shl.b32 %r20, %r12, 5;
	add.u32 %r21, %r20, %r18;
	shl.b32 %r22, %r12, 7;
	add.u32 %r23, %r22, %r18;
	shl.b32 %r24, %r12, 2;
	mul.lo.u32 %r25, %r8, %r2;              // first block of row 0
"""
    for i in range(nt * R):
        s += f"\tmov.f32 %a{i}, 0f00000000;\n"
    s += """	mov.u32 %r26, %r10;
LOOP:
	setp.ge.u32 %p3, %r26, %r2;
	@%p3 bra REDUCE;
"""
    for r in range(R):
        Q = [f"%q{8 * r + k}" for k in range(8)]
        S = [f"%s{5 * r + k}" for k in range(5)]   # 4 scales (float), d
        s += f"""	// row {r}: weights of this block
	add.u32 %r27, %r25, %r26;
	{'' if r == 0 else f'mad.lo.u32 %r27, %r2, {r}, %r27;'}
	mul.wide.u32 %rd12, %r27, 128;
	add.u64 %rd12, %rd1, %rd12;
	cvt.u64.u32 %rd13, %r19;
	add.u64 %rd12, %rd12, %rd13;
	ld.global.nc.v2.u32 {{%r30, %r31}}, [%rd12];
	ld.global.nc.v2.u32 {{%r32, %r33}}, [%rd12+32];
	mul.wide.u32 %rd14, %r27, 64;
	add.u64 %rd14, %rd7, %rd14;
	cvt.u64.u32 %rd15, %r21;
	add.u64 %rd14, %rd14, %rd15;
	ld.global.nc.v2.u32 {{%r34, %r35}}, [%rd14];
	mul.wide.u32 %rd16, %r27, 16;
	add.u64 %rd16, %rd9, %rd16;
	ld.global.nc.v4.u32 {{%r36, %r37, %r38, %r39}}, [%rd16];
	mul.wide.u32 %rd17, %r27, 2;
	add.u64 %rd17, %rd11, %rd17;
	ld.global.nc.b16 %h0, [%rd17];
	cvt.f32.f16 {S[4]}, %h0;
	and.b32 {Q[0]}, %r30, 0x0F0F0F0F;
	and.b32 %r51, %r34, 0x03030303;
	shl.b32 %r51, %r51, 4;
	or.b32 {Q[0]}, {Q[0]}, %r51;
	and.b32 {Q[1]}, %r31, 0x0F0F0F0F;
	and.b32 %r53, %r35, 0x03030303;
	shl.b32 %r53, %r53, 4;
	or.b32 {Q[1]}, {Q[1]}, %r53;
	and.b32 {Q[2]}, %r32, 0x0F0F0F0F;
	and.b32 %r55, %r34, 0x0C0C0C0C;
	shl.b32 %r55, %r55, 2;
	or.b32 {Q[2]}, {Q[2]}, %r55;
	and.b32 {Q[3]}, %r33, 0x0F0F0F0F;
	and.b32 %r57, %r35, 0x0C0C0C0C;
	shl.b32 %r57, %r57, 2;
	or.b32 {Q[3]}, {Q[3]}, %r57;
	shr.u32 {Q[4]}, %r30, 4;
	and.b32 {Q[4]}, {Q[4]}, 0x0F0F0F0F;
	and.b32 %r59, %r34, 0x30303030;
	or.b32 {Q[4]}, {Q[4]}, %r59;
	shr.u32 {Q[5]}, %r31, 4;
	and.b32 {Q[5]}, {Q[5]}, 0x0F0F0F0F;
	and.b32 %r61, %r35, 0x30303030;
	or.b32 {Q[5]}, {Q[5]}, %r61;
	shr.u32 {Q[6]}, %r32, 4;
	and.b32 {Q[6]}, {Q[6]}, 0x0F0F0F0F;
	and.b32 %r63, %r34, 0xC0C0C0C0;
	shr.u32 %r63, %r63, 2;
	or.b32 {Q[6]}, {Q[6]}, %r63;
	shr.u32 {Q[7]}, %r33, 4;
	and.b32 {Q[7]}, {Q[7]}, 0x0F0F0F0F;
	and.b32 %r65, %r35, 0xC0C0C0C0;
	shr.u32 %r65, %r65, 2;
	or.b32 {Q[7]}, {Q[7]}, %r65;
	selp.b32 %r74, %r38, %r36, %p2;
	selp.b32 %r75, %r39, %r37, %p2;
	bfe.s32 %r76, %r74, %r15, 8;
	bfe.s32 %r77, %r74, %r16, 8;
	bfe.s32 %r78, %r75, %r15, 8;
	bfe.s32 %r79, %r75, %r16, 8;
	cvt.rn.f32.s32 {S[0]}, %r76;
	cvt.rn.f32.s32 {S[1]}, %r77;
	cvt.rn.f32.s32 {S[2]}, %r78;
	cvt.rn.f32.s32 {S[3]}, %r79;
"""
    s += """	// token-0 activation addresses for this block
	shl.b32 %r40, %r26, 8;
	add.u32 %r40, %r40, %r23;
	cvt.u64.u32 %rd18, %r40;
	add.u64 %rd18, %rd2, %rd18;
	shl.b32 %r80, %r26, 3;
	add.u32 %r80, %r80, %r24;
	mul.wide.u32 %rd19, %r80, 4;
	add.u64 %rd19, %rd3, %rd19;
"""
    for t in range(nt):
        if t:
            s += "\tadd.u64 %rd18, %rd18, %rd40;\n\tadd.u64 %rd19, %rd19, %rd41;\n"
        s += f"""	// token {t}: x and its per-group sums (32 * sum x), shared by the rows
	ld.global.nc.v2.u32 {{%r41, %r42}}, [%rd18];
	ld.global.nc.v2.u32 {{%r43, %r44}}, [%rd18+32];
	ld.global.nc.v2.u32 {{%r45, %r46}}, [%rd18+64];
	ld.global.nc.v2.u32 {{%r47, %r48}}, [%rd18+96];
	ld.global.nc.v4.f32 {{%f3, %f4, %f5, %f6}}, [%rd19];
	dp4a.s32.s32 %r67, 0x01010101, %r41, 0;
	dp4a.s32.s32 %r67, 0x01010101, %r42, %r67;
	shl.b32 %r67, %r67, 5;
	dp4a.s32.s32 %r69, 0x01010101, %r43, 0;
	dp4a.s32.s32 %r69, 0x01010101, %r44, %r69;
	shl.b32 %r69, %r69, 5;
	dp4a.s32.s32 %r71, 0x01010101, %r45, 0;
	dp4a.s32.s32 %r71, 0x01010101, %r46, %r71;
	shl.b32 %r71, %r71, 5;
	dp4a.s32.s32 %r73, 0x01010101, %r47, 0;
	dp4a.s32.s32 %r73, 0x01010101, %r48, %r73;
	shl.b32 %r73, %r73, 5;
"""
        for r in range(R):
            Q = [f"%q{8 * r + k}" for k in range(8)]
            S = [f"%s{5 * r + k}" for k in range(5)]
            a = f"%a{t * R + r}"
            s += f"""	dp4a.u32.s32 %r66, {Q[0]}, %r41, 0;
	dp4a.u32.s32 %r66, {Q[1]}, %r42, %r66;
	sub.s32 %r66, %r66, %r67;
	dp4a.u32.s32 %r68, {Q[2]}, %r43, 0;
	dp4a.u32.s32 %r68, {Q[3]}, %r44, %r68;
	sub.s32 %r68, %r68, %r69;
	dp4a.u32.s32 %r70, {Q[4]}, %r45, 0;
	dp4a.u32.s32 %r70, {Q[5]}, %r46, %r70;
	sub.s32 %r70, %r70, %r71;
	dp4a.u32.s32 %r72, {Q[6]}, %r47, 0;
	dp4a.u32.s32 %r72, {Q[7]}, %r48, %r72;
	sub.s32 %r72, %r72, %r73;
	cvt.rn.f32.s32 %f11, %r66;
	cvt.rn.f32.s32 %f12, %r68;
	cvt.rn.f32.s32 %f13, %r70;
	cvt.rn.f32.s32 %f14, %r72;
	mul.f32 %f15, {S[0]}, %f3;
	mul.f32 %f15, %f15, %f11;
	mul.f32 %f16, {S[1]}, %f4;
	fma.rn.f32 %f15, %f16, %f12, %f15;
	mul.f32 %f16, {S[2]}, %f5;
	fma.rn.f32 %f15, %f16, %f13, %f15;
	mul.f32 %f16, {S[3]}, %f6;
	fma.rn.f32 %f15, %f16, %f14, %f15;
	fma.rn.f32 {a}, {S[4]}, %f15, {a};
"""
    s += "\tadd.u32 %r26, %r26, 4;\n\tbra.uni LOOP;\n"
    s += epilogue(nt, R, "%rd20")
    return s


def epilogue(nt, R, yaddr_reg):
    """Per (token, row): the single-token butterfly, then lane 0 stores (adds if acc)."""
    s = "REDUCE:\n"
    for i in range(nt * R):
        a = f"%a{i}"
        for k in (16, 8, 4, 2, 1):
            s += f"\tshfl.sync.bfly.b32 %f20, {a}, {k}, 31, -1; add.f32 {a}, {a}, %f20;\n"
    s += f"""	setp.ne.u32 %p5, %r6, 0;
	@%p5 bra EXIT;
	setp.ne.u32 %p6, %r3, 0;
	mul.wide.u32 %rd46, %r8, 4;
	add.u64 %rd46, %rd5, %rd46;             // y of token 0, row 0
"""
    for t in range(nt):
        if t:
            s += "\tadd.u64 %rd46, %rd46, %rd42;\n"
        for r in range(R):
            a = f"%a{t * R + r}"
            s += f"\tadd.u64 {yaddr_reg}, %rd46, {4 * r};\n"
            s += f"\t@%p6 ld.global.f32 %f21, [{yaddr_reg}];\n\t@%p6 add.f32 {a}, {a}, %f21;\n\tst.global.f32 [{yaddr_reg}], {a};\n"
    s += "EXIT:\n\tret;\n}\n"
    return s


def gen_gu(W):
    """ffn_gu_q4k_w<W>: h = silu(gate.x) * (up.x), quantized to q8 blocks of 32, in one kernel (single token).

    A CTA of W warps owns 32 consecutive rows; each warp computes 32/W rows, one after another. For each row
    the warp runs the matvec_q4k_nt1 inner loop with R = 2 where row 0 is the gate row and row 1 the up row
    (they share the activation loads), so both dot products are bit-identical to matvec_q4k. Lane 0 applies
    q8_act's silu * up sequence; after a barrier warp 0 quantizes the 32 values exactly like q8_act.
    Params: (wg, wu, xq, xd, xs, oq, od, os, nb). Grid: rows/32 CTAs of 32*W threads.
    """
    assert W in (1, 2, 4, 8, 16, 32), W
    P = 32 // W
    body = gen_q4k(1, 2)
    lane = body[body.index("\tshr.u32 %r9, %r6, 3;"):body.index("\tmul.lo.u32 %r15, %r8, %r2;")]
    loop = body[body.index("LOOP:\n"):body.index("REDUCE:\n")]
    s = f"""// ffn_gu_q4k_w{W}: fused gate/up matvec + silu * up + q8 quantization, {W} warps x {P} rows (see gen_gu)
.visible .entry ffn_gu_q4k_w{W}(
	.param .u64 p_wg, .param .u64 p_wu, .param .u64 p_xq, .param .u64 p_xd, .param .u64 p_xs,
	.param .u64 p_oq, .param .u64 p_od, .param .u64 p_os, .param .u32 p_nb)
{{
	.reg .pred %p<8>;
	.reg .b32  %r<100>;
	.reg .b32  %w<16>;
	.reg .f32  %f<40>;
	.reg .f32  %s<12>;
	.reg .f32  %a<2>;
	.reg .b64  %rd<48>;
	.reg .b64  %rb<2>;
	.reg .b16  %h<2>;
	.shared .align 4 .f32 hbuf[32];
	ld.param.u64 %rd1, [p_wg];
	ld.param.u64 %rd15, [p_wu];
	ld.param.u64 %rd2, [p_xq];
	ld.param.u64 %rd3, [p_xd];
	ld.param.u64 %rd4, [p_xs];
	ld.param.u64 %rd16, [p_oq];
	ld.param.u64 %rd17, [p_od];
	ld.param.u64 %rd18, [p_os];
	ld.param.u32 %r2, [p_nb];
	mov.u32 %r4, %tid.x;
	shr.u32 %r5, %r4, 5;                    // warp
	and.b32 %r6, %r4, 31;                   // lane
	mov.u32 %r7, %ctaid.x;
{lane}	mul.wide.u32 %rd45, %r2, 144;           // row stride
	mov.u32 %r80, 0;                        // k: row of this warp
OUTER:
	shl.b32 %r81, %r5, {P.bit_length() - 1};
	add.u32 %r81, %r81, %r80;               // row within the CTA
	shl.b32 %r8, %r7, 5;
	add.u32 %r8, %r8, %r81;                 // row
	mul.lo.u32 %r15, %r8, %r2;
	mul.wide.u32 %rd6, %r15, 144;
	add.u64 %rb0, %rd1, %rd6;               // gate row
	add.u64 %rb1, %rd15, %rd6;              // up row
	mov.f32 %a0, 0f00000000;
	mov.f32 %a1, 0f00000000;
	mov.u32 %r20, %r9;
{loop}REDUCE:
"""
    for a in ("%a0", "%a1"):
        for k in (16, 8, 4, 2, 1):
            s += f"\tshfl.sync.bfly.b32 %f20, {a}, {k}, 31, -1; add.f32 {a}, {a}, %f20;\n"
    s += f"""	setp.ne.u32 %p5, %r6, 0;
	@%p5 bra NEXT;
	mul.f32 %f3, %a0, 0fBFB8AA3B;           // q8_act op 1: silu(g) * u
	ex2.approx.ftz.f32 %f3, %f3;
	add.f32 %f3, %f3, 0f3F800000;
	div.rn.f32 %f1, %a0, %f3;
	mul.f32 %f1, %f1, %a1;
	mov.u32 %r82, hbuf;
	shl.b32 %r83, %r81, 2;
	add.u32 %r82, %r82, %r83;
	st.shared.f32 [%r82], %f1;
NEXT:
	add.u32 %r80, %r80, 1;
	setp.lt.u32 %p7, %r80, {P};
	@%p7 bra OUTER;
	bar.sync 0;
	setp.ne.u32 %p5, %r5, 0;
	@%p5 bra EXIT;
	mov.u32 %r82, hbuf;
	shl.b32 %r83, %r6, 2;
	add.u32 %r82, %r82, %r83;
	ld.shared.f32 %f1, [%r82];
	abs.f32 %f7, %f1;                       // q8_act quantization of one 32-block
	shfl.sync.bfly.b32 %f8, %f7, 16, 31, -1; max.f32 %f7, %f7, %f8;
	shfl.sync.bfly.b32 %f8, %f7, 8, 31, -1;  max.f32 %f7, %f7, %f8;
	shfl.sync.bfly.b32 %f8, %f7, 4, 31, -1;  max.f32 %f7, %f7, %f8;
	shfl.sync.bfly.b32 %f8, %f7, 2, 31, -1;  max.f32 %f7, %f7, %f8;
	shfl.sync.bfly.b32 %f8, %f7, 1, 31, -1;  max.f32 %f7, %f7, %f8;
	div.rn.f32 %f9, %f7, 0f42FE0000;
	setp.gt.f32 %p3, %f7, 0f00000000;
	div.rn.f32 %f10, 0f42FE0000, %f7;
	selp.f32 %f10, %f10, 0f00000000, %p3;
	mul.f32 %f11, %f1, %f10;
	cvt.rni.s32.f32 %r30, %f11;
	shl.b32 %r31, %r7, 5;
	add.u32 %r31, %r31, %r6;
	cvt.u64.u32 %rd19, %r31;
	add.u64 %rd19, %rd16, %rd19;
	st.global.u8 [%rd19], %r30;
	shfl.sync.bfly.b32 %r32, %r30, 16, 31, -1; add.s32 %r30, %r30, %r32;
	shfl.sync.bfly.b32 %r32, %r30, 8, 31, -1;  add.s32 %r30, %r30, %r32;
	shfl.sync.bfly.b32 %r32, %r30, 4, 31, -1;  add.s32 %r30, %r30, %r32;
	shfl.sync.bfly.b32 %r32, %r30, 2, 31, -1;  add.s32 %r30, %r30, %r32;
	shfl.sync.bfly.b32 %r32, %r30, 1, 31, -1;  add.s32 %r30, %r30, %r32;
	setp.ne.u32 %p5, %r6, 0;
	@%p5 bra EXIT;
	mul.wide.u32 %rd20, %r7, 4;
	add.u64 %rd21, %rd17, %rd20;
	st.global.f32 [%rd21], %f9;
	cvt.rn.f32.s32 %f12, %r30;
	mul.f32 %f12, %f12, %f9;
	add.u64 %rd22, %rd18, %rd20;
	st.global.f32 [%rd22], %f12;
EXIT:
	ret;
}}
"""
    return s


def gen_mv3(types):
    """matvec3_<types>: three single-token matvecs that read the same activations (attention q, k, v) in one
    launch. CTAs [0, c1) run segment 0, [c1, c2) segment 1, the rest segment 2; each segment is the R = 1
    matvec_{q4k,q6k}_nt1 body verbatim (own PTX scope, labels renamed, CTA index made segment-relative), so every
    row is bit-identical to the separate kernels while the GPU loses two launch gaps and two tails.
    Params: (w0, y0, rows0, w1, y1, rows1, w2, y2, rows2, xq, xd, xs, nb, c1, c2)."""
    gen = {"4": gen_q4k, "6": gen_q6k}
    s = f"// matvec3_{types}: q/k/v matvecs in one launch (see gen_mv3)\n.visible .entry matvec3_{types}(\n"
    s += "\t" + ", ".join(f".param .u64 p_w{i}, .param .u64 p_y{i}, .param .u32 p_rows{i}" for i in range(3)) + ",\n"
    s += "\t.param .u64 p_xq, .param .u64 p_xd, .param .u64 p_xs, .param .u32 p_nb, .param .u32 p_c1, .param .u32 p_c2)\n{\n"
    s += """	.reg .pred %pseg;
	.reg .b32 %cx, %c1, %c2;
	mov.u32 %cx, %ctaid.x;
	ld.param.u32 %c1, [p_c1];
	ld.param.u32 %c2, [p_c2];
	setp.lt.u32 %pseg, %cx, %c1;
	@%pseg bra SEG0;
	setp.lt.u32 %pseg, %cx, %c2;
	@%pseg bra SEG1;
	bra.uni SEG2;
"""
    import re
    for i, t in enumerate(types):
        k = gen[t](1, 1)
        body = k[k.index("{\n") + 2:k.rindex("}")]
        assert body.count("mov.u32 %r7, %ctaid.x;") == 1
        start = ["0", "%c1", "%c2"][i]
        body = body.replace("mov.u32 %r7, %ctaid.x;", f"sub.u32 %r7, %cx, {start};" if i else "mov.u32 %r7, %cx;")
        body = body.replace("ld.param.u32 %r3, [p_acc];", "mov.u32 %r3, 0;").replace("ld.param.u32 %r90, [p_ng];", "mov.u32 %r90, 1;")
        for prm in ("w", "y", "rows"):
            body = body.replace(f"[p_{prm}]", f"[p_{prm}{i}]")
        body = re.sub(r"\b(LOOP|REDUCE|EXIT)\b", lambda m: f"S{i}_{m.group(1)}", body)
        s += f"SEG{i}:\n{{\n{body}}}\n"
    s += "}\n"
    return s


def main():
    out = ["// GENERATED by tools/gen_mv.py: do not edit. Multi-token dp4a matvecs, bit-identical per token to",
           "// matvec_q4k / matvec_q6k in kernels.ptx.", ".version 8.0", ".target sm_75", ".address_size 64", ""]
    out.append(gen_q4k(1, ROWS[1]))
    out.append(gen_q6k(1, ROWS[1]))
    out.append(gen_gu(int(os.environ.get("GU_WARPS", "8"))))
    out.append(gen_mv3("444"))
    out.append(gen_mv3("446"))
    for nt in (2, 4, 8):
        out.append(gen_q4k(nt, ROWS[nt]))
        out.append(gen_q6k(nt, ROWS[nt]))
    open(os.path.join(ROOT, "src", "kernels_mv.ptx"), "w").write("\n".join(out))


if __name__ == "__main__":
    main()
