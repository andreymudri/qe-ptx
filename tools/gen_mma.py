#!/usr/bin/env python3
"""Emit src/kernels_mma.ptx: batched int8 tensor-core GEMMs for Q4_K and Q6_K weights on sm_75.

The PTX is written instruction by instruction below; this script only unrolls it for each tile count
(NT n-tiles of 8 tokens), because Turing's int8 mma (m8n8k16) needs fully unrolled register tiles.

  Y[tok][row] (+)= sum_k W[row][k] * X[tok][k]   with X in q8 format (xq int8, xd/xs per 32 block)

CTA = 8 warps = 64 weight rows, grid.y = split-K. Warp = 8 rows x (8*NT) tokens.
Per 256-weight super-block b, the CTA stages the activations and their scales in shared memory
(coalesced 16-byte global loads), then every warp reads its mma B-fragments with ld.shared:
  x tile  : token stride 80 words; word (q*20 + c) holds bytes [16c + 4q, +4) of the token's block,
            so lane (g,q) gets chunks 4j..4j+3 in one v4 and the 8 lanes of a phase hit 32 distinct banks.
  sc tile : token stride 20 floats; [4j .. 4j+3] = dx[2j], dx[2j+1], xs[2j], xs[2j+1].
Per 32-weight sub-block the int32 mma result is scaled in fp32: Q4_K: d*sc*dx*isum - dmin*m*xs;
Q6_K (16-weight scales): d*sc*dx*isum with quants converted to signed int8 (q-32) in registers.
mma.m8n8k16 fragments: A (row) lane holds W[g][4q..4q+3], B (col) lane holds X[tok g][4q..4q+3],
C lane holds Y[row g][tok 2q], Y[row g][tok 2q+1]   (g = lane>>2, q = lane&3).
"""
import os

OUT = os.environ.get("OUT") or os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "src", "kernels_mma.ptx")
XS, QS, SS = 320, 80, 80        # x tile token stride, q-group stride, scale tile token stride (bytes)


DB_TYPES = {"gemm_q6k"}   # kernels that may double-buffer; Q4_K measured no faster (B = 16 137 vs 143 us)
CUR = [""]


def nbuf(NT):
    """2 = double-buffered tiles (one barrier per block) when two resident CTAs still fit in a 32 KB shared carveout
    (NT <= 2). Larger tiles push Turing's unified L1 down to 32 KB, and the Q6_K weight loads, which re-hit L1 sectors,
    get slower: ffn_down B = 16 266 -> 229 us with two buffers, but B = 32 246 -> 262-276 us (test_gemm)."""
    return 2 if CUR[0] in DB_TYPES and 2 * 2 * 8 * NT * (XS + SS) <= 32 * 1024 else 1


def i2f(dst, src):
    """Exact int32 -> f32 for |src| < 2^22 using full-rate IADD + FADD instead of quarter-rate I2F:
    as_float(src + 0x4B400000) = 12582912 + src."""
    return [f"\tadd.s32 %cv, {src}, 0x4B400000;", f"\tmov.b32 {dst}, %cv;", f"\tsub.f32 {dst}, {dst}, 0f4B400000;"]


def header(name, NT, extra_regs):
    CUR[0] = name
    L = [f".visible .entry {name}_nt{NT}(",
         "\t.param .u64 p_w, .param .u64 p_xq, .param .u64 p_xd, .param .u64 p_xs, .param .u64 p_y,",
         "\t.param .u32 p_rows, .param .u32 p_nb, .param .u32 p_acc, .param .u32 p_kc)", "{",
         f"\t.shared .align 16 .b8 sx[{nbuf(NT)*8*NT*XS}];", f"\t.shared .align 16 .b8 ss[{nbuf(NT)*8*NT*SS}];",
         "\t.reg .b32 %bx, %bs, %sxc, %ssc;",
         "\t.reg .pred %pl, %pa, %pv;",
         "\t.reg .b64 %w, %xq, %xd, %xs, %y, %p0, %p1, %xg, %dg, %sg64;",
         "\t.reg .b32 %kc, %b0, %bend, %nsplit, %rows, %nb, %accf, %tx, %warp, %lane, %g, %q, %cta, %row, %K, %KS4,"
         " %zero, %b, %t0, %t1, %t2, %sxa, %ssa, %sxw, %ssw, %cv;",
         "\t.reg .b32 %h<4>, %qs<2>, %A<4>, %B<4>, %c<4>, %sc<2>, %m<2>, %by<3>, %v<4>;",
         "\t.reg .f32 %d, %dmin, %f<12>, %u<4>;",
         "\t.reg .b16 %hl, %hh;",
         f"\t.reg .b32 %X<{max(4, 4*((8*NT*16 + 255)//256))}>;", "\t.reg .f32 %U<4>;", "\t.reg .pred %pn;"] + extra_regs
    L.append("\t.reg .f32 " + ", ".join(f"%a{t}_{e}" for t in range(NT) for e in range(2)) + ";")
    return L


def prologue(L, NT):
    L += ["\tld.param.u64 %w, [p_w];", "\tld.param.u64 %xq, [p_xq];", "\tld.param.u64 %xd, [p_xd];",
          "\tld.param.u64 %xs, [p_xs];", "\tld.param.u64 %y, [p_y];", "\tld.param.u32 %rows, [p_rows];",
          "\tld.param.u32 %nb, [p_nb];", "\tld.param.u32 %accf, [p_acc];", "\tld.param.u32 %kc, [p_kc];",
          "\tmov.u32 %nsplit, %nctaid.y;", "\tmov.u32 %b0, %ctaid.y;", "\tmul.lo.u32 %b0, %b0, %kc;",
          "\tadd.u32 %bend, %b0, %kc;", "\tmin.u32 %bend, %bend, %nb;",
          "\tmov.u32 %tx, %tid.x;", "\tshr.u32 %warp, %tx, 5;", "\tand.b32 %lane, %tx, 31;",
          "\tshr.u32 %g, %lane, 2;", "\tand.b32 %q, %lane, 3;",
          "\tmov.u32 %cta, %ctaid.x;", "\tshl.b32 %row, %cta, 6;", "\tshl.b32 %t0, %warp, 3;",
          "\tadd.u32 %row, %row, %t0;", "\tadd.u32 %row, %row, %g;",
          "\tshl.b32 %K, %nb, 8;", "\tshl.b32 %KS4, %nb, 5;", "\tmov.b32 %zero, 0;",
          # this lane's read addresses in the tiles
          "\tmov.u32 %sxa, sx;", f"\tmul.lo.u32 %t0, %g, {XS};", "\tadd.u32 %sxa, %sxa, %t0;",
          f"\tmul.lo.u32 %t0, %q, {QS};", "\tadd.u32 %sxa, %sxa, %t0;",
          "\tmov.u32 %ssa, ss;", f"\tmul.lo.u32 %t0, %q, {2*SS};", "\tadd.u32 %ssa, %ssa, %t0;",
          "\tmov.u32 %bx, 0;", "\tmov.u32 %bs, 0;",
          # global stage pointers advance with b: xg = xq + b0*256, dg = xd + b0*32, sg = xs + b0*32
          "\tmul.wide.u32 %p0, %b0, 256;", "\tadd.u64 %xg, %xq, %p0;",
          "\tmul.wide.u32 %p0, %b0, 32;", "\tadd.u64 %dg, %xd, %p0;", "\tadd.u64 %sg64, %xs, %p0;"]
    for t in range(NT):
        for e in range(2):
            L.append(f"\tmov.f32 %a{t}_{e}, 0f00000000;")


def stage_load(L, NT, pred):
    """Issue the global loads of a block's activations + scales into staging registers %X*, %U* (predicated)."""
    NTOK = 8 * NT
    for it in range((NTOK * 16 + 255) // 256):
        L += [f"\tadd.u32 %t0, %tx, {256*it};", f"\tsetp.lt.u32 %pv, %t0, {NTOK*16};", f"\tand.pred %pv, %pv, {pred};",
              "\tshr.u32 %t1, %t0, 4;", "\tand.b32 %t2, %t0, 15;",
              "\tmul.wide.u32 %p0, %t1, %K;", "\tadd.u64 %p0, %p0, %xg;", "\tshl.b32 %t2, %t2, 4;", "\tcvt.u64.u32 %p1, %t2;",
              "\tadd.u64 %p0, %p0, %p1;", f"\t@%pv ld.global.nc.v4.u32 {{%X{4*it}, %X{4*it+1}, %X{4*it+2}, %X{4*it+3}}}, [%p0];"]
    L += [f"\tsetp.lt.u32 %pv, %tx, {NTOK*4};", f"\tand.pred %pv, %pv, {pred};",
          "\tshr.u32 %t1, %tx, 2;", "\tand.b32 %t2, %tx, 3;",
          "\tmul.wide.u32 %p0, %t1, %KS4;", "\tshl.b32 %t2, %t2, 3;", "\tcvt.u64.u32 %p1, %t2;", "\tadd.u64 %p0, %p0, %p1;",
          "\tadd.u64 %p1, %p0, %dg;", "\t@%pv ld.global.nc.v2.f32 {%U0, %U1}, [%p1];",
          "\tadd.u64 %p1, %p0, %sg64;", "\t@%pv ld.global.nc.v2.f32 {%U2, %U3}, [%p1];"]


def stage_commit(L, NT, v2w=False):
    """staging registers -> smem tiles of the current buffer; bar. With two buffers (nbuf) the block written here
    was last read two iterations ago, before every warp passed the previous barrier, so no leading barrier is needed;
    with one buffer a leading bar.sync waits for the previous block's reads.
    v2w (Q4_K): the weights are loaded as 8 contiguous bytes per lane, so lane q's fragments of chunk pair
    (2s, 2s+1) cover x bytes 32*(s>>1)... : global chunk cg, word w goes to tile word (q*20 + c) with
    q = 2*(cg&1) + (w>>1), c = 4*(cg>>2) + 2*((cg>>1)&1) + (w&1). Integer dot products are order-free, so the
    result is bit-identical to the default layout."""
    NTOK = 8 * NT
    if nbuf(NT) == 1: L.append("\tbar.sync 0;")
    for it in range((NTOK * 16 + 255) // 256):
        L += [f"\tadd.u32 %t0, %tx, {256*it};", f"\tsetp.lt.u32 %pv, %t0, {NTOK*16};",
              "\tshr.u32 %t1, %t0, 4;", "\tand.b32 %t2, %t0, 15;",
              "\tmov.u32 %sxw, sx;", "\tadd.u32 %sxw, %sxw, %bx;", f"\tmul.lo.u32 %t1, %t1, {XS};", "\tadd.u32 %sxw, %sxw, %t1;"]
        if not v2w:
            L += ["\tshl.b32 %t2, %t2, 2;", "\tadd.u32 %sxw, %sxw, %t2;",
                  f"\t@%pv st.shared.u32 [%sxw], %X{4*it};", f"\t@%pv st.shared.u32 [%sxw+{QS}], %X{4*it+1};",
                  f"\t@%pv st.shared.u32 [%sxw+{2*QS}], %X{4*it+2};", f"\t@%pv st.shared.u32 [%sxw+{3*QS}], %X{4*it+3};"]
        else:   # word offset q0*20 + c0, q0 = 2*(cg&1), c0 = 4*(cg>>2) + 2*((cg>>1)&1); w = 1, 2, 3 at +1, +20, +21 words
            L += ["\tand.b32 %t0, %t2, 1;", f"\tmul.lo.u32 %t0, %t0, {2*QS};", "\tadd.u32 %sxw, %sxw, %t0;",
                  "\tshr.u32 %t0, %t2, 2;", "\tshl.b32 %t0, %t0, 4;", "\tadd.u32 %sxw, %sxw, %t0;",
                  "\tshr.u32 %t0, %t2, 1;", "\tand.b32 %t0, %t0, 1;", "\tshl.b32 %t0, %t0, 3;", "\tadd.u32 %sxw, %sxw, %t0;",
                  f"\t@%pv st.shared.u32 [%sxw], %X{4*it};", f"\t@%pv st.shared.u32 [%sxw+4], %X{4*it+1};",
                  f"\t@%pv st.shared.u32 [%sxw+{QS}], %X{4*it+2};", f"\t@%pv st.shared.u32 [%sxw+{QS+4}], %X{4*it+3};"]
    L += [f"\tsetp.lt.u32 %pv, %tx, {NTOK*4};",
          "\tshr.u32 %t1, %tx, 2;", "\tand.b32 %t2, %tx, 3;",
          "\tmov.u32 %ssw, ss;", "\tadd.u32 %ssw, %ssw, %bs;", f"\tmul.lo.u32 %t1, %t1, {SS};", "\tadd.u32 %ssw, %ssw, %t1;",
          "\tshl.b32 %t2, %t2, 4;", "\tadd.u32 %ssw, %ssw, %t2;",
          "\t@%pv st.shared.v4.f32 [%ssw], {%U0, %U1, %U2, %U3};",
          "\tbar.sync 0;", "\tadd.u32 %sxc, %sxa, %bx;", "\tadd.u32 %ssc, %ssa, %bs;",
          f"\txor.b32 %bx, %bx, {8*NT*XS*(nbuf(NT)-1)};", f"\txor.b32 %bs, %bs, {8*NT*SS*(nbuf(NT)-1)};"]


def advance_act(L):
    L += ["\tadd.u64 %xg, %xg, 256;", "\tadd.u64 %dg, %dg, 32;", "\tadd.u64 %sg64, %sg64, 32;"]


def epilogue(L, NT):
    # split-K: partial sums go to workspace slice ctaid.y (y = workspace), reduced in order by splitk_reduce
    L += ["DONE:", "\tsetp.gt.u32 %pl, %nsplit, 1;", "\t@!%pl bra.uni EPI;", "\tmov.u32 %t1, %ctaid.y;",
          f"\tmul.lo.u32 %t1, %t1, {8*NT};", "\tmul.wide.u32 %p1, %t1, %rows;", "\tshl.b64 %p1, %p1, 2;",
          "\tadd.u64 %y, %y, %p1;", "EPI:"]
    for t in range(NT):
        for e in range(2):
            L += ["\tshl.b32 %t0, %q, 1;", f"\tadd.u32 %t0, %t0, {8*t+e};", "\tmad.lo.u32 %t0, %t0, %rows, %row;",
                  "\tmul.wide.u32 %p0, %t0, 4;", "\tadd.u64 %p0, %y, %p0;",
                  "\tsetp.gt.u32 %pl, %nsplit, 1;", f"\t@%pl st.global.f32 [%p0], %a{t}_{e};", f"\t@%pl bra.uni NEXT{t}_{e};",
                  "\tsetp.ne.u32 %pa, %accf, 0;", "\t@%pa ld.global.f32 %f0, [%p0];",
                  f"\t@%pa add.f32 %a{t}_{e}, %a{t}_{e}, %f0;", f"\tst.global.f32 [%p0], %a{t}_{e};", f"NEXT{t}_{e}:"]
    L += ["\tret;", "}", ""]


def gen_q4k(NT):
    L = header("gemm_q4k", NT, ["\t.reg .b64 %hdr, %qo;", "\t.reg .b32 %W<12>, %Wc<12>;"])
    prologue(L, NT)
    L += ["\tmul.lo.u32 %t0, %row, %nb;", "\tadd.u32 %t0, %t0, %b0;", "\tmul.wide.u32 %p0, %t0, 144;", "\tadd.u64 %hdr, %w, %p0;",
          "\tshl.b32 %t1, %q, 3;", "\tadd.u32 %t1, %t1, 16;", "\tcvt.u64.u32 %qo, %t1;",
          "\tsetp.lt.u32 %pn, %b0, %bend;"]
    def wload():   # header v4 + this lane's 8 qs words of block at %hdr, predicated on %pn
        out = ["\t@%pn ld.global.nc.v4.u32 {%W0, %W1, %W2, %W3}, [%hdr];", "\tadd.u64 %p0, %hdr, %qo;"]
        for j in range(4):   # 8 contiguous bytes: low/high nibbles of x elements 64j + 8q .. +7 and 64j + 32 + 8q .. +7
            out += [f"\t@%pn ld.global.nc.v2.u32 {{%W{4+2*j}, %W{5+2*j}}}, [%p0+{32*j}];"]
        return out
    L += wload()
    stage_load(L, NT, "%pn")
    L += ["\tmov.u32 %b, %b0;", "LOOP:", "\tsetp.ge.u32 %pl, %b, %bend;", "\t@%pl bra DONE;"]
    stage_commit(L, NT, v2w=True)
    L += [f"\tmov.b32 %Wc{i}, %W{i};" for i in range(12)]
    # prefetch block b+1 while computing block b
    L += ["\tadd.u32 %t0, %b, 1;", "\tsetp.lt.u32 %pn, %t0, %bend;", "\tadd.u64 %hdr, %hdr, 144;"]
    advance_act(L)
    L += wload()
    stage_load(L, NT, "%pn")
    L += ["\tmov.b32 {%hl, %hh}, %Wc0;", "\tcvt.f32.f16 %d, %hl;", "\tcvt.f32.f16 %dmin, %hh;", "\tneg.f32 %dmin, %dmin;"]
    for j in range(4):
        for k, is_ in enumerate((2 * j, 2 * j + 1)):
            if is_ < 4:
                L += [f"\tbfe.u32 %sc{k}, %Wc1, {8*is_}, 6;", f"\tbfe.u32 %m{k}, %Wc2, {8*is_}, 6;"]
            else:
                o = 8 * (is_ - 4)
                L += [f"\tbfe.u32 %by0, %Wc3, {o}, 8;", f"\tbfe.u32 %by1, %Wc1, {o+6}, 2;", f"\tbfe.u32 %by2, %Wc2, {o+6}, 2;",
                      f"\tand.b32 %sc{k}, %by0, 15;", "\tshl.b32 %by1, %by1, 4;", f"\tor.b32 %sc{k}, %sc{k}, %by1;",
                      f"\tshr.u32 %m{k}, %by0, 4;", "\tshl.b32 %by2, %by2, 4;", f"\tor.b32 %m{k}, %m{k}, %by2;"]
        L += ["\tcvt.rn.f32.u32 %f0, %sc0;", "\tmul.f32 %f0, %f0, %d;", "\tcvt.rn.f32.u32 %f1, %sc1;", "\tmul.f32 %f1, %f1, %d;",
              "\tcvt.rn.f32.u32 %f2, %m0;", "\tmul.f32 %f2, %f2, %dmin;", "\tcvt.rn.f32.u32 %f3, %m1;", "\tmul.f32 %f3, %f3, %dmin;",
              f"\tand.b32 %A0, %Wc{4+2*j}, 0x0F0F0F0F;", f"\tand.b32 %A1, %Wc{5+2*j}, 0x0F0F0F0F;",
              f"\tshr.u32 %A2, %Wc{4+2*j}, 4;", "\tand.b32 %A2, %A2, 0x0F0F0F0F;",
              f"\tshr.u32 %A3, %Wc{5+2*j}, 4;", "\tand.b32 %A3, %A3, 0x0F0F0F0F;"]
        for t in range(NT):
            L += [f"\tld.shared.v4.u32 {{%B0, %B1, %B2, %B3}}, [%sxc+{8*t*XS + 16*j}];",
                  "\tmma.sync.aligned.m8n8k16.row.col.s32.u8.s8.s32 {%c0, %c1}, {%A0}, {%B0}, {%zero, %zero};",
                  "\tmma.sync.aligned.m8n8k16.row.col.s32.u8.s8.s32 {%c0, %c1}, {%A1}, {%B1}, {%c0, %c1};",
                  "\tmma.sync.aligned.m8n8k16.row.col.s32.u8.s8.s32 {%c2, %c3}, {%A2}, {%B2}, {%zero, %zero};",
                  "\tmma.sync.aligned.m8n8k16.row.col.s32.u8.s8.s32 {%c2, %c3}, {%A3}, {%B3}, {%c2, %c3};"]
            for e in range(2):
                L += [f"\tld.shared.v4.f32 {{%f4, %f5, %f6, %f7}}, [%ssc+{(8*t+e)*SS + 16*j}];",
                      *i2f("%f8", f"%c{e}"), *i2f("%f9", f"%c{2+e}"),
                      "\tmul.f32 %f4, %f4, %f0;", "\tmul.f32 %f5, %f5, %f1;",
                      f"\tfma.rn.f32 %a{t}_{e}, %f4, %f8, %a{t}_{e};", f"\tfma.rn.f32 %a{t}_{e}, %f5, %f9, %a{t}_{e};",
                      f"\tfma.rn.f32 %a{t}_{e}, %f2, %f6, %a{t}_{e};", f"\tfma.rn.f32 %a{t}_{e}, %f3, %f7, %a{t}_{e};"]
    L += ["\tadd.u32 %b, %b, 1;", "\tbra.uni LOOP;"]
    epilogue(L, NT)
    return L


def gen_q6k(NT):
    L = header("gemm_q6k", NT, ["\t.reg .b64 %pql, %pqh, %psc, %pdd;",
                                "\t.reg .b32 %raw, %sgn, %W<17>, %Wc<17>;",
                                "\t.reg .f32 %dx<" + str(2 * NT) + ">;"])
    prologue(L, NT)
    L += ["\tmul.lo.u32 %t0, %rows, %nb;",
          "\tmul.wide.u32 %p0, %t0, 128;", "\tadd.u64 %pqh, %w, %p0;",
          "\tmul.wide.u32 %p0, %t0, 64;", "\tadd.u64 %psc, %pqh, %p0;",
          "\tmul.wide.u32 %p0, %t0, 16;", "\tadd.u64 %pdd, %psc, %p0;",
          "\tmul.lo.u32 %t1, %row, %nb;", "\tadd.u32 %t1, %t1, %b0;",
          "\tshl.b32 %t2, %q, 2;", "\tcvt.u64.u32 %p1, %t2;",
          "\tmul.wide.u32 %p0, %t1, 128;", "\tadd.u64 %pql, %w, %p0;", "\tadd.u64 %pql, %pql, %p1;",
          "\tmul.wide.u32 %p0, %t1, 64;", "\tadd.u64 %pqh, %pqh, %p0;", "\tadd.u64 %pqh, %pqh, %p1;",
          "\tmul.wide.u32 %p0, %t1, 16;", "\tadd.u64 %psc, %psc, %p0;",
          "\tmul.wide.u32 %p0, %t1, 2;", "\tadd.u64 %pdd, %pdd, %p0;",
          "\tsetp.lt.u32 %pn, %b0, %bend;"]
    def wload():   # W0 = d (u16), W1..W4 = 16 scales, W5..W12 = ql words, W13..W16 = qh words
        out = ["\t@%pn ld.global.nc.u16 %W0, [%pdd];", "\t@%pn ld.global.nc.v4.u32 {%W1, %W2, %W3, %W4}, [%psc];"]
        for h in range(2):
            out += [f"\t@%pn ld.global.nc.u32 %W{5+4*h}, [%pql+{64*h}];", f"\t@%pn ld.global.nc.u32 %W{6+4*h}, [%pql+{64*h+16}];",
                    f"\t@%pn ld.global.nc.u32 %W{7+4*h}, [%pql+{64*h+32}];", f"\t@%pn ld.global.nc.u32 %W{8+4*h}, [%pql+{64*h+48}];",
                    f"\t@%pn ld.global.nc.u32 %W{13+2*h}, [%pqh+{32*h}];", f"\t@%pn ld.global.nc.u32 %W{14+2*h}, [%pqh+{32*h+16}];"]
        return out
    L += wload()
    stage_load(L, NT, "%pn")
    L += ["\tmov.u32 %b, %b0;", "LOOP:", "\tsetp.ge.u32 %pl, %b, %bend;", "\t@%pl bra DONE;"]
    stage_commit(L, NT)
    L += [f"\tmov.b32 %Wc{i}, %W{i};" for i in range(17)]
    L += ["\tadd.u32 %t0, %b, 1;", "\tsetp.lt.u32 %pn, %t0, %bend;",
          "\tadd.u64 %pql, %pql, 128;", "\tadd.u64 %pqh, %pqh, 64;", "\tadd.u64 %psc, %psc, 16;", "\tadd.u64 %pdd, %pdd, 2;"]
    advance_act(L)
    L += wload()
    stage_load(L, NT, "%pn")
    L += ["\tcvt.u16.u32 %hl, %Wc0;", "\tcvt.f32.f16 %d, %hl;"]
    for h in range(2):
        qa = [f"%Wc{5+4*h}", f"%Wc{6+4*h}"]; qb = [f"%Wc{7+4*h}", f"%Wc{8+4*h}"]; qh = [f"%Wc{13+2*h}", f"%Wc{14+2*h}"]
        for qd in range(4):
            sb = 4 * h + qd                     # 32-weight sub-block -> scale tile float 4*(sb>>1) + (sb&1)
            for t in range(NT):
                for e in range(2):
                    L.append(f"\tld.shared.f32 %dx{2*t+e}, [%ssc+{(8*t+e)*SS + 16*(sb >> 1) + 4*(sb & 1)}];")
            for s_ in range(2):
                lo = qa[s_] if qd in (0, 2) else qb[s_]
                hb = qh[s_]
                if qd == 0:
                    L += [f"\tand.b32 %raw, {lo}, 0x0F0F0F0F;", f"\tand.b32 %sgn, {hb}, 0x03030303;", "\tshl.b32 %sgn, %sgn, 4;"]
                elif qd == 1:
                    L += [f"\tand.b32 %raw, {lo}, 0x0F0F0F0F;", f"\tand.b32 %sgn, {hb}, 0x0C0C0C0C;", "\tshl.b32 %sgn, %sgn, 2;"]
                elif qd == 2:
                    L += [f"\tshr.u32 %raw, {lo}, 4;", "\tand.b32 %raw, %raw, 0x0F0F0F0F;", f"\tand.b32 %sgn, {hb}, 0x30303030;"]
                else:
                    L += [f"\tshr.u32 %raw, {lo}, 4;", "\tand.b32 %raw, %raw, 0x0F0F0F0F;", f"\tand.b32 %sgn, {hb}, 0xC0C0C0C0;", "\tshr.u32 %sgn, %sgn, 2;"]
                # q (0..63) -> q-32 as int8: v = q ^ 0x20, then sign-extend bit 5 into bits 6,7 (no cross-byte carries)
                L += ["\tor.b32 %raw, %raw, %sgn;", "\txor.b32 %raw, %raw, 0x20202020;", "\tand.b32 %sgn, %raw, 0x20202020;",
                      "\tshl.b32 %t0, %sgn, 1;", "\tor.b32 %raw, %raw, %t0;", "\tshl.b32 %t0, %sgn, 2;", f"\tor.b32 %A{s_}, %raw, %t0;"]
            si0, si1 = 8 * h + 2 * qd, 8 * h + 2 * qd + 1
            L += [f"\tbfe.s32 %t0, %Wc{1 + si0 // 4}, {8*(si0 % 4)}, 8;", "\tcvt.rn.f32.s32 %f0, %t0;", "\tmul.f32 %f0, %f0, %d;",
                  f"\tbfe.s32 %t0, %Wc{1 + si1 // 4}, {8*(si1 % 4)}, 8;", "\tcvt.rn.f32.s32 %f1, %t0;", "\tmul.f32 %f1, %f1, %d;"]
            c0 = 8 * h + 2 * qd                 # 16-byte chunk of s=0 (s=1 is the next word)
            for t in range(NT):
                L += [f"\tld.shared.v2.u32 {{%B0, %B1}}, [%sxc+{8*t*XS + 4*c0}];",
                      "\tmma.sync.aligned.m8n8k16.row.col.s32.s8.s8.s32 {%c0, %c1}, {%A0}, {%B0}, {%zero, %zero};",
                      "\tmma.sync.aligned.m8n8k16.row.col.s32.s8.s8.s32 {%c2, %c3}, {%A1}, {%B1}, {%zero, %zero};"]
                for e in range(2):
                    L += [*i2f("%f8", f"%c{e}"), *i2f("%f9", f"%c{2+e}"),
                          "\tmul.f32 %f8, %f8, %f0;", "\tfma.rn.f32 %f8, %f9, %f1, %f8;",
                          f"\tfma.rn.f32 %a{t}_{e}, %f8, %dx{2*t+e}, %a{t}_{e};"]
    L += ["\tadd.u32 %b, %b, 1;", "\tbra.uni LOOP;"]
    epilogue(L, NT)
    return L


REDUCE = r"""
// splitk_reduce(ws, y, n, nsplit, acc): y[i] (+)= sum_{s<nsplit} ws[s*n + i], summed in split order
// (deterministic, unlike atomics). grid = n/256, block = 256.
.visible .entry splitk_reduce(
	.param .u64 p_ws, .param .u64 p_y, .param .u32 p_n, .param .u32 p_ns, .param .u32 p_acc)
{
	.reg .pred %p<3>;
	.reg .b32 %r<8>;
	.reg .f32 %f<3>;
	.reg .b64 %rd<8>;
	ld.param.u64 %rd1, [p_ws];
	ld.param.u64 %rd2, [p_y];
	ld.param.u32 %r1, [p_n];
	ld.param.u32 %r2, [p_ns];
	ld.param.u32 %r3, [p_acc];
	mov.u32 %r4, %ctaid.x;
	mov.u32 %r5, %tid.x;
	mad.lo.u32 %r4, %r4, 256, %r5;
	setp.ge.u32 %p1, %r4, %r1;
	@%p1 bra DONE;
	mul.wide.u32 %rd3, %r4, 4;
	add.u64 %rd4, %rd1, %rd3;
	mul.wide.u32 %rd5, %r1, 4;
	mov.f32 %f1, 0f00000000;
	mov.u32 %r6, 0;
LOOP:
	ld.global.f32 %f2, [%rd4];
	add.f32 %f1, %f1, %f2;
	add.u64 %rd4, %rd4, %rd5;
	add.u32 %r6, %r6, 1;
	setp.lt.u32 %p2, %r6, %r2;
	@%p2 bra LOOP;
	add.u64 %rd6, %rd2, %rd3;
	setp.eq.u32 %p2, %r3, 0;
	@%p2 bra STORE;
	ld.global.f32 %f2, [%rd6];
	add.f32 %f1, %f1, %f2;
STORE:
	st.global.f32 [%rd6], %f1;
DONE:
	ret;
}
"""


def main():
    out = ["// GENERATED by tools/gen_mma.py — batched int8 tensor-core GEMMs (see that file for the design).",
           ".version 8.0", ".target sm_75", ".address_size 64", REDUCE]
    for nt in (1, 2, 4, 8):
        out += gen_q4k(nt) + gen_q6k(nt)
    open(OUT, "w").write("\n".join(out) + "\n")


if __name__ == "__main__":
    main()
