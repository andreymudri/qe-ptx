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


def i2f(dst, src, biased=False):
    """Exact int32 -> f32 for |src| < 2^22 using full-rate IADD + FADD instead of quarter-rate I2F:
    as_float(src + 0x4B400000) = 12582912 + src. biased: the mma chain started from %mg = 0x4B400000 instead of 0
    (the int32 sums stay < 2^22, far from overflow), so src already holds that sum and only the FADD remains. Used in
    gemm_q4k (an IADD per value: 128 per block at NT = 4; B = 32 ffn_up/gate/down 4% faster, bit-identical); in
    gemm_q6k it made the output head 4% slower (1568 -> 1638 us at B = 32, test_gemm) and is not used."""
    if biased:
        return [f"\tmov.b32 {dst}, {src};", f"\tsub.f32 {dst}, {dst}, 0f4B400000;"]
    return [f"\tadd.s32 %cv, {src}, 0x4B400000;", f"\tmov.b32 {dst}, %cv;", f"\tsub.f32 {dst}, {dst}, 0f4B400000;"]


def acc(r, t, e):
    """accumulator of row group r, token tile t, column e"""
    return f"%a{t}_{e}" + (f"_{r}" if r else "")


def header(name, NT, extra_regs, RG=1):
    CUR[0] = name
    L = [f"// rows per CTA, read by cu_init (k_gemm grid = rows / this)", f".visible .global .u32 {name}_nt{NT}_rows = {64*RG};",
         f".visible .entry {name}_nt{NT}(",
         "\t.param .u64 p_w, .param .u64 p_xq, .param .u64 p_xd, .param .u64 p_xs, .param .u64 p_y,",
         "\t.param .u32 p_rows, .param .u32 p_nb, .param .u32 p_acc, .param .u32 p_kc)", "{",
         f"\t.shared .align 16 .b8 sx[{nbuf(NT)*8*NT*XS}];", f"\t.shared .align 16 .b8 ss[{nbuf(NT)*8*NT*SS}];",
         "\t.reg .b32 %bx, %bs, %sxc, %ssc;",
         "\t.reg .pred %pl, %pa, %pv;",
         "\t.reg .b64 %w, %xq, %xd, %xs, %y, %p0, %p1, %xg, %dg, %sg64;",
         "\t.reg .b32 %kc, %b0, %bend, %nsplit, %rows, %nb, %accf, %tx, %warp, %lane, %g, %q, %cta, %row, %K, %KS4,"
         " %zero, %mg, %b, %t0, %t1, %t2, %sxa, %ssa, %sxw, %ssw, %cv;",
         "\t.reg .b32 %h<4>, %qs<2>, %A<8>, %B<4>, %c<4>, %sc<2>, %m<2>, %by<3>, %v<4>;",
         "\t.reg .f32 %d, %dmin, %f<12>, %u<4>;",
         "\t.reg .b16 %hl, %hh;",
         f"\t.reg .b32 %X<{max(4, 4*((8*NT*16 + 255)//256))}>;", "\t.reg .f32 %U<4>;", "\t.reg .pred %pn;"] + extra_regs
    L.append("\t.reg .f32 " + ", ".join(acc(r, t, e) for r in range(RG) for t in range(NT) for e in range(2)) + ";")
    return L


SWAP = os.environ.get("QE_NOSWAP") is None   # Q4_K: activations as mma A, weights as B (see gen_q4k)


def prologue(L, NT, swap=False, RG=1, rpc=None):
    rpc = rpc or 64 * RG   # rows per CTA
    L += ["\tld.param.u64 %w, [p_w];", "\tld.param.u64 %xq, [p_xq];", "\tld.param.u64 %xd, [p_xd];",
          "\tld.param.u64 %xs, [p_xs];", "\tld.param.u64 %y, [p_y];", "\tld.param.u32 %rows, [p_rows];",
          "\tld.param.u32 %nb, [p_nb];", "\tld.param.u32 %accf, [p_acc];", "\tld.param.u32 %kc, [p_kc];",
          "\tmov.u32 %nsplit, %nctaid.y;", "\tmov.u32 %b0, %ctaid.y;", "\tmul.lo.u32 %b0, %b0, %kc;",
          "\tadd.u32 %bend, %b0, %kc;", "\tmin.u32 %bend, %bend, %nb;",
          "\tmov.u32 %tx, %tid.x;", "\tshr.u32 %warp, %tx, 5;", "\tand.b32 %lane, %tx, 31;",
          "\tshr.u32 %g, %lane, 2;", "\tand.b32 %q, %lane, 3;",
          "\tmov.u32 %cta, %ctaid.x;", f"\tmul.lo.u32 %row, %cta, {rpc};", f"\tmul.lo.u32 %t0, %warp, {rpc // 8};",
          "\tadd.u32 %row, %row, %t0;", "\tadd.u32 %row, %row, %g;",
          "\tshl.b32 %K, %nb, 8;", "\tshl.b32 %KS4, %nb, 5;", "\tmov.b32 %zero, 0;", "\tmov.b32 %mg, 0x4B400000;",
          # this lane's read addresses in the tiles
          "\tmov.u32 %sxa, sx;", f"\tmul.lo.u32 %t0, %g, {XS};", "\tadd.u32 %sxa, %sxa, %t0;",
          f"\tmul.lo.u32 %t0, %q, {QS};", "\tadd.u32 %sxa, %sxa, %t0;",
          "\tmov.u32 %ssa, ss;", (f"\tmul.lo.u32 %t0, %g, {SS};" if swap else f"\tmul.lo.u32 %t0, %q, {2*SS};"),
          "\tadd.u32 %ssa, %ssa, %t0;",
          "\tmov.u32 %bx, 0;", "\tmov.u32 %bs, 0;",
          # global stage pointers advance with b: xg = xq + b0*256, dg = xd + b0*32, sg = xs + b0*32
          "\tmul.wide.u32 %p0, %b0, 256;", "\tadd.u64 %xg, %xq, %p0;",
          "\tmul.wide.u32 %p0, %b0, 32;", "\tadd.u64 %dg, %xd, %p0;", "\tadd.u64 %sg64, %xs, %p0;"]
    for r in range(RG):
        for t in range(NT):
            for e in range(2):
                L.append(f"\tmov.f32 {acc(r, t, e)}, 0f00000000;")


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


def epilogue(L, NT, swap=False, RG=1):
    # split-K: partial sums go to workspace slice ctaid.y (y = workspace), reduced in order by splitk_reduce
    L += ["DONE:", "\tsetp.gt.u32 %pl, %nsplit, 1;", "\t@!%pl bra.uni EPI;", "\tmov.u32 %t1, %ctaid.y;",
          f"\tmul.lo.u32 %t1, %t1, {8*NT};", "\tmul.wide.u32 %p1, %t1, %rows;", "\tshl.b64 %p1, %p1, 2;",
          "\tadd.u64 %y, %y, %p1;", "EPI:"]
    for r in range(RG):
        for t in range(NT):
            for e in range(2):
                a, lab = acc(r, t, e), f"NEXT{t}_{e}_{r}"
                if swap:   # lane holds Y[token 8t + g][row rowq + 8r + e]
                    L += [f"\tadd.u32 %t0, %g, {8*t};", "\tmad.lo.u32 %t0, %t0, %rows, %rowq;", f"\tadd.u32 %t0, %t0, {8*r+e};"]
                else:      # lane holds Y[token 8t + 2q + e][row]
                    L += ["\tshl.b32 %t0, %q, 1;", f"\tadd.u32 %t0, %t0, {8*t+e};", "\tmad.lo.u32 %t0, %t0, %rows, %row;"]
                L += ["\tmul.wide.u32 %p0, %t0, 4;", "\tadd.u64 %p0, %y, %p0;",
                      "\tsetp.gt.u32 %pl, %nsplit, 1;", f"\t@%pl st.global.f32 [%p0], {a};", f"\t@%pl bra.uni {lab};",
                      "\tsetp.ne.u32 %pa, %accf, 0;", "\t@%pa ld.global.f32 %f0, [%p0];",
                      f"\t@%pa add.f32 {a}, {a}, %f0;", f"\tst.global.f32 [%p0], {a};", f"{lab}:"]
    L += ["\tret;", "}", ""]


def q4k_scales_u8(L, H, j, f):
    """f[0..3] = float(sc[2j]), float(sc[2j+1]), float(m[2j]), float(m[2j+1]) (exact, the same values as q4k_scales +
    cvt). The four 6-bit scales (or mins) of sub-blocks 0..3, or 4..7, are assembled as one word of clean bytes, and
    shr + cvt.rn.f32.u8 compiles to a single byte-selecting I2F.U8: no bit-field extract per scale. The B = 32 loop
    went 1,201 -> 1,030 SASS instructions per block (spills 16 -> 4 bytes); ffn_up/gate 118 -> 110 us."""
    if j < 2:
        L += [f"\tand.b32 %sc0, {H[1]}, 0x3F3F3F3F;", f"\tand.b32 %m0, {H[2]}, 0x3F3F3F3F;"]
    else:   # sub-block 4+i: low 4 bits from byte i of H[3] (sc) / its high nibble (m), high 2 bits from bits 6-7 of byte i
        L += [f"\tand.b32 %sc0, {H[3]}, 0x0F0F0F0F;", f"\tshr.u32 %by1, {H[1]}, 2;", "\tand.b32 %by1, %by1, 0x30303030;",
              "\tor.b32 %sc0, %sc0, %by1;",
              f"\tshr.u32 %m0, {H[3]}, 4;", "\tand.b32 %m0, %m0, 0x0F0F0F0F;", f"\tshr.u32 %by2, {H[2]}, 2;",
              "\tand.b32 %by2, %by2, 0x30303030;", "\tor.b32 %m0, %m0, %by2;"]
    for i, (w, b) in enumerate((("%sc0", 2 * j % 4), ("%sc0", 2 * j % 4 + 1), ("%m0", 2 * j % 4), ("%m0", 2 * j % 4 + 1))):
        if b: L += [f"\tshr.u32 %by0, {w}, {8*b};", f"\tcvt.rn.f32.u8 {f[i]}, %by0;"]
        else: L += [f"\tcvt.rn.f32.u8 {f[i]}, {w};"]


Q4K_RG = {2: 2, 4:int(os.environ.get("QE_Q4K_RG", "2"))}   # NT -> 8-row groups per warp in gemm_q4k (CTA = 64 * RG rows)


def gen_q4k(NT, RG=None, gu=False):
    """The mma computes Y^T tiles: activations as A (s8, row = token), weights as B (u8, col = row), so lane (g,q)
    accumulates Y[token 8t+g][rows 2q, 2q+1] of each of its warp's RG 8-row groups. The activation fragment and the
    token's scales are loaded from shared memory once per (t, j) and used for all RG groups (shared-memory wavefronts
    were the limit: dropping the scale loads alone cut ffn_up B = 32 236 -> 147 us); each group's header words for
    rows 2q, 2q+1 come from lanes 8q and 8q+4 by shfl, once per block. Every output gets the same float operations
    in the same order as a one-row-per-lane layout."""
    RG = 2 if gu else (RG or Q4K_RG.get(NT, 1))
    L = header("gemm_gu" if gu else "gemm_q4k", NT, ["\t.reg .b64 %qo" + "".join(f", %hdr{r}, %qa{r}" for r in range(RG)) + ";",
                                f"\t.reg .b32 %W<{12*RG}>, %Hd<{8*RG}>, %sl<2>, %rowq;",
                                f"\t.reg .f32 %fr<{8*RG}>, %de<{2*RG}>, %dm<{2*RG}>;"], RG)
    if gu:   # group 0: gate rows, group 1: the same rows of up; 64 rows per CTA; h = silu(g) * u as q8 (see epilogue_gu)
        L[1] = L[1].replace(f"= {64*RG};", "= 64;")
        i = next(k for k, l in enumerate(L) if "p_kc)" in l)
        L[i] = L[i].replace("p_kc)", "p_kc, .param .u64 p_wu, .param .u64 p_hd, .param .u64 p_hs)")
        L.insert(i + 2, "\t.reg .b64 %wu, %hd, %hs, %u64;\n\t.reg .b32 %lo, %hi, %ci;\n\t.reg .pred %p2, %p3;")
    if RG > 1 and not (gu and NT == 4):   # two CTAs per SM (65536 / 256 threads); costs 16 bytes of spill at NT = 4
        L.insert(L.index("{"), ".maxnreg 128")   # (gemm_gu_nt4 capped spilled 44 bytes: uncapped, 1 CTA per SM, measured faster)
    prologue(L, NT, True, RG, 64 if gu else None)
    if gu:
        L += ["\tld.param.u64 %wu, [p_wu];", "\tld.param.u64 %hd, [p_hd];", "\tld.param.u64 %hs, [p_hs];"]
    # interleaved layout (tools/gen_ord.py): block unit u = (row>>5)*nb + b at u*4608, chunk c of row r at c*512 + r*16;
    # this lane's qs bytes 32j + 8q .. +7 are in chunk 1 + 2j + (q>>1) at offset 8*(q&1)
    L += ["\tshr.u32 %t1, %q, 1;", "\tshl.b32 %t1, %t1, 9;", "\tand.b32 %t2, %q, 1;", "\tshl.b32 %t2, %t2, 3;", "\tadd.u32 %t1, %t1, %t2;",
          "\tadd.u32 %t1, %t1, 512;", "\tcvt.u64.u32 %qo, %t1;",
          "\tsetp.lt.u32 %pn, %b0, %bend;",
          "\tsub.u32 %rowq, %row, %g;", "\tshl.b32 %t1, %q, 1;", "\tadd.u32 %rowq, %rowq, %t1;",
          "\tshl.b32 %sl0, %q, 3;", "\tadd.u32 %sl1, %sl0, 4;"]
    for r in range(RG):   # group r: rows row + 8r
        L += [f"\tadd.u32 %t2, %row, {0 if gu else 8*r};", "\tshr.u32 %t0, %t2, 5;", "\tmul.lo.u32 %t0, %t0, %nb;", "\tadd.u32 %t0, %t0, %b0;",
              "\tmul.wide.u32 %p0, %t0, 4608;", f"\tadd.u64 %hdr{r}, {'%wu' if gu and r else '%w'}, %p0;", "\tand.b32 %t2, %t2, 31;", "\tmul.wide.u32 %p0, %t2, 16;",
              f"\tadd.u64 %hdr{r}, %hdr{r}, %p0;"]
    W = lambda r, i: f"%W{12*r+i}"
    def wload_hdr(r):   # header v4 of group r's block at %hdr{r} (predicated on %pn); %qa{r} = its qs words for this lane
        return [f"\t@%pn ld.global.nc.v4.u32 {{{W(r,0)}, {W(r,1)}, {W(r,2)}, {W(r,3)}}}, [%hdr{r}];", f"\tadd.u64 %qa{r}, %hdr{r}, %qo;"]
    def wload_qs(r, j):   # 8 contiguous bytes: low/high nibbles of x elements 64j + 8q .. +7 and 64j + 32 + 8q .. +7
        return [f"\t@%pn ld.global.nc.v2.u32 {{{W(r,4+2*j)}, {W(r,5+2*j)}}}, [%qa{r}+{1024*j}];"]
    for r in range(RG):
        L += wload_hdr(r) + sum((wload_qs(r, j) for j in range(4)), [])
    stage_load(L, NT, "%pn")
    L += ["\tmov.u32 %b, %b0;", "LOOP:", "\tsetp.ge.u32 %pl, %b, %bend;", "\t@%pl bra DONE;"]
    stage_commit(L, NT, v2w=True)
    # header words of rows 2q (lane 8q) and 2q+1 (lane 8q+4) of each group
    L += [f"\tshfl.sync.idx.b32 %Hd{8*r+4*e+i}, {W(r,i)}, %sl{e}, 0x1f, 0xffffffff;" for r in range(RG) for e in range(2) for i in range(4)]
    # prefetch block b+1 while computing block b: the headers now, each qs pair right after it is unpacked below
    L += ["\tadd.u32 %t0, %b, 1;", "\tsetp.lt.u32 %pn, %t0, %bend;"] + [f"\tadd.u64 %hdr{r}, %hdr{r}, 4608;" for r in range(RG)]
    advance_act(L)
    for r in range(RG):
        L += wload_hdr(r)
    stage_load(L, NT, "%pn")
    for r in range(RG):
        for e in range(2):
            k = 2 * r + e
            L += [f"\tmov.b32 {{%hl, %hh}}, %Hd{4*k};", f"\tcvt.f32.f16 %de{k}, %hl;", f"\tcvt.f32.f16 %dm{k}, %hh;", f"\tneg.f32 %dm{k}, %dm{k};"]
    for j in range(4):
        for r in range(RG):
            for e in range(2):   # %fr{4k..4k+3} = d*sc0, d*sc1, -dmin*m0, -dmin*m1 of row 8r + 2q + e
                k = 2 * r + e
                f = [f"%fr{4*k+i}" for i in range(4)]
                q4k_scales_u8(L, [f"%Hd{4*k+i}" for i in range(4)], j, f)
                L += [f"\tmul.f32 {f[0]}, {f[0]}, %de{k};", f"\tmul.f32 {f[1]}, {f[1]}, %de{k};",
                      f"\tmul.f32 {f[2]}, {f[2]}, %dm{k};", f"\tmul.f32 {f[3]}, {f[3]}, %dm{k};"]
        A = lambda r, i: f"%A{4*r+i}"
        for r in range(RG):
            L += [f"\tand.b32 {A(r,0)}, {W(r,4+2*j)}, 0x0F0F0F0F;", f"\tand.b32 {A(r,1)}, {W(r,5+2*j)}, 0x0F0F0F0F;",
                  f"\tshr.u32 {A(r,2)}, {W(r,4+2*j)}, 4;", f"\tand.b32 {A(r,2)}, {A(r,2)}, 0x0F0F0F0F;",
                  f"\tshr.u32 {A(r,3)}, {W(r,5+2*j)}, 4;", f"\tand.b32 {A(r,3)}, {A(r,3)}, 0x0F0F0F0F;"] + wload_qs(r, j)
        for t in range(NT):
            L += [f"\tld.shared.v4.u32 {{%B0, %B1, %B2, %B3}}, [%sxc+{8*t*XS + 16*j}];",
                  f"\tld.shared.v4.f32 {{%f4, %f5, %f6, %f7}}, [%ssc+{8*t*SS + 16*j}];"]
            mm = "\tmma.sync.aligned.m8n8k16.row.col.s32.s8.u8.s32 {{{c}}}, {{%B{k}}}, {{{a}}}, {{{z}}};"
            for r in range(RG):
                L += [mm.format(c="%c0, %c1", k=0, a=A(r,0), z="%mg, %mg"), mm.format(c="%c0, %c1", k=1, a=A(r,1), z="%c0, %c1"),
                      mm.format(c="%c2, %c3", k=2, a=A(r,2), z="%mg, %mg"), mm.format(c="%c2, %c3", k=3, a=A(r,3), z="%c2, %c3")]
                for e in range(2):
                    f0, f1, f2, f3 = (f"%fr{4*(2*r+e)+i}" for i in range(4))
                    a = acc(r, t, e)
                    L += [*i2f("%f8", f"%c{e}", True), *i2f("%f9", f"%c{2+e}", True),
                          f"\tmul.f32 %f10, %f4, {f0};", f"\tmul.f32 %f11, %f5, {f1};",
                          f"\tfma.rn.f32 {a}, %f10, %f8, {a};", f"\tfma.rn.f32 {a}, %f11, %f9, {a};",
                          f"\tfma.rn.f32 {a}, {f2}, %f6, {a};", f"\tfma.rn.f32 {a}, {f3}, %f7, {a};"]
    L += ["\tadd.u32 %b, %b, 1;", "\tbra.uni LOOP;"]
    if gu: epilogue_gu(L, NT)
    else: epilogue(L, NT, True, RG)
    return L


def epilogue_gu(L, NT):
    """No split (gate/up are 12288 x 4096: split_for gives 1). Lane (g,q) holds gate and up of token 8t+g, row rowq+e.
    h = silu(g) * u with q8_act op 1's instructions goes through the (now idle) activation tile, [token][64 rows] f32;
    then warp w quantizes (token, 32-row block) pairs w, w+8, ...: lane = row in the block, q8_act's instructions
    (amax by butterfly, d = amax/127, q = rni(h * 127/amax), s = d * sum q). Token t's h goes to y + t*rows, its d and
    s to hd/hs + (t*rows + row)/32 floats: what the separate gate GEMM + up GEMM + q8_act write, bit for bit."""
    # %t1 = tile base, %t2 = rowl = rowq - cta*64 (= warp*8 + 2q)
    L += ["DONE:", "\tbar.sync 0;", "\tmov.u32 %t1, sx;", "\tmul.lo.u32 %t0, %cta, 64;", "\tsub.u32 %t2, %rowq, %t0;"]
    for t in range(NT):
        for e in range(2):
            gv, uv = acc(0, t, e), acc(1, t, e)
            L += [f"\tmul.f32 %f3, {gv}, 0fBFB8AA3B;", "\tex2.approx.ftz.f32 %f3, %f3;", "\tadd.f32 %f3, %f3, 0f3F800000;",
                  f"\tdiv.rn.f32 %f1, {gv}, %f3;", f"\tmul.f32 %f1, %f1, {uv};",
                  f"\tadd.u32 %t0, %g, {8*t};", "\tshl.b32 %t0, %t0, 6;", "\tadd.u32 %t0, %t0, %t2;", f"\tadd.u32 %t0, %t0, {e};",
                  "\tshl.b32 %t0, %t0, 2;", "\tadd.u32 %t0, %t0, %t1;", "\tst.shared.f32 [%t0], %f1;"]
    L += ["\tbar.sync 0;"]
    for i in range(2 * NT):   # pair p = warp + 8i: token p >> 1, block p & 1
        L += [f"\tadd.u32 %ci, %warp, {8*i};", "\tshr.u32 %t0, %ci, 1;", "\tand.b32 %ci, %ci, 1;",
              "\tshl.b32 %t2, %ci, 5;", "\tadd.u32 %t2, %t2, %lane;",                      # row within the CTA
              "\tshl.b32 %hi, %t0, 6;", "\tadd.u32 %hi, %hi, %t2;", "\tshl.b32 %hi, %hi, 2;", "\tadd.u32 %hi, %hi, %t1;",
              "\tld.shared.f32 %f1, [%hi];", "\tabs.f32 %f7, %f1;"]
        for k in (16, 8, 4, 2, 1):
            L += [f"\tshfl.sync.bfly.b32 %f8, %f7, {k}, 31, -1;", "\tmax.f32 %f7, %f7, %f8;"]
        L += ["\tdiv.rn.f32 %f9, %f7, 0f42FE0000;", "\tsetp.gt.f32 %p3, %f7, 0f00000000;", "\tdiv.rn.f32 %f10, 0f42FE0000, %f7;",
              "\tselp.f32 %f10, %f10, 0f00000000, %p3;", "\tmul.f32 %f11, %f1, %f10;", "\tcvt.rni.s32.f32 %lo, %f11;",
              "\tmul.lo.u32 %hi, %cta, 64;", "\tadd.u32 %t2, %t2, %hi;",                    # row
              "\tmad.lo.u32 %t0, %rows, %t0, %t2;", "\tcvt.u64.u32 %u64, %t0;", "\tadd.u64 %u64, %y, %u64;", "\tst.global.u8 [%u64], %lo;"]
        for k in (16, 8, 4, 2, 1):
            L += [f"\tshfl.sync.bfly.b32 %hi, %lo, {k}, 31, -1;", "\tadd.s32 %lo, %lo, %hi;"]
        L += ["\tsetp.ne.u32 %p2, %lane, 0;", f"\t@%p2 bra QG{i};", "\tshr.u32 %t0, %t0, 5;", "\tmul.wide.u32 %p0, %t0, 4;",
              "\tadd.u64 %u64, %hd, %p0;", "\tst.global.f32 [%u64], %f9;", "\tcvt.rn.f32.s32 %f2, %lo;", "\tmul.f32 %f2, %f2, %f9;",
              "\tadd.u64 %u64, %hs, %p0;", "\tst.global.f32 [%u64], %f2;", f"QG{i}:"]
    L += ["\tret;", "}", ""]


def gen_q6k(NT):
    """swap (default): as in gen_q4k, lane (g,q) accumulates Y[token 8t+g][rows 2q, 2q+1]; one dx load per (t, sub-block)
    instead of one per (t, e), and the two rows' d and scales come from lanes 8q, 8q+4 by shfl once per block.
    Only for NT >= 4: per step at B = 16 the Q6_K GEMMs took 6354 us unswapped vs 6921 swapped, at B = 32 7678 vs 7170
    (18 ffn_down + 18 attn_v + output, test_gemm)."""
    swap = SWAP and NT >= 4
    L = header("gemm_q6k", NT, ["\t.reg .b64 %pql, %pqh, %psc, %pdd, %ro;",
                                "\t.reg .b32 %raw, %sgn, %W<17>, %Wc<17>, %Hd<10>, %sl<2>, %rowq;",
                                "\t.reg .f32 %dx<" + str(2 * NT) + ">, %fr<4>, %de<2>;"])
    prologue(L, NT, swap)
    L += ["\tmul.lo.u32 %t0, %rows, %nb;",
          "\tmul.wide.u32 %p0, %t0, 128;", "\tadd.u64 %pqh, %w, %p0;",
          "\tmul.wide.u32 %p0, %t0, 64;", "\tadd.u64 %psc, %pqh, %p0;",
          "\tmul.wide.u32 %p0, %t0, 16;", "\tadd.u64 %pdd, %psc, %p0;",
          # interleaved planes (tools/gen_ord.py): unit u = (row>>5)*nb + b; ql u*4096, qh u*2048, scales u*512 (+ r*16),
          # d u*64 + r*2; this lane's ql/qh word is at 4q in chunk 4h+k / 2h+k'
          "\tshr.u32 %t1, %row, 5;", "\tmul.lo.u32 %t1, %t1, %nb;", "\tadd.u32 %t1, %t1, %b0;",
          "\tand.b32 %t2, %row, 31;", "\tshl.b32 %t2, %t2, 4;", "\tcvt.u64.u32 %ro, %t2;",
          "\tshl.b32 %t2, %q, 2;", "\tcvt.u64.u32 %p1, %t2;", "\tadd.u64 %p1, %p1, %ro;",
          "\tmul.wide.u32 %p0, %t1, 4096;", "\tadd.u64 %pql, %w, %p0;", "\tadd.u64 %pql, %pql, %p1;",
          "\tmul.wide.u32 %p0, %t1, 2048;", "\tadd.u64 %pqh, %pqh, %p0;", "\tadd.u64 %pqh, %pqh, %p1;",
          "\tmul.wide.u32 %p0, %t1, 512;", "\tadd.u64 %psc, %psc, %p0;", "\tadd.u64 %psc, %psc, %ro;",
          "\tmul.wide.u32 %p0, %t1, 64;", "\tadd.u64 %pdd, %pdd, %p0;", "\tshr.u64 %ro, %ro, 3;", "\tadd.u64 %pdd, %pdd, %ro;",
          "\tsetp.lt.u32 %pn, %b0, %bend;",
          "\tsub.u32 %rowq, %row, %g;", "\tshl.b32 %t1, %q, 1;", "\tadd.u32 %rowq, %rowq, %t1;",
          "\tshl.b32 %sl0, %q, 3;", "\tadd.u32 %sl1, %sl0, 4;"]
    def wload():   # W0 = d (u16), W1..W4 = 16 scales, W5..W12 = ql words, W13..W16 = qh words
        out = ["\t@%pn ld.global.nc.u16 %W0, [%pdd];", "\t@%pn ld.global.nc.v4.u32 {%W1, %W2, %W3, %W4}, [%psc];"]
        for h in range(2):
            out += [f"\t@%pn ld.global.nc.u32 %W{5+4*h+k}, [%pql+{512*(4*h+k)}];" for k in range(4)]
            out += [f"\t@%pn ld.global.nc.u32 %W{13+2*h+k}, [%pqh+{512*(2*h+k)}];" for k in range(2)]
        return out
    L += wload()
    stage_load(L, NT, "%pn")
    L += ["\tmov.u32 %b, %b0;", "LOOP:", "\tsetp.ge.u32 %pl, %b, %bend;", "\t@%pl bra DONE;"]
    stage_commit(L, NT)
    if swap:   # d + scales of rows 2q (lane 8q) and 2q+1 (lane 8q+4)
        L += [f"\tshfl.sync.idx.b32 %Hd{5*e+i}, %W{i}, %sl{e}, 0x1f, 0xffffffff;" for e in range(2) for i in range(5)]
    L += [f"\tmov.b32 %Wc{i}, %W{i};" for i in range(5 if swap else 0, 17)]
    L += ["\tadd.u32 %t0, %b, 1;", "\tsetp.lt.u32 %pn, %t0, %bend;",
          "\tadd.u64 %pql, %pql, 4096;", "\tadd.u64 %pqh, %pqh, 2048;", "\tadd.u64 %psc, %psc, 512;", "\tadd.u64 %pdd, %pdd, 64;"]
    advance_act(L)
    L += wload()
    stage_load(L, NT, "%pn")
    if swap:
        for e in range(2):
            L += [f"\tcvt.u16.u32 %hl, %Hd{5*e};", f"\tcvt.f32.f16 %de{e}, %hl;"]
    else:
        L += ["\tcvt.u16.u32 %hl, %Wc0;", "\tcvt.f32.f16 %d, %hl;"]
    for h in range(2):
        qa = [f"%Wc{5+4*h}", f"%Wc{6+4*h}"]; qb = [f"%Wc{7+4*h}", f"%Wc{8+4*h}"]; qh = [f"%Wc{13+2*h}", f"%Wc{14+2*h}"]
        for qd in range(4):
            sb = 4 * h + qd                     # 32-weight sub-block -> scale tile float 4*(sb>>1) + (sb&1)
            for t in range(NT):
                for e in range(1 if swap else 2):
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
            if swap:
                for e in range(2):
                    L += [f"\tbfe.s32 %t0, %Hd{5*e + 1 + si0 // 4}, {8*(si0 % 4)}, 8;", f"\tcvt.rn.f32.s32 %fr{2*e}, %t0;",
                          f"\tmul.f32 %fr{2*e}, %fr{2*e}, %de{e};",
                          f"\tbfe.s32 %t0, %Hd{5*e + 1 + si1 // 4}, {8*(si1 % 4)}, 8;", f"\tcvt.rn.f32.s32 %fr{2*e+1}, %t0;",
                          f"\tmul.f32 %fr{2*e+1}, %fr{2*e+1}, %de{e};"]
            else:
                L += [f"\tbfe.s32 %t0, %Wc{1 + si0 // 4}, {8*(si0 % 4)}, 8;", "\tcvt.rn.f32.s32 %f0, %t0;", "\tmul.f32 %f0, %f0, %d;",
                      f"\tbfe.s32 %t0, %Wc{1 + si1 // 4}, {8*(si1 % 4)}, 8;", "\tcvt.rn.f32.s32 %f1, %t0;", "\tmul.f32 %f1, %f1, %d;"]
            c0 = 8 * h + 2 * qd                 # 16-byte chunk of s=0 (s=1 is the next word)
            for t in range(NT):
                fa, fb = ("%B0", "%A0"), ("%B1", "%A1")
                if not swap: fa, fb = fa[::-1], fb[::-1]
                L += [f"\tld.shared.v2.u32 {{%B0, %B1}}, [%sxc+{8*t*XS + 4*c0}];",
                      f"\tmma.sync.aligned.m8n8k16.row.col.s32.s8.s8.s32 {{%c0, %c1}}, {{{fa[0]}}}, {{{fa[1]}}}, {{%zero, %zero}};",
                      f"\tmma.sync.aligned.m8n8k16.row.col.s32.s8.s8.s32 {{%c2, %c3}}, {{{fb[0]}}}, {{{fb[1]}}}, {{%zero, %zero}};"]
                for e in range(2):
                    f0, f1, dx = (f"%fr{2*e}", f"%fr{2*e+1}", f"%dx{2*t}") if swap else ("%f0", "%f1", f"%dx{2*t+e}")
                    L += [*i2f("%f8", f"%c{e}"), *i2f("%f9", f"%c{2+e}"),
                          f"\tmul.f32 %f8, %f8, {f0};", f"\tfma.rn.f32 %f8, %f9, {f1}, %f8;",
                          f"\tfma.rn.f32 %a{t}_{e}, %f8, {dx}, %a{t}_{e};"]
    L += ["\tadd.u32 %b, %b, 1;", "\tbra.uni LOOP;"]
    epilogue(L, NT, swap)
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
    for nt in (1, 2, 4):   # 64 tokens run as two 32-token launches (k_gemm): faster than NT = 8, which is not built
        out += gen_q4k(nt) + gen_q6k(nt)
    for nt in (1, 2, 4):   # NT = 8 with two row groups would spill
        out += gen_q4k(nt, gu=True)
    open(OUT, "w").write("\n".join(out) + "\n")


if __name__ == "__main__":
    main()
