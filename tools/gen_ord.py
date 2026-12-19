#!/usr/bin/env python3
"""Emit src/kernels_mv.ptx: weight repacking and the matvecs for 1..4 tokens, summed in the int8 GEMM's float order.

Weight layout ("interleaved", made at upload by repack_q4k_il / repack_q6k_il): rows are grouped by 32; for group G and
block b, the unit u = G*nb + b holds the 32 rows' copies of that block chunk-major: 16-byte chunk c of row r is at
u*U + c*512 + r*16. Q4_K: U = 4608, chunk 0 = d, dmin, scales; chunks 1..8 = qs. Q6_K keeps four planes (ql | qh |
scales | d, each nbk = rows*nb blocks): ql U = 4096 (8 chunks), qh U = 2048 (4 chunks), scales U = 512 (1 chunk),
d U = 64 (r*2). A warp's 16-byte loads then cover 512 contiguous bytes in the lane-per-row matvecs below, and the
GEMM's 8-row fragments 128 contiguous bytes.

The batched GEMM (tools/gen_mma.py) computes, for every output (row, token) and split-K slice, one fp32 chain over the
slice's blocks, and splitk_reduce adds the slices in order:
  Q4_K, j = 0..3:  a = fma(dx[2j]*(d*sc0), isum0, a); a = fma(dx[2j+1]*(d*sc1), isum1, a);
                   a = fma((-dmin)*m0, xs[2j], a);    a = fma((-dmin)*m1, xs[2j+1], a)
  Q6_K, sub-block sb = 4h + qd:  t = isum_lo*(d*sc[2sb']); t = fma(isum_hi, d*sc[2sb'+1], t); a = fma(t, dx[sb], a)
(isum = exact integer dot product). ordmv_* give each row to one lane and run the same chain for T tokens, so
single-stream, small batches and the GEMM produce the same bits for the same activations. CTA = 128 lanes = 128 rows,
grid.y = split; the slice's activations are staged in shared memory and read as broadcasts.
"""
import os

OUT = os.environ.get("OUT") or os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "src", "kernels_mv.ptx")
KMAX = 16   # blocks per split-K slice (cu.c split_for keeps kc <= 16)


def q4k_scales_u8(L, H, j, f):
    """f[0..3] = float(sc[2j]), float(sc[2j+1]), float(m[2j]), float(m[2j+1]), exactly (as gen_mma.q4k_scales_u8): the
    scales of sub-blocks 0..3 or 4..7 as one word of clean bytes, each converted by one byte-selecting I2F.U8"""
    if j < 2:
        L += [f"\tand.b32 %sc0, {H[1]}, 0x3F3F3F3F;", f"\tand.b32 %m0, {H[2]}, 0x3F3F3F3F;"]
    else:
        L += [f"\tand.b32 %sc0, {H[3]}, 0x0F0F0F0F;", f"\tshr.u32 %by1, {H[1]}, 2;", "\tand.b32 %by1, %by1, 0x30303030;",
              "\tor.b32 %sc0, %sc0, %by1;",
              f"\tshr.u32 %m0, {H[3]}, 4;", "\tand.b32 %m0, %m0, 0x0F0F0F0F;", f"\tshr.u32 %by2, {H[2]}, 2;",
              "\tand.b32 %by2, %by2, 0x30303030;", "\tor.b32 %m0, %m0, %by2;"]
    for i, (w, b) in enumerate((("%sc0", 2 * j % 4), ("%sc0", 2 * j % 4 + 1), ("%m0", 2 * j % 4), ("%m0", 2 * j % 4 + 1))):
        if b: L += [f"\tshr.u32 %by0, {w}, {8*b};", f"\tcvt.rn.f32.u8 {f[i]}, %by0;"]
        else: L += [f"\tcvt.rn.f32.u8 {f[i]}, {w};"]

MSEG = 3   # segments of the multi-matrix variant


def head(name, T, regs, multi=False, typed=False, gu=False, norm=False):
    """norm: the activations are rmsnorm_q8(x, nw, eps) computed by every CTA from the f32 x (p_xq = x, token stride
    nb*256 floats; p_xd = nw; p_eps), only the CTA's K-slice quantized, into the same shared-memory staging"""
    if not multi:
        P = ["\t.param .u64 p_w, .param .u64 p_xq, .param .u64 p_xd, .param .u64 p_xs, .param .u64 p_y,",
             "\t.param .u32 p_rows, .param .u32 p_nb, .param .u32 p_acc, .param .u32 p_kc, .param .u64 p_ws, .param .u64 p_cnt"
             + (", .param .u64 p_wu, .param .u64 p_hd, .param .u64 p_hs)" if gu else ")")]
    else:   # MSEG matrices with the same x: segment s = (w, y, ws, cnt, rows, kc, nsplit, row blocks); CTAs of s follow s-1's
        P = ["\t.param .u64 p_xq, .param .u64 p_xd, .param .u64 p_xs, .param .u32 p_nb, .param .u32 p_acc,"]
        P += [f"\t.param .u64 p_w{g}, .param .u64 p_y{g}, .param .u64 p_ws{g}, .param .u64 p_cnt{g}, .param .u32 p_rows{g}, "
              f".param .u32 p_kc{g}, .param .u32 p_ny{g}, .param .u32 p_nrb{g}" + (f", .param .u32 p_ty{g}" if typed else "")
              + ("," if g < MSEG - 1 else ")") for g in range(MSEG)]
    if norm:
        P = [l.replace(".param .u64 p_xs", ".param .f32 p_eps") for l in P]
        regs = regs + ["\t.reg .f32 %eps, %nrm, %nv, %nwt, %na<8>, %nx<32>, %qv<4>, %qw<4>, %qa<4>, %qd<4>;",
                       "\t.reg .b32 %nq, %nt, %nb<4>, %qi<4>, %qs<4>;", "\t.reg .b64 %ad;", "\t.reg .pred %pu<4>;"]
    L = [f".visible .entry {name}_t{T}("] + P + ["{"] + (["\t.shared .align 4 .f32 sred[32];"] if norm else []) + [
         "\t.shared .u32 slast;",
         f"\t.shared .align 16 .b8 sx[{T*KMAX*256}];", f"\t.shared .align 16 .b8 sd[{T*KMAX*32}];", f"\t.shared .align 16 .b8 ss[{T*KMAX*32}];",
         "\t.reg .pred %p<4>;",
         "\t.reg .b64 %w, %xq, %xd, %xs, %y, %t64, %u64, %ws, %cnt;",
         "\t.reg .b32 %cx, %cy, %ny, %nrb, %ty;", "\t.reg .pred %pq6;",
         "\t.reg .b32 %rows, %nb, %accf, %kc, %b0, %bend, %nk, %tx, %row, %i, %k, %t0, %t1, %t2, %ci, %ch, %lo, %hi, %raw, %sgn,"
         " %sxk, %sdk, %ssk, %K, %tok;",
         "\t.reg .b32 %X<16>;",
         "\t.reg .f32 %d, %dm, %f<12>, %dx<2>, %xs<2>;",
         "\t.reg .f32 " + ", ".join(f"%a{t}" for t in range(T)) + ";",
         "\t.reg .b16 %hl, %hh;"] + regs
    L += ["\tld.param.u64 %xq, [p_xq];", "\tld.param.u64 %xd, [p_xd];",
          "\tld.param.f32 %eps, [p_eps];" if norm else "\tld.param.u64 %xs, [p_xs];",
          "\tld.param.u32 %nb, [p_nb];", "\tld.param.u32 %accf, [p_acc];"]
    if not multi:
        L += ["\tld.param.u64 %w, [p_w];", "\tld.param.u64 %y, [p_y];", "\tld.param.u32 %rows, [p_rows];", "\tld.param.u32 %kc, [p_kc];",
              "\tld.param.u64 %ws, [p_ws];", "\tld.param.u64 %cnt, [p_cnt];",
              "\tmov.u32 %cx, %ctaid.x;", "\tmov.u32 %cy, %ctaid.y;", "\tmov.u32 %ny, %nctaid.y;"]
    else:   # %i = CTA index within its segment; segment parameters by predicated loads
        L += ["\tmov.u32 %i, %ctaid.x;", "\tsetp.eq.u32 %p1, 1, 1;"]
        for g in range(MSEG):
            pr = "" if g == 0 else "@%p1 "
            if g:
                L += ["\tmul.lo.u32 %t0, %ny, %nrb;", "\tsetp.ge.u32 %p1, %i, %t0;", "\t@%p1 sub.u32 %i, %i, %t0;"]
            L += [f"\t{pr}ld.param.u64 %w, [p_w{g}];", f"\t{pr}ld.param.u64 %y, [p_y{g}];", f"\t{pr}ld.param.u64 %ws, [p_ws{g}];",
                  f"\t{pr}ld.param.u64 %cnt, [p_cnt{g}];", f"\t{pr}ld.param.u32 %rows, [p_rows{g}];", f"\t{pr}ld.param.u32 %kc, [p_kc{g}];",
                  f"\t{pr}ld.param.u32 %ny, [p_ny{g}];", f"\t{pr}ld.param.u32 %nrb, [p_nrb{g}];"]
            if typed:
                L += [f"\t{pr}ld.param.u32 %ty, [p_ty{g}];"]
        L += ["\trem.u32 %cx, %i, %nrb;", "\tdiv.u32 %cy, %i, %nrb;"]
    L += ["\tshl.b32 %K, %nb, 8;",
          "\tmov.u32 %b0, %cy;", "\tmul.lo.u32 %b0, %b0, %kc;", "\tadd.u32 %bend, %b0, %kc;", "\tmin.u32 %bend, %bend, %nb;",
          "\tsub.u32 %nk, %bend, %b0;", "\tmov.u32 %tx, %tid.x;", "\tmov.u32 %row, %cx;", "\tshl.b32 %row, %row, 7;",
          "\tadd.u32 %row, %row, %tx;"]
    if norm:
        L += norm_stage(T)
    # stage x (nk*256 bytes per token), dx and xs (nk*32 bytes per token) of this slice: token t at sx + t*KMAX*256 ...
    for t in (range(0) if norm else range(T)):
        L += ["\tshl.b32 %t1, %nk, 4;", "\tmov.u32 %i, %tx;",
              f"SX{t}:", "\tsetp.ge.u32 %p1, %i, %t1;", f"\t@%p1 bra SD{t};",
              f"\tmul.lo.u32 %t0, %K, {t};", "\tshl.b32 %t2, %b0, 8;", "\tadd.u32 %t0, %t0, %t2;",
              "\tshl.b32 %ci, %i, 4;", "\tadd.u32 %t0, %t0, %ci;", "\tcvt.u64.u32 %t64, %t0;", "\tadd.u64 %t64, %xq, %t64;",
              "\tld.global.nc.v4.u32 {%X0, %X1, %X2, %X3}, [%t64];", "\tmov.u32 %t0, sx;", f"\tadd.u32 %t0, %t0, {t*KMAX*256};",
              "\tadd.u32 %t0, %t0, %ci;", "\tst.shared.v4.u32 [%t0], {%X0, %X1, %X2, %X3};", "\tadd.u32 %i, %i, 128;", f"\tbra.uni SX{t};",
              f"SD{t}:", "\tshl.b32 %t1, %nk, 1;", "\tsetp.ge.u32 %p1, %tx, %t1;", f"\t@%p1 bra SE{t};",
              f"\tmul.lo.u32 %t0, %nb, {32*t};", "\tshl.b32 %t2, %b0, 5;", "\tadd.u32 %t0, %t0, %t2;",
              "\tshl.b32 %ci, %tx, 4;", "\tadd.u32 %t0, %t0, %ci;", "\tcvt.u64.u32 %t64, %t0;",
              "\tadd.u64 %u64, %xd, %t64;", "\tld.global.nc.v4.u32 {%X0, %X1, %X2, %X3}, [%u64];",
              "\tmov.u32 %t0, sd;", f"\tadd.u32 %t0, %t0, {t*KMAX*32};", "\tadd.u32 %t0, %t0, %ci;", "\tst.shared.v4.u32 [%t0], {%X0, %X1, %X2, %X3};",
              "\tadd.u64 %u64, %xs, %t64;", "\tld.global.nc.v4.u32 {%X0, %X1, %X2, %X3}, [%u64];",
              "\tmov.u32 %t0, ss;", f"\tadd.u32 %t0, %t0, {t*KMAX*32};", "\tadd.u32 %t0, %t0, %ci;", "\tst.shared.v4.u32 [%t0], {%X0, %X1, %X2, %X3};",
              f"SE{t}:"]
    L += ["\tbar.sync 0;", "\tshr.u32 %t0, %row, 5;", "\tmul.lo.u32 %t0, %t0, %nb;", "\tadd.u32 %t0, %t0, %b0;",   # %t0 = unit u
          "\tand.b32 %t2, %row, 31;", "\tshl.b32 %t2, %t2, 4;"]   # %t2 = r*16
    L += [f"\tmov.f32 %a{t}, 0f00000000;" for t in range(T)]
    return L


def norm_stage(T):
    """rmsnorm_q8 (src/kernels.ptx, one CTA of 1024 threads) emulated by 128 threads, bit for bit: thread l runs the fma
    chains of virtual threads l + 128m (m < 8; elements vt + 1024k < n), whose lanes are l's lane, so the warp
    butterflies are the original's; sred[virtual warp] then gets the same butterfly in every warp, k = rcp.rn(sqrt.rn(
    sum / n + eps)); v = (x * k) * w and the q8 of the CTA's blocks b0..bend-1 go to sx/sd/ss as the staging does."""
    L = ["\tand.b32 %ci, %tx, 31;", "\tshr.u32 %nt, %tx, 5;"]
    for t in range(T):
        L += [f"\tmul.lo.u32 %t0, %K, {4*t};", "\tcvt.u64.u32 %t64, %t0;", "\tadd.u64 %u64, %xq, %t64;"]   # x row of token t
        L += [f"\tmov.f32 %na{m}, 0f00000000;" for m in range(8)]
        # all 32 loads first (independent), then the chains in the original order; n = %K <= 4096, n % 1024 == 0 is not
        # assumed: element vt + 1024k exists iff < n (predicated as in rmsnorm_q8)
        L += ["\tmul.wide.u32 %t64, %tx, 4;", "\tadd.u64 %t64, %u64, %t64;"]
        for m in range(8):
            for k in range(4):
                L += [f"\tmov.f32 %nx{8*k+m}, 0f00000000;", f"\tadd.u32 %t0, %tx, {128*m + 1024*k};", "\tsetp.lt.u32 %p1, %t0, %K;",
                      f"\t@%p1 ld.global.f32 %nx{8*k+m}, [%t64+{4*(128*m + 1024*k)}];"]
        for m in range(8):
            for k in range(4):
                L += [f"\tadd.u32 %t0, %tx, {128*m + 1024*k};", "\tsetp.lt.u32 %p1, %t0, %K;",
                      f"\t@%p1 fma.rn.f32 %na{m}, %nx{8*k+m}, %nx{8*k+m}, %na{m};"]
        for m in range(8):
            for b in (16, 8, 4, 2, 1):
                L += [f"\tshfl.sync.bfly.b32 %nv, %na{m}, {b}, 31, -1;", f"\tadd.f32 %na{m}, %na{m}, %nv;"]
        L += ["\tsetp.eq.u32 %p2, %ci, 0;"]
        for m in range(8):
            L += [f"\tadd.u32 %t0, %nt, {4*m};", "\tshl.b32 %t0, %t0, 2;", "\tmov.u32 %t1, sred;", "\tadd.u32 %t0, %t0, %t1;",
                  f"\t@%p2 st.shared.f32 [%t0], %na{m};"]
        L += ["\tbar.sync 0;", "\tshl.b32 %t0, %ci, 2;", "\tmov.u32 %t1, sred;", "\tadd.u32 %t0, %t0, %t1;", "\tld.shared.f32 %nrm, [%t0];"]
        for b in (16, 8, 4, 2, 1):
            L += [f"\tshfl.sync.bfly.b32 %nv, %nrm, {b}, 31, -1;", "\tadd.f32 %nrm, %nrm, %nv;"]
        L += ["\tcvt.rn.f32.u32 %nv, %K;", "\tdiv.rn.f32 %nrm, %nrm, %nv;", "\tadd.f32 %nrm, %nrm, %eps;", "\tsqrt.rn.f32 %nrm, %nrm;",
              "\trcp.rn.f32 %nrm, %nrm;", "\tbar.sync 0;"]
        # q8 blocks i of the slice (element b0*256 + i*32 + lane): warp nt takes i = nt + 4j; U = 4 blocks per pass, computed
        # on min(i, nq - 1) (warp-uniform) with predicated stores, so the shuffles always run on the full warp
        L += ["\tshl.b32 %nq, %nk, 3;", "\tsub.u32 %t2, %nq, 1;", "\tmov.u32 %i, %nt;", f"NQ{t}:", "\tsetp.ge.u32 %p1, %i, %nq;", f"\t@%p1 bra NE{t};"]
        for u in range(4):
            L += [f"\tadd.u32 %nb{u}, %i, {4*u};", f"\tmin.u32 %nb{u}, %nb{u}, %t2;",
                  "\tshl.b32 %t0, %b0, 8;", f"\tshl.b32 %t1, %nb{u}, 5;", "\tadd.u32 %t0, %t0, %t1;", "\tadd.u32 %t0, %t0, %ci;",
                  "\tmul.wide.u32 %t64, %t0, 4;", "\tadd.u64 %ad, %u64, %t64;", f"\tld.global.f32 %qv{u}, [%ad];",
                  "\tadd.u64 %ad, %xd, %t64;", f"\tld.global.nc.f32 %qw{u}, [%ad];"]
        for u in range(4):
            L += [f"\tmul.f32 %qv{u}, %qv{u}, %nrm;", f"\tmul.f32 %qv{u}, %qv{u}, %qw{u};", f"\tabs.f32 %qa{u}, %qv{u};"]
        for b in (16, 8, 4, 2, 1):
            for u in range(4):
                L += [f"\tshfl.sync.bfly.b32 %qw{u}, %qa{u}, {b}, 31, -1;", f"\tmax.f32 %qa{u}, %qa{u}, %qw{u};"]
        for u in range(4):
            L += [f"\tdiv.rn.f32 %qd{u}, %qa{u}, 0f42FE0000;", f"\tsetp.gt.f32 %p3, %qa{u}, 0f00000000;", f"\tdiv.rn.f32 %qw{u}, 0f42FE0000, %qa{u};",
                  f"\tselp.f32 %qw{u}, %qw{u}, 0f00000000, %p3;", f"\tmul.f32 %qw{u}, %qv{u}, %qw{u};", f"\tcvt.rni.s32.f32 %qi{u}, %qw{u};"]
        for u in range(4):
            L += [f"\tadd.u32 %t0, %i, {4*u};", f"\tsetp.lt.u32 %pu{u}, %t0, %nq;",
                  f"\tshl.b32 %t0, %nb{u}, 5;", "\tadd.u32 %t0, %t0, %ci;", "\tmov.u32 %t1, sx;", f"\tadd.u32 %t1, %t1, {t*KMAX*256};",
                  "\tadd.u32 %t0, %t0, %t1;", f"\t@%pu{u} st.shared.u8 [%t0], %qi{u};"]
        for b in (16, 8, 4, 2, 1):
            for u in range(4):
                L += [f"\tshfl.sync.bfly.b32 %qs{u}, %qi{u}, {b}, 31, -1;", f"\tadd.s32 %qi{u}, %qi{u}, %qs{u};"]
        L += ["\tsetp.eq.u32 %p2, %ci, 0;"]
        for u in range(4):
            L += [f"\tand.pred %p3, %pu{u}, %p2;", f"\tshl.b32 %t0, %nb{u}, 2;",
                  "\tmov.u32 %t1, sd;", f"\tadd.u32 %t1, %t1, {t*KMAX*32};", "\tadd.u32 %t1, %t1, %t0;", f"\t@%p3 st.shared.f32 [%t1], %qd{u};",
                  f"\tcvt.rn.f32.s32 %qw{u}, %qi{u};", f"\tmul.f32 %qw{u}, %qw{u}, %qd{u};",
                  "\tmov.u32 %t1, ss;", f"\tadd.u32 %t1, %t1, {t*KMAX*32};", "\tadd.u32 %t1, %t1, %t0;", f"\t@%p3 st.shared.f32 [%t1], %qw{u};"]
        L += ["\tadd.u32 %i, %i, 16;", f"\tbra.uni NQ{t};", f"NE{t}:"]
    return L


def tail(L, T):
    """No split: y (+)= a. Split-K (gridDim.y > 1): the partial goes to the workspace, slice ctaid.y, token t at
    ws[(slice*T + t)*rows + row] (as the GEMM); the last CTA of the row block to finish (counter cnt[ctaid.x], reset by
    it) then sums the slices exactly like splitk_reduce: f = 0; f += ws[slice] in slice order; f += y if acc."""
    L += ["EPI:", "\tsetp.ne.u32 %p1, %accf, 0;", "\tsetp.gt.u32 %p3, %ny, 1;", "\t@%p3 bra SPLIT;"]
    for t in range(T):
        L += [f"\tmad.lo.u32 %t0, %rows, {t}, %row;", "\tmul.wide.u32 %t64, %t0, 4;", "\tadd.u64 %t64, %y, %t64;",
              "\t@%p1 ld.global.f32 %f0, [%t64];", f"\t@%p1 add.f32 %a{t}, %a{t}, %f0;", f"\tst.global.f32 [%t64], %a{t};"]
    L += ["\tbra.uni DONE;", "SPLIT:", f"\tmul.lo.u32 %t1, %cy, {T};"]
    for t in range(T):
        L += [f"\tadd.u32 %t0, %t1, {t};", "\tmad.lo.u32 %t0, %t0, %rows, %row;", "\tmul.wide.u32 %t64, %t0, 4;",
              "\tadd.u64 %t64, %ws, %t64;", f"\tst.global.f32 [%t64], %a{t};"]
    L += ["\tmembar.gl;", "\tbar.sync 0;", "\tsetp.eq.u32 %p2, %tx, 0;", "\t@!%p2 bra WAIT;",
          "\tmul.wide.u32 %t64, %cx, 4;", "\tadd.u64 %t64, %cnt, %t64;",
          "\tatom.global.add.u32 %t2, [%t64], 1;", "\tsub.u32 %t0, %ny, 1;",
          "\tsetp.eq.u32 %p2, %t2, %t0;", "\tselp.u32 %t2, 1, 0, %p2;", "\t@%p2 st.global.u32 [%t64], 0;",
          "\tst.shared.u32 [slast], %t2;",
          "WAIT:", "\tbar.sync 0;", "\tld.shared.u32 %t2, [slast];", "\tsetp.eq.u32 %p2, %t2, 0;", "\t@%p2 bra DONE;",
          "\tmembar.gl;", "\tmov.u32 %t2, %ny;"]
    for t in range(T):
        L += ["\tmov.f32 %f0, 0f00000000;", "\tmov.u32 %i, 0;", f"RED{t}:",
              f"\tmad.lo.u32 %t0, %i, {T}, {t};", "\tmad.lo.u32 %t0, %t0, %rows, %row;", "\tmul.wide.u32 %t64, %t0, 4;",
              "\tadd.u64 %t64, %ws, %t64;", "\tld.global.cg.f32 %f1, [%t64];", "\tadd.f32 %f0, %f0, %f1;",
              "\tadd.u32 %i, %i, 1;", "\tsetp.lt.u32 %p2, %i, %t2;", f"\t@%p2 bra RED{t};",
              f"\tmad.lo.u32 %t0, %rows, {t}, %row;", "\tmul.wide.u32 %t64, %t0, 4;", "\tadd.u64 %t64, %y, %t64;",
              "\t@%p1 ld.global.f32 %f1, [%t64];", "\t@%p1 add.f32 %f0, %f0, %f1;", "\tst.global.f32 [%t64], %f0;"]
    L += ["DONE:", "\tret;", "}", ""]


def stage_ptrs(L, t):
    """%sxk/%sdk/%ssk -> token t's activations of block k (k in %k)"""
    L += ["\tmov.u32 %sxk, sx;", "\tshl.b32 %ci, %k, 8;", "\tadd.u32 %sxk, %sxk, %ci;", f"\tadd.u32 %sxk, %sxk, {t*KMAX*256};",
          "\tshl.b32 %ci, %k, 5;", "\tmov.u32 %sdk, sd;", "\tadd.u32 %sdk, %sdk, %ci;", f"\tadd.u32 %sdk, %sdk, {t*KMAX*32};",
          "\tmov.u32 %ssk, ss;", "\tadd.u32 %ssk, %ssk, %ci;", f"\tadd.u32 %ssk, %ssk, {t*KMAX*32};"]


Q4_REGS = ["\t.reg .b64 %pw;", "\t.reg .b32 %sc<2>, %m<2>, %by<3>, %H<4>, %Q<32>, %N<36>, %QL<8>, %QH<8>;"]
Q6_REGS = ["\t.reg .b64 %pql, %pqh, %psc, %pdd;",
           "\t.reg .b32 %NL<32>, %NH<16>, %NS<4>, %ND, %CL<32>, %CH<16>, %CS<4>, %CD, %A<8>, %c<2>;"]


def body(L, hlen, tag):
    """the main loop of a generated kernel (between its head and EPI), LOOP renamed to LOOP<tag>"""
    out = L[hlen:L.index("EPI:")]
    return [l.replace("LOOP", "LOOP" + tag) for l in out]


def gen_mix(T, norm=False):
    """ordmv_mix: MSEG matrices on the same q8 x in one launch (head(multi=True)), with p_ty<g> (0 Q4_K, 1 Q6_K) per
    segment selecting the Q4_K or the Q6_K loop: q, k and v of a layer whatever v's type. ordmv_mixn (T = 1 only):
    the same on rmsnorm_q8(x, nw, eps), every CTA normalizing x itself (head norm); for T > 1 the per-token prologue
    cost more than one rmsnorm_q8 launch and ~25 KB of code per token."""
    L = head("ordmv_mixn" if norm else "ordmv_mix", T, Q4_REGS + Q6_REGS, multi=True, typed=True, norm=norm)
    L += ["\tsetp.ne.u32 %pq6, %ty, 0;", "\t@%pq6 bra Q6B;"]
    L += body(gen_q4k(T), len(head("x", T, Q4_REGS)), "4")
    L += ["Q6B:"] + body(gen_q6k(T), len(head("x", T, Q6_REGS)), "6")
    tail(L, T)
    return L


def gen_gu(T, norm=False):
    """ordmv_gu(wg, xq, xd, xs, hq, F, nb, 0, kc = nb, 0, 0, wu, hd, hs): no split; a CTA runs the Q4_K loop for its 128
    gate rows, then for the same 128 up rows (same float chains as ordmv_q4k), then h = silu(g) * u quantized to q8
    with q8_act op 1's exact instructions: a warp's 32 lanes are one 32-element q8 block. Token t's h goes to
    hq + t*F, hd/hs + t*F/32 floats. x must not alias hq (the CTAs that still stage x would read h). ordmv_gun (norm,
    T = 1) normalizes x itself, like ordmv_mixn: on the 8B (dim 4,096) that is slower than rmsnorm_q8 + this kernel
    (80.1 -> 79.2 tok/s: every CTA of a split-1 matrix quantizes all of x), on the 0.6B draft (dim 1,024) faster (545 ->
    566 tok/s), so the engine uses it up to dim 1,024 (QE_GUNORM)."""
    L = head("ordmv_gun" if norm else "ordmv_gu", T, Q4_REGS + ["\t.reg .b64 %wu, %hd, %hs;", "\t.reg .f32 " + ", ".join(f"%g{t}" for t in range(T)) + ";"],
             gu=True, norm=norm)
    L += ["\tld.param.u64 %wu, [p_wu];", "\tld.param.u64 %hd, [p_hd];", "\tld.param.u64 %hs, [p_hs];"]
    hl = len(head("x", T, Q4_REGS))
    L += [l.replace("bra EPI", "bra MID") for l in body(gen_q4k(T), hl, "G")]
    L += ["MID:"] + [f"\tmov.f32 %g{t}, %a{t};" for t in range(T)] + [f"\tmov.f32 %a{t}, 0f00000000;" for t in range(T)]
    L += ["\tmov.u64 %w, %wu;", "\tshr.u32 %t0, %row, 5;", "\tmul.lo.u32 %t0, %t0, %nb;", "\tadd.u32 %t0, %t0, %b0;",
          "\tand.b32 %t2, %row, 31;", "\tshl.b32 %t2, %t2, 4;"]
    L += body(gen_q4k(T), hl, "U")
    L += ["EPI:", "\tand.b32 %ci, %tx, 31;"]
    for t in range(T):
        L += [f"\tmul.f32 %f3, %g{t}, 0fBFB8AA3B;", "\tex2.approx.ftz.f32 %f3, %f3;", "\tadd.f32 %f3, %f3, 0f3F800000;",
              f"\tdiv.rn.f32 %f1, %g{t}, %f3;", f"\tmul.f32 %f1, %f1, %a{t};", "\tabs.f32 %f7, %f1;"]
        for k in (16, 8, 4, 2, 1):
            L += [f"\tshfl.sync.bfly.b32 %f8, %f7, {k}, 31, -1;", "\tmax.f32 %f7, %f7, %f8;"]
        L += ["\tdiv.rn.f32 %f9, %f7, 0f42FE0000;", "\tsetp.gt.f32 %p3, %f7, 0f00000000;", "\tdiv.rn.f32 %f10, 0f42FE0000, %f7;",
              "\tselp.f32 %f10, %f10, 0f00000000, %p3;", "\tmul.f32 %f11, %f1, %f10;", "\tcvt.rni.s32.f32 %lo, %f11;",
              f"\tmad.lo.u32 %t0, %rows, {t}, %row;", "\tcvt.u64.u32 %t64, %t0;", "\tadd.u64 %t64, %y, %t64;", "\tst.global.u8 [%t64], %lo;"]
        for k in (16, 8, 4, 2, 1):
            L += [f"\tshfl.sync.bfly.b32 %hi, %lo, {k}, 31, -1;", "\tadd.s32 %lo, %lo, %hi;"]
        L += ["\tsetp.ne.u32 %p2, %ci, 0;", f"\t@%p2 bra Q{t};", "\tshr.u32 %t0, %t0, 5;", "\tmul.wide.u32 %t64, %t0, 4;",
              "\tadd.u64 %u64, %hd, %t64;", "\tst.global.f32 [%u64], %f9;", "\tcvt.rn.f32.s32 %f2, %lo;", "\tmul.f32 %f2, %f2, %f9;",
              "\tadd.u64 %u64, %hs, %t64;", "\tst.global.f32 [%u64], %f2;", f"Q{t}:"]
    L += ["\tret;", "}", ""]
    return L


def gen_q4k(T):
    N = [f"%N{i}" for i in range(36)]
    C = [f"%H{i}" for i in range(4)] + [f"%Q{i}" for i in range(32)]
    L = head("ordmv_q4k", T, Q4_REGS)
    L += ["\tmul.wide.u32 %t64, %t0, 4608;", "\tadd.u64 %pw, %w, %t64;", "\tcvt.u64.u32 %t64, %t2;", "\tadd.u64 %pw, %pw, %t64;",
          "\tmov.u32 %k, 0;", "\tsetp.gt.u32 %p2, %nk, 0;"]
    def load(dst):   # the block at %pw (9 chunks), predicated on %p2
        return [f"\t@%p2 ld.global.nc.v4.u32 {{{dst[4*c]}, {dst[4*c+1]}, {dst[4*c+2]}, {dst[4*c+3]}}}, [%pw+{512*c}];" for c in range(9)]
    L += load(N)
    L += ["LOOP:", "\tsetp.ge.u32 %p1, %k, %nk;", "\t@%p1 bra EPI;"]
    L += [f"\tmov.b32 {c}, {n};" for c, n in zip(C, N)]
    L += ["\tadd.u64 %pw, %pw, 4608;", "\tadd.u32 %t0, %k, 1;", "\tsetp.lt.u32 %p2, %t0, %nk;"] + load(N)
    L += ["\tmov.b32 {%hl, %hh}, %H0;", "\tcvt.f32.f16 %d, %hl;", "\tcvt.f32.f16 %dm, %hh;", "\tneg.f32 %dm, %dm;"]
    for j in range(4):
        q4k_scales_u8(L, C[:4], j, ["%f0", "%f1", "%f2", "%f3"])
        L += ["\tmul.f32 %f0, %f0, %d;", "\tmul.f32 %f1, %f1, %d;", "\tmul.f32 %f2, %f2, %dm;", "\tmul.f32 %f3, %f3, %dm;"]
        for i in range(8):   # low nibbles: sub-block 2j (x 64j..64j+31), high: 2j+1 (x 64j+32..)
            L += [f"\tand.b32 %QL{i}, %Q{8*j+i}, 0x0F0F0F0F;", f"\tshr.u32 %QH{i}, %Q{8*j+i}, 4;", f"\tand.b32 %QH{i}, %QH{i}, 0x0F0F0F0F;"]
        for t in range(T):
            stage_ptrs(L, t)
            for h in range(4):
                L.append(f"\tld.shared.v4.u32 {{%X{4*h}, %X{4*h+1}, %X{4*h+2}, %X{4*h+3}}}, [%sxk+{64*j + 16*h}];")
            L += ["\tmov.u32 %lo, 0;", "\tmov.u32 %hi, 0;"]
            L += [f"\tdp4a.u32.s32 %lo, %QL{i}, %X{i}, %lo;" for i in range(8)]
            L += [f"\tdp4a.u32.s32 %hi, %QH{i}, %X{8+i}, %hi;" for i in range(8)]
            a = f"%a{t}"
            L += [f"\tld.shared.v2.f32 {{%dx0, %dx1}}, [%sdk+{8*j}];", f"\tld.shared.v2.f32 {{%xs0, %xs1}}, [%ssk+{8*j}];",
                  "\tcvt.rn.f32.s32 %f8, %lo;", "\tcvt.rn.f32.s32 %f9, %hi;",
                  "\tmul.f32 %f10, %dx0, %f0;", "\tmul.f32 %f11, %dx1, %f1;",
                  f"\tfma.rn.f32 {a}, %f10, %f8, {a};", f"\tfma.rn.f32 {a}, %f11, %f9, {a};",
                  f"\tfma.rn.f32 {a}, %f2, %xs0, {a};", f"\tfma.rn.f32 {a}, %f3, %xs1, {a};"]
    L += ["\tadd.u32 %k, %k, 1;", "\tbra.uni LOOP;"]
    tail(L, T)
    return L


def gen_q6k(T):
    # registers: QLn 32 (ql chunks 0..7), QHn 16 (qh chunks 0..3), Sn 4 (scales), Dn (d)
    N = [f"%NL{i}" for i in range(32)] + [f"%NH{i}" for i in range(16)] + [f"%NS{i}" for i in range(4)] + ["%ND"]
    C = [f"%CL{i}" for i in range(32)] + [f"%CH{i}" for i in range(16)] + [f"%CS{i}" for i in range(4)] + ["%CD"]
    L = head("ordmv_q6k", T, Q6_REGS)
    L += ["\tmul.lo.u32 %t1, %rows, %nb;",                                  # nbk
          "\tcvt.u64.u32 %u64, %t2;",                                       # r*16
          "\tmul.wide.u32 %t64, %t0, 4096;", "\tadd.u64 %pql, %w, %t64;", "\tadd.u64 %pql, %pql, %u64;",
          "\tmul.wide.u32 %t64, %t1, 128;", "\tadd.u64 %pqh, %w, %t64;",
          "\tmul.wide.u32 %t64, %t1, 64;", "\tadd.u64 %psc, %pqh, %t64;",
          "\tmul.wide.u32 %t64, %t1, 16;", "\tadd.u64 %pdd, %psc, %t64;",
          "\tmul.wide.u32 %t64, %t0, 2048;", "\tadd.u64 %pqh, %pqh, %t64;", "\tadd.u64 %pqh, %pqh, %u64;",
          "\tmul.wide.u32 %t64, %t0, 512;", "\tadd.u64 %psc, %psc, %t64;", "\tadd.u64 %psc, %psc, %u64;",
          "\tmul.wide.u32 %t64, %t0, 64;", "\tadd.u64 %pdd, %pdd, %t64;", "\tshr.u32 %t2, %t2, 3;", "\tcvt.u64.u32 %u64, %t2;",
          "\tadd.u64 %pdd, %pdd, %u64;",                                    # + r*2
          "\tmov.u32 %k, 0;", "\tsetp.gt.u32 %p2, %nk, 0;"]
    def load(dst):
        out = [f"\t@%p2 ld.global.nc.v4.u32 {{{dst[4*c]}, {dst[4*c+1]}, {dst[4*c+2]}, {dst[4*c+3]}}}, [%pql+{512*c}];" for c in range(8)]
        out += [f"\t@%p2 ld.global.nc.v4.u32 {{{dst[32+4*c]}, {dst[33+4*c]}, {dst[34+4*c]}, {dst[35+4*c]}}}, [%pqh+{512*c}];" for c in range(4)]
        out += [f"\t@%p2 ld.global.nc.v4.u32 {{{dst[48]}, {dst[49]}, {dst[50]}, {dst[51]}}}, [%psc];", f"\t@%p2 ld.global.nc.u16 {dst[52]}, [%pdd];"]
        return out
    L += load(N)
    L += ["LOOP:", "\tsetp.ge.u32 %p1, %k, %nk;", "\t@%p1 bra EPI;"]
    L += [f"\tmov.b32 {c}, {n};" for c, n in zip(C, N)]
    L += ["\tadd.u64 %pql, %pql, 4096;", "\tadd.u64 %pqh, %pqh, 2048;", "\tadd.u64 %psc, %psc, 512;", "\tadd.u64 %pdd, %pdd, 64;",
          "\tadd.u32 %t0, %k, 1;", "\tsetp.lt.u32 %p2, %t0, %nk;"] + load(N)
    L += ["\tcvt.u16.u32 %hl, %CD;", "\tcvt.f32.f16 %d, %hl;"]
    for h in range(2):
        for qd in range(4):
            sb = 4 * h + qd
            for s_ in range(2):       # 16 weights 128h + 32qd + 16s_ .. : ql chunk 4h+k, qh chunk 2h+s_
                k = s_ if qd in (0, 2) else 2 + s_
                for w in range(4):
                    lo, hb = f"%CL{4*(4*h+k)+w}", f"%CH{4*(2*h+s_)+w}"
                    if qd == 0:
                        L += [f"\tand.b32 %raw, {lo}, 0x0F0F0F0F;", f"\tand.b32 %sgn, {hb}, 0x03030303;", "\tshl.b32 %sgn, %sgn, 4;"]
                    elif qd == 1:
                        L += [f"\tand.b32 %raw, {lo}, 0x0F0F0F0F;", f"\tand.b32 %sgn, {hb}, 0x0C0C0C0C;", "\tshl.b32 %sgn, %sgn, 2;"]
                    elif qd == 2:
                        L += [f"\tshr.u32 %raw, {lo}, 4;", "\tand.b32 %raw, %raw, 0x0F0F0F0F;", f"\tand.b32 %sgn, {hb}, 0x30303030;"]
                    else:
                        L += [f"\tshr.u32 %raw, {lo}, 4;", "\tand.b32 %raw, %raw, 0x0F0F0F0F;", f"\tand.b32 %sgn, {hb}, 0xC0C0C0C0;", "\tshr.u32 %sgn, %sgn, 2;"]
                    L += ["\tor.b32 %raw, %raw, %sgn;", "\txor.b32 %raw, %raw, 0x20202020;", "\tand.b32 %sgn, %raw, 0x20202020;",
                          "\tshl.b32 %t1, %sgn, 1;", "\tor.b32 %raw, %raw, %t1;", "\tshl.b32 %t1, %sgn, 2;", f"\tor.b32 %A{4*s_+w}, %raw, %t1;"]
            si0, si1 = 8 * h + 2 * qd, 8 * h + 2 * qd + 1
            L += [f"\tbfe.s32 %t1, %CS{si0 // 4}, {8*(si0 % 4)}, 8;", "\tcvt.rn.f32.s32 %f0, %t1;", "\tmul.f32 %f0, %f0, %d;",
                  f"\tbfe.s32 %t1, %CS{si1 // 4}, {8*(si1 % 4)}, 8;", "\tcvt.rn.f32.s32 %f1, %t1;", "\tmul.f32 %f1, %f1, %d;"]
            for t in range(T):
                stage_ptrs(L, t)
                L += [f"\tld.shared.v4.u32 {{%X0, %X1, %X2, %X3}}, [%sxk+{32*sb}];",
                      f"\tld.shared.v4.u32 {{%X4, %X5, %X6, %X7}}, [%sxk+{32*sb+16}];", "\tmov.u32 %c0, 0;", "\tmov.u32 %c1, 0;"]
                L += [f"\tdp4a.s32.s32 %c0, %A{w}, %X{w}, %c0;" for w in range(4)]
                L += [f"\tdp4a.s32.s32 %c1, %A{4+w}, %X{4+w}, %c1;" for w in range(4)]
                L += [f"\tld.shared.f32 %dx0, [%sdk+{4*sb}];", "\tcvt.rn.f32.s32 %f8, %c0;", "\tcvt.rn.f32.s32 %f9, %c1;",
                      "\tmul.f32 %f8, %f8, %f0;", "\tfma.rn.f32 %f8, %f9, %f1, %f8;", f"\tfma.rn.f32 %a{t}, %f8, %dx0, %a{t};"]
    L += ["\tadd.u32 %k, %k, 1;", "\tbra.uni LOOP;"]
    tail(L, T)
    return L


REPACK = r"""
// repack_q4k_il(src, dst, nb, i0, m): GGML Q4_K blocks i0..i0+m-1 (block i = row*nb + b, read from src = block i0)
// -> interleaved layout (see tools/gen_ord.py). One thread per block, nine 16-byte chunks. Used once, at load time.
.visible .entry repack_q4k_il(
	.param .u64 p_src, .param .u64 p_dst, .param .u32 p_nb, .param .u32 p_i0, .param .u32 p_m)
{
	.reg .pred %p<3>;
	.reg .b32 %r<16>;
	.reg .b64 %rd<8>;
	ld.param.u64 %rd1, [p_src];
	ld.param.u64 %rd2, [p_dst];
	ld.param.u32 %r1, [p_nb];
	ld.param.u32 %r2, [p_i0];
	ld.param.u32 %r3, [p_m];
	mov.u32 %r4, %ctaid.x;
	mov.u32 %r5, %tid.x;
	mad.lo.u32 %r4, %r4, 128, %r5;
	setp.ge.u32 %p1, %r4, %r3;
	@%p1 bra RQ4_DONE;
	mul.wide.u32 %rd3, %r4, 144;
	add.u64 %rd3, %rd1, %rd3;
	add.u32 %r6, %r2, %r4;                  // block i
	div.u32 %r7, %r6, %r1;                  // row
	rem.u32 %r8, %r6, %r1;                  // b
	shr.u32 %r9, %r7, 5;
	mad.lo.u32 %r9, %r9, %r1, %r8;          // unit u = (row>>5)*nb + b
	and.b32 %r10, %r7, 31;
	mul.wide.u32 %rd4, %r9, 4608;
	add.u64 %rd4, %rd2, %rd4;
	mul.wide.u32 %rd5, %r10, 16;
	add.u64 %rd4, %rd4, %rd5;
	mov.u32 %r11, 0;
RQ4_L:
	ld.global.v4.u32 {%r12, %r13, %r14, %r15}, [%rd3];
	st.global.v4.u32 [%rd4], {%r12, %r13, %r14, %r15};
	add.u64 %rd3, %rd3, 16;
	add.u64 %rd4, %rd4, 512;
	add.u32 %r11, %r11, 1;
	setp.lt.u32 %p2, %r11, 9;
	@%p2 bra RQ4_L;
RQ4_DONE:
	ret;
}

"""


def gen_repack_q6k():
    """repack_q6k_il(src, dst, nbk, nb, i0, m): GGML Q6_K blocks (ql[128] qh[64] scales[16] d; 210 bytes, 2-byte aligned)
    i0..i0+m-1 -> the four interleaved planes. One thread per block, unrolled 2-byte moves. Used once, at load time."""
    L = ["// repack_q6k_il: see tools/gen_ord.py", ".visible .entry repack_q6k_il(",
         "\t.param .u64 p_src, .param .u64 p_dst, .param .u32 p_nbk, .param .u32 p_nb, .param .u32 p_i0, .param .u32 p_m)", "{",
         "\t.reg .pred %p1;", "\t.reg .b32 %r<12>;", "\t.reg .b64 %rd<12>;", "\t.reg .b16 %h;",
         "\tld.param.u64 %rd1, [p_src];", "\tld.param.u64 %rd2, [p_dst];", "\tld.param.u32 %r1, [p_nbk];", "\tld.param.u32 %r2, [p_nb];",
         "\tld.param.u32 %r3, [p_i0];", "\tld.param.u32 %r4, [p_m];",
         "\tmov.u32 %r5, %ctaid.x;", "\tmov.u32 %r6, %tid.x;", "\tmad.lo.u32 %r5, %r5, 128, %r6;",
         "\tsetp.ge.u32 %p1, %r5, %r4;", "\t@%p1 bra DONE;",
         "\tmul.wide.u32 %rd3, %r5, 210;", "\tadd.u64 %rd3, %rd1, %rd3;",
         "\tadd.u32 %r6, %r3, %r5;", "\tdiv.u32 %r7, %r6, %r2;", "\trem.u32 %r8, %r6, %r2;",
         "\tshr.u32 %r9, %r7, 5;", "\tmad.lo.u32 %r9, %r9, %r2, %r8;", "\tand.b32 %r10, %r7, 31;",
         "\tcvt.u64.u32 %rd4, %r1;", "\tmul.wide.u32 %rd5, %r10, 16;",
         # plane destinations: ql, qh, scales (+ r*16), d (+ r*2)
         "\tmul.wide.u32 %rd6, %r9, 4096;", "\tadd.u64 %rd6, %rd6, %rd2;", "\tadd.u64 %rd6, %rd6, %rd5;",
         "\tmul.lo.u64 %rd7, %rd4, 128;", "\tadd.u64 %rd7, %rd7, %rd2;", "\tmul.wide.u32 %rd8, %r9, 2048;", "\tadd.u64 %rd7, %rd7, %rd8;",
         "\tadd.u64 %rd7, %rd7, %rd5;",
         "\tmul.lo.u64 %rd8, %rd4, 192;", "\tadd.u64 %rd8, %rd8, %rd2;", "\tmul.wide.u32 %rd9, %r9, 512;", "\tadd.u64 %rd8, %rd8, %rd9;",
         "\tadd.u64 %rd8, %rd8, %rd5;",
         "\tmul.lo.u64 %rd9, %rd4, 208;", "\tadd.u64 %rd9, %rd9, %rd2;", "\tmul.wide.u32 %rd10, %r9, 64;", "\tadd.u64 %rd9, %rd9, %rd10;",
         "\tmul.wide.u32 %rd10, %r10, 2;", "\tadd.u64 %rd9, %rd9, %rd10;"]
    for base, dst, n in ((0, "%rd6", 128), (128, "%rd7", 64), (192, "%rd8", 16)):
        for o in range(0, n, 2):
            L += [f"\tld.global.u16 %h, [%rd3+{base+o}];", f"\tst.global.u16 [{dst}+{(o//16)*512 + o%16}], %h;"]
    L += ["\tld.global.u16 %h, [%rd3+208];", "\tst.global.u16 [%rd9], %h;", "DONE:", "\tret;", "}", ""]
    return L


def main():
    out = ["// GENERATED by tools/gen_ord.py — interleaved weight repacking and matvecs in the GEMM's float order.",
           ".version 8.0", ".target sm_75", ".address_size 64", REPACK] + gen_repack_q6k()
    for T in (1, 2, 4):
        out += gen_q4k(T) + gen_q6k(T) + gen_mix(T) + gen_gu(T)
    out += gen_mix(1, norm=True) + gen_gu(1, norm=True)
    open(OUT, "w").write("\n".join(out) + "\n")


if __name__ == "__main__":
    main()
