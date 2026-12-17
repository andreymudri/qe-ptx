#!/usr/bin/env python3
"""Exact per-token constants for the roofline proofs, from the GGUF tensor table -> results/model_counts.json.
W_token_bytes: bytes a decode step must read (every tensor once, except token_embd: one row).
P_matmul_params: weights that enter a multiply per token (all quantized matrices except token_embd).
W_resident_bytes: all tensor bytes (what must sit in VRAM)."""
import json, math, os, struct, sys
ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
BPB = {0: (1, 4), 12: (256, 144), 14: (256, 210)}  # type -> (weights per block, bytes per block): F32, Q4_K, Q6_K
def rd(f, fmt): return struct.unpack('<' + fmt, f.read(struct.calcsize('<' + fmt)))[0]
def rs(f): return f.read(rd(f, 'Q')).decode('utf-8', 'replace')
SC = {0: 'B', 1: 'b', 2: 'H', 3: 'h', 4: 'I', 5: 'i', 6: 'f', 7: '?', 10: 'Q', 11: 'q', 12: 'd'}
def skip(f, t):
    if t in SC: rd(f, SC[t])
    elif t == 8: rs(f)
    elif t == 9:
        et = rd(f, 'I')
        for _ in range(rd(f, 'Q')): skip(f, et)
    else: raise ValueError(t)
f = open(sys.argv[1], 'rb')
assert f.read(4) == b'GGUF'; rd(f, 'I'); nt = rd(f, 'Q'); nkv = rd(f, 'Q')
for _ in range(nkv): rs(f); skip(f, rd(f, 'I'))
W = R = P = 0
for _ in range(nt):
    name = rs(f); dims = [rd(f, 'Q') for _ in range(rd(f, 'I'))]; t = rd(f, 'I'); rd(f, 'Q')
    n = math.prod(dims); per, bb = BPB[t]; b = n // per * bb
    R += b
    if name == 'token_embd.weight': W += dims[0] // per * bb; continue
    W += b
    if t != 0: P += n
out = {"tensors": nt, "W_token_bytes": W, "W_resident_bytes": R, "P_matmul_params": P}
json.dump(out, open(os.path.join(ROOT, "results", "model_counts.json"), "w"), indent=1); print(out)
