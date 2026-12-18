#!/usr/bin/env python3
"""Build the n-gram draft table embedded in qe (single-stream speculative decoding, src/engine.c spec_draft) from a
corpus of qe's own output (tools/ngram_corpus.py). For every context of 1 token (a) and of 2 tokens (a, b) seen at
least NMIN times, the most frequent next token is kept if it followed that context at least TH of the time.

OUT (little-endian): u32 n1, u32 n2; n1 varint deltas of the sorted 1-token keys; n1 3-byte next tokens; n2 varint
deltas of the sorted 2-token keys a * 151936 + b (u64); n2 3-byte next tokens. Ties keep the token seen first.

usage: gen_ngram.py OUT corpus.txt"""
import struct, sys
from collections import Counter, defaultdict
NMIN, TH, V = 3, 0.25, 151936

def varint(x):
    o = bytearray()
    while True:
        b = x & 127; x >>= 7
        if not x: o.append(b); return bytes(o)
        o.append(b | 128)

def table(seqs, order):
    c = defaultdict(Counter)
    for g in seqs:
        for i in range(order, len(g)): c[tuple(g[i - order:i])][g[i]] += 1
    t = {}
    for k, v in c.items():
        tok, n = v.most_common(1)[0]; tot = sum(v.values())
        if tot >= NMIN and n >= TH * tot: t[k] = tok
    return t

if __name__ == "__main__":
    seqs = [list(map(int, l.split())) for l in open(sys.argv[2]) if l.strip()]
    T1, T2 = table(seqs, 1), table(seqs, 2)
    out = struct.pack("<II", len(T1), len(T2)); p = 0
    for (a,) in sorted(T1): out += varint(a - p); p = a
    out += b"".join(struct.pack("<I", T1[k])[:3] for k in sorted(T1)); p = 0
    for a, b in sorted(T2): x = a * V + b; out += varint(x - p); p = x
    out += b"".join(struct.pack("<I", T2[k])[:3] for k in sorted(T2))
    open(sys.argv[1], "wb").write(out)
    print(f"{sys.argv[1]}: {len(T1)} + {len(T2)} contexts from {sum(map(len, seqs))} tokens, {len(out)} bytes", file=sys.stderr)
