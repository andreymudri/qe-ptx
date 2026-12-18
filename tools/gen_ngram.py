#!/usr/bin/env python3
"""Build the n-gram draft table embedded in qe (single-stream speculative decoding, src/engine.c spec_draft) from a
corpus of qe's own output (tools/ngram_corpus.py). For every context of 1 token (a) and of 2 tokens (a, b) seen at
least NMIN times, the most frequent next token is kept if it followed that context at least TH of the time; for 3 tokens
(z, a, b), at least NMIN3 times and TH3 of the time. A context whose token equals what the lookup falls back to
(3 tokens -> 2 -> 1) is dropped: the drafts are the same, the table smaller.

OUT (little-endian): u32 n1, u32 n2, u32 n3; n1 varint deltas of the sorted 1-token keys; n1 3-byte next tokens; n2
varint deltas of the sorted 2-token keys a * 151936 + b (u64); n2 3-byte next tokens; n3 varint deltas of the sorted
3-token keys (z * 151936 + a) * 151936 + b (u64); n3 3-byte next tokens; u32 n0, n0 varint deltas of the sorted
fallback 1-token keys, n0 3-byte next tokens (absent in older tables). Ties keep the token seen first.

usage: gen_ngram.py OUT corpus.txt"""
import struct, sys
from collections import Counter, defaultdict
NMIN, TH, V = 3, 0.25, 151936
NMIN3, TH3 = 5, 0.35

def varint(x):
    o = bytearray()
    while True:
        b = x & 127; x >>= 7
        if not x: o.append(b); return bytes(o)
        o.append(b | 128)

def table(seqs, order, nmin=NMIN, th=TH):
    c = defaultdict(Counter)
    for g in seqs:
        for i in range(order, len(g)): c[tuple(g[i - order:i])][g[i]] += 1
    t = {}
    for k, v in c.items():
        tok, n = v.most_common(1)[0]; tot = sum(v.values())
        if tot >= nmin and n >= th * tot: t[k] = tok
    return t

if __name__ == "__main__":
    seqs = [list(map(int, l.split())) for l in open(sys.argv[2]) if l.strip()]
    T1, T2, T3 = table(seqs, 1), table(seqs, 2), table(seqs, 3, NMIN3, TH3)
    full2 = dict(T2)   # the 3-token fallback is the 2-token lookup, itself falling back to 1 token
    T3 = {(z, a, b): t for (z, a, b), t in T3.items() if t != full2.get((a, b), T1.get((b,)))}
    T2 = {(a, b): t for (a, b), t in T2.items() if t != T1.get((b,))}
    out = struct.pack("<III", len(T1), len(T2), len(T3)); p = 0
    for (a,) in sorted(T1): out += varint(a - p); p = a
    out += b"".join(struct.pack("<I", T1[k])[:3] for k in sorted(T1)); p = 0
    for a, b in sorted(T2): x = a * V + b; out += varint(x - p); p = x
    out += b"".join(struct.pack("<I", T2[k])[:3] for k in sorted(T2)); p = 0
    for z, a, b in sorted(T3): x = (z * V + a) * V + b; out += varint(x - p); p = x
    out += b"".join(struct.pack("<I", T3[k])[:3] for k in sorted(T3))
    # fallback section: the most frequent next token after every other token seen in the corpus, at any count or share.
    # spec_draft uses it only when nothing else drafts (no in-text match, no table entry, no in-text follower), never in
    # a chain: a 2-row step costs ~6% more than a 1-row step and these drafts are accepted ~16% of the time
    T0 = {k: t for k, t in table(seqs, 1, 1, 0.0).items() if k not in T1}
    out += struct.pack("<I", len(T0)); p = 0
    for (a,) in sorted(T0): out += varint(a - p); p = a
    out += b"".join(struct.pack("<I", T0[k])[:3] for k in sorted(T0))
    open(sys.argv[1], "wb").write(out)
    print(f"{sys.argv[1]}: {len(T1)} + {len(T2)} + {len(T3)} contexts (+ {len(T0)} fallback) from {sum(map(len, seqs))} tokens, {len(out)} bytes", file=sys.stderr)
