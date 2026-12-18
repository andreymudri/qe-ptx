#!/usr/bin/env python3
"""Pack the cubins embedded in qe: OUT = u32 count, u32 size of each cubin (zero-padded to 16 bytes, so every image is
aligned in the decoded buffer), then their concatenation compressed in the LZ4 block format (token: literal length
<< 4 | match length - 4, 15 = more bytes follow; literals; u16 offset; the last sequence is literals only). qe
decodes it at start (src/engine.c, lz_dec) on the context thread; the cubins are SASS and compress ~2.9x.

usage: pack_cubin.py OUT a.cubin b.cubin ..."""
import struct, sys

MAXOFF, DEPTH = 65535, 48


def compress(d):
    n, out, table = len(d), bytearray(), {}
    mv = memoryview(d)

    def match(i):
        best = boff = 0
        if i + 4 > n:
            return 0, 0
        for p in reversed(table.get(bytes(mv[i:i + 4]), ())[-DEPTH:]):
            off = i - p
            if off > MAXOFF:
                break
            l = 4
            while i + l + 16 <= n and mv[p + l:p + l + 16] == mv[i + l:i + l + 16]:
                l += 16
            while i + l < n and d[p + l] == d[i + l]:
                l += 1
            if l > best:
                best, boff = l, off
        return best, boff

    def insert(i):
        if i + 4 <= n:
            table.setdefault(bytes(mv[i:i + 4]), []).append(i)

    def length(v):   # the bytes after a nibble of 15
        b = bytearray()
        while v >= 255:
            b.append(255); v -= 255
        b.append(v)
        return b

    def emit(lit, m, off):
        lt, mt = min(len(lit), 15), (min(m - 4, 15) if m else 0)
        out.append(lt << 4 | mt)
        if lt == 15:
            out.extend(length(len(lit) - 15))
        out.extend(lit)
        if m:
            out.extend(struct.pack("<H", off))
            if mt == 15:
                out.extend(length(m - 4 - 15))

    i = start = 0
    while i < n:
        m, off = match(i)
        if m >= 4:
            m2, _ = match(i + 1)   # lazy: a longer match one byte later wins
            if m2 > m + 1:
                insert(i); i += 1
                continue
            emit(d[start:i], m, off)
            for j in range(i, i + m):
                insert(j)
            i += m; start = i
        else:
            insert(i); i += 1
    emit(d[start:], 0, 0)
    return bytes(out)


def decompress(c):   # the reference for src/engine.c lz_dec
    o, s = bytearray(), 0
    while s < len(c):
        t = c[s]; s += 1
        l = t >> 4
        if l == 15:
            while True:
                b = c[s]; s += 1; l += b
                if b != 255:
                    break
        o += c[s:s + l]; s += l
        if s >= len(c):
            break
        off = c[s] | c[s + 1] << 8; s += 2
        m = (t & 15) + 4
        if t & 15 == 15:
            while True:
                b = c[s]; s += 1; m += b
                if b != 255:
                    break
        for _ in range(m):
            o.append(o[-off])
    return bytes(o)


if __name__ == "__main__":
    parts = [open(p, "rb").read() for p in sys.argv[2:]]
    parts = [p + bytes(-len(p) % 16) for p in parts]   # each image 16-byte aligned in the decoded buffer
    raw = b"".join(parts)
    c = compress(raw)
    assert decompress(c) == raw
    open(sys.argv[1], "wb").write(struct.pack("<I", len(parts)) + b"".join(struct.pack("<I", len(p)) for p in parts) + c)
    print(f"{sys.argv[1]}: {len(raw)} -> {len(c)} bytes", file=sys.stderr)
