#!/usr/bin/env python3
"""Pack the cubins embedded in qe: OUT = u32 count, u32 size of each cubin (zero-padded to 16 bytes, so every image is
aligned in the decoded buffer), u32 LZMA properties (lc | lp << 8 | pb << 16), then their concatenation as a raw LZMA1
stream (no header; the decoder stops after the known total size). qe decodes it at start (src/engine.c, lzma_dec) on
the context thread. The cubins are SASS: lc=0 lp=4 pb=4 (no literal context, 16-byte instruction alignment) packs
638,720 bytes into ~110 KB, against ~221 KB for the LZ4 block format used before.

usage: pack_cubin.py OUT a.cubin b.cubin ..."""
import lzma, struct, sys

LC, LP, PB = 0, 4, 4

if __name__ == "__main__":
    parts = [open(p, "rb").read() for p in sys.argv[2:]]
    parts = [p + bytes(-len(p) % 16) for p in parts]   # each image 16-byte aligned in the decoded buffer
    raw = b"".join(parts)
    f = [{"id": lzma.FILTER_LZMA1, "preset": 9 | lzma.PRESET_EXTREME, "lc": LC, "lp": LP, "pb": PB,
          "dict_size": 1 << 20, "nice_len": 273}]
    c = lzma.compress(raw, format=lzma.FORMAT_RAW, filters=f)
    assert lzma.decompress(c, format=lzma.FORMAT_RAW, filters=f) == raw
    hdr = struct.pack("<I", len(parts)) + b"".join(struct.pack("<I", len(p)) for p in parts)
    open(sys.argv[1], "wb").write(hdr + struct.pack("<I", LC | LP << 8 | PB << 16) + c)
    print(f"{sys.argv[1]}: {len(raw)} -> {len(c)} bytes", file=sys.stderr)
