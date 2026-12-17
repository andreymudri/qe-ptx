#!/usr/bin/env python3
"""Minimal GGUF v3 inspector: prints metadata (non-array) and a tensor-type summary."""
import struct, sys, collections
GT = {0:'F32',1:'F16',2:'Q4_0',3:'Q4_1',6:'Q5_0',7:'Q5_1',8:'Q8_0',10:'Q2_K',11:'Q3_K',12:'Q4_K',13:'Q5_K',14:'Q6_K',30:'BF16'}
def rd(f, fmt): return struct.unpack('<'+fmt, f.read(struct.calcsize('<'+fmt)))[0]
def rs(f): n = rd(f,'Q'); return f.read(n).decode('utf-8','replace')
SC = {0:'B',1:'b',2:'H',3:'h',4:'I',5:'i',6:'f',7:'?',10:'Q',11:'q',12:'d'}
def rv(f, t):
    if t in SC: return rd(f, SC[t])
    if t == 8: return rs(f)
    if t == 9:
        et = rd(f,'I'); n = rd(f,'Q')
        vals = [rv(f, et) for _ in range(n)]
        return ('ARRAY', et, n, vals[:3])
    raise ValueError(t)
f = open(sys.argv[1], 'rb')
assert f.read(4) == b'GGUF'; ver = rd(f,'I'); nt = rd(f,'Q'); nkv = rd(f,'Q')
print('version', ver, 'tensors', nt, 'kv', nkv)
for _ in range(nkv):
    k = rs(f); t = rd(f,'I'); v = rv(f, t)
    print(' ', k, '=', v)
types = collections.Counter(); byname = []
for _ in range(nt):
    name = rs(f); nd = rd(f,'I'); dims = [rd(f,'Q') for _ in range(nd)]; t = rd(f,'I'); off = rd(f,'Q')
    byname.append((name, dims, GT.get(t,t), off))
for n,d,t,o in byname:
    if n.startswith('blk.') and not n.startswith('blk.0.') and not n.startswith('blk.35.'): types[(n.split('.',2)[2], t)] += 1; continue
    print('  T', n, d, t)
for k,v in sorted(types.items()): print('  layers1-34', k, v)
print('data start align; header end at', f.tell())
