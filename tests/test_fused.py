#!/usr/bin/env python3
"""Single-stream decode with the fused B = 1 kernels (matvec3, ffn_gu and the rmsnorm into the second q8 view of
hq) must give the same token ids as the unfused kernels (QE_NOFUSE=1): every fused kernel is bit-identical, so
any difference means a fused path or the aliased buffer layout is wrong."""
import json, os, subprocess, sys
prompts = json.load(open(os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "bench", "prompts.json")))
def ids(p, nofuse):
    env = dict(os.environ)
    if nofuse: env["QE_NOFUSE"] = "1"
    out = subprocess.run(["./qe", "-p", p, "-n", "96", "--ids"], capture_output=True, text=True, errors="replace", env=env, check=True).stdout
    return [l for l in out.splitlines() if l.startswith("ids:")][-1]
bad = 0
for i, p in enumerate(prompts):
    same = ids(p, False) == ids(p, True)
    print(f"prompt {i}: fused == unfused over 96 tokens: {'ok' if same else 'FAIL'}"); bad += not same
print("fused test:", "FAIL" if bad else "PASS"); sys.exit(1 if bad else 0)
