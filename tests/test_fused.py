#!/usr/bin/env python3
"""Single-stream decode with the fused paths (q/k/v and gate/up as one multi-matrix launch, attention writing its q8
output itself, qk_norm_rope inside the attention launch; f16 and --kv8 cache) must give the same token ids as the separate kernels (QE_NOMULTI=1 QE_NOFUSE=1): every fused
path is bit-identical, so any difference means a fused path or its wiring in enqueue_body is wrong."""
import json, os, subprocess, sys
prompts = json.load(open(os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "bench", "prompts.json")))
def ids(p, nofuse, extra):
    env = dict(os.environ)
    if nofuse: env["QE_NOFUSE"] = env["QE_NOMULTI"] = "1"
    out = subprocess.run(["./qe", "-p", p, "-n", "96", "--ids"] + extra, capture_output=True, text=True, errors="replace", env=env, check=True).stdout
    return [l for l in out.splitlines() if l.startswith("ids:")][-1]
bad = 0
for extra in ([], ["--kv8"]):
    for i, p in enumerate(prompts):
        same = ids(p, False, extra) == ids(p, True, extra)
        print(f"{' '.join(extra) or 'f16'} prompt {i}: fused == unfused over 96 tokens: {'ok' if same else 'FAIL'}"); bad += not same
print("fused test:", "FAIL" if bad else "PASS"); sys.exit(1 if bad else 0)
