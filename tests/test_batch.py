#!/usr/bin/env python3
"""T7 check: in batched mode (B = 8, 16, 32), every sequence's greedy tokens equal the same prompt's
single-stream greedy tokens for at least the first 32 tokens (reports the first divergence, of 64)."""
import json, os, subprocess, sys
ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
QE = os.path.join(ROOT, "qe")
prompts = json.load(open(os.path.join(ROOT, "bench", "prompts.json")))
def ids_of(out, key):
    return [[int(x) for x in l.split(":", 1)[1].split()] for l in out.splitlines() if l.startswith(key)]
single = []
for p in prompts:
    out = subprocess.run([QE, "-p", p, "-n", "64", "--bench", "--ids"], capture_output=True, text=True, check=True).stdout
    single.append(ids_of(out, "ids:")[0])
fails = 0
for B in [int(x) for x in (sys.argv[1:] or ["2", "4", "8", "16", "32"])]:
    args = [QE, "--batch", str(B), "-n", "64", "--bench", "--ids"] + sum([["-p", p] for p in prompts], [])
    seqs = ids_of(subprocess.run(args, capture_output=True, text=True, check=True).stdout, "ids[")
    div = []
    for s, got in enumerate(seqs):
        ref = single[s % len(prompts)]
        div.append(next((k for k, (a, b) in enumerate(zip(got, ref)) if a != b), 64))
    ok = min(div) == 64  # batched must be token-identical to single-stream
    fails += not ok
    print(f"B={B}: min first-divergence {min(div)}/64, all-64-identical {sum(d == 64 for d in div)}/{B} -> {'ok' if ok else 'FAIL'}")
print("batch test:", "PASS" if not fails else "FAIL")
sys.exit(fails != 0)
