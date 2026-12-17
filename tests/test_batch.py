#!/usr/bin/env python3
"""T7 check. With --exact, every sequence of a batched run (B = 2, 4, 8, 16, 32 by default) must produce exactly the
greedy tokens of its prompt run alone, for all 64 tokens (32 prompts from tests/batch_prompts.json, sequence s uses
prompt s). The default fast path (int8 GEMM from B = 8, float sums in another order) is also run and its first
divergences are reported, without failing: near-tie argmaxes can flip there."""
import json, os, subprocess, sys
ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
QE = os.path.join(ROOT, "qe")
prompts = json.load(open(os.path.join(ROOT, "tests", "batch_prompts.json")))
def ids_of(out, key):
    return [[int(x) for x in l.split(":", 1)[1].split()] for l in out.splitlines() if l.startswith(key)]
single = [ids_of(subprocess.run([QE, "-p", p, "-n", "64", "--bench", "--ids"], capture_output=True, text=True, check=True).stdout,
                 "ids:")[0] for p in prompts]
fails = 0
for B in [int(x) for x in (sys.argv[1:] or ["2", "4", "8", "16", "32"])]:
    for mode in (["--exact"], []):
        args = [QE, "--batch", str(B), "-n", "64", "--bench", "--ids"] + mode + sum([["-p", p] for p in prompts[:B]], [])
        seqs = ids_of(subprocess.run(args, capture_output=True, text=True, check=True).stdout, "ids[")
        div = [next((k for k, (a, b) in enumerate(zip(got, single[s])) if a != b), 64) for s, got in enumerate(seqs)]
        same = sum(d == 64 for d in div)
        if mode:
            ok = len(seqs) == B and same == B
            fails += not ok
            print(f"B={B} --exact: all-64-identical {same}/{B} -> {'ok' if ok else 'FAIL'}")
        else:
            print(f"B={B} default: all-64-identical {same}/{B}, first divergences {sorted(d for d in div if d < 64)} (info)")
print("batch test:", "PASS" if not fails else "FAIL")
sys.exit(fails != 0)
