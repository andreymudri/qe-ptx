#!/usr/bin/env python3
"""T7 check. Every sequence of a batched run (B = 2, 3, 4, 8, 16, 24, 32, 64 by default) must produce exactly the greedy
tokens of its prompt run alone, for all 64 tokens (32 prompts from tests/batch_prompts.json, sequence s uses prompt
s % 32). The int8 GEMM (B = 8, 16, 32, 64) and the ordered matvec (B = 1, 2, 4) sum every output in the same fp32
order. B = 3 and 24 run padded in the 4- and 32-row graphs (padding coverage); odd token counts in the matvec itself
are covered by test_gemm."""
import json, os, subprocess, sys
ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
QE = os.path.join(ROOT, "qe")
prompts = json.load(open(os.path.join(ROOT, "tests", "batch_prompts.json")))
def ids_of(out, key):
    return [[int(x) for x in l.split(":", 1)[1].split()] for l in out.splitlines() if l.startswith(key)]
single = [ids_of(subprocess.run([QE, "-p", p, "-n", "64", "--bench", "--ids"], capture_output=True, text=True, errors="replace", check=True).stdout,
                 "ids:")[0] for p in prompts]
fails = 0
for B in [int(x) for x in (sys.argv[1:] or ["2", "3", "4", "8", "16", "24", "32", "64"])]:
    args = [QE, "--batch", str(B), "-n", "64", "--bench", "--ids"] + sum([["-p", p] for p in prompts[:B]], [])
    seqs = ids_of(subprocess.run(args, capture_output=True, text=True, errors="replace", check=True).stdout, "ids[")
    div = [next((k for k, (a, b) in enumerate(zip(got, single[s % len(prompts)])) if a != b), 64) for s, got in enumerate(seqs)]
    same = sum(d == 64 for d in div)
    ok = len(seqs) == B and same == B
    fails += not ok
    print(f"B={B}: all-64-identical {same}/{B}{'' if ok else f', first divergences {sorted(d for d in div if d < 64)}'} -> {'ok' if ok else 'FAIL'}")
print("batch test:", "PASS" if not fails else "FAIL")
sys.exit(fails != 0)
