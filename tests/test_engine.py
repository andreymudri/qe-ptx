#!/usr/bin/env python3
"""T6 acceptance: ./qe greedy output equals llama.cpp's greedy ids on the first 32 tokens of the 3 prompts
(and reports how far beyond 32 they keep agreeing, up to 64). Extra arguments go to qe (e.g. --kv8)."""
import json, os, subprocess, sys
ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
refs = [r for r in json.load(open(os.path.join(ROOT, "results", "ref_tokens.json"))) if r["chat"]]
fails = 0
for i, r in enumerate(refs):
    out = subprocess.run([os.path.join(ROOT, "qe"), "-p", r["prompt"], "-n", "64", "--bench", "--ids", *sys.argv[1:]],
                         capture_output=True, text=True, cwd=ROOT, check=True).stdout
    ids = [int(x) for x in next(l for l in out.splitlines() if l.startswith("ids:")).split()[1:]]
    agree = next((k for k, (a, b) in enumerate(zip(ids, r["greedy_ids"])) if a != b), min(len(ids), len(r["greedy_ids"])))
    ok = agree >= 32
    fails += not ok
    print(f"prompt {i}: first divergence at token {agree} / 64 -> {'ok' if ok else 'FAIL'}")
print("engine greedy test" + (" " + " ".join(sys.argv[1:]) if sys.argv[1:] else "") + ":", "PASS" if not fails else "FAIL")
sys.exit(fails != 0)
