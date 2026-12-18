#!/usr/bin/env python3
"""T6 acceptance: ./qe greedy output equals llama.cpp's greedy ids on the first 32 tokens of the 3 prompts
(and reports how far beyond 32 they keep agreeing, up to 64). Extra arguments go to qe (e.g. --kv8).
With --kv8 or --kv4 (lossy KV caches: int8; int8 K and 4-bit V; attention rel. error ~1e-2) an earlier divergence passes only at a near-tie: qe's
two best logits at that token are its pick and llama.cpp's, less than TIE apart; the margin is printed either way.
At most one prompt may pass that way (a tie ends the comparison for that prompt, so it is not checked further)."""
import json, os, subprocess, sys
ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
refs = [r for r in json.load(open(os.path.join(ROOT, "results", "ref_tokens.json"))) if r["chat"]]
TIE = 0.05
fails = ties = 0
def qe(prompt, n, env=None):
    return subprocess.run([os.path.join(ROOT, "qe"), "-p", prompt, "-n", str(n), "--bench", "--ids", *sys.argv[1:]],
                          capture_output=True, text=True, cwd=ROOT, check=True, env=env).stdout
for i, r in enumerate(refs):
    ids = [int(x) for x in next(l for l in qe(r["prompt"], 64).splitlines() if l.startswith("ids:")).split()[1:]]
    agree = next((k for k, (a, b) in enumerate(zip(ids, r["greedy_ids"])) if a != b), min(len(ids), len(r["greedy_ids"])))
    ok, note = agree >= 32, ""
    if not ok and ("--kv8" in sys.argv[1:] or "--kv4" in sys.argv[1:]):
        top = next(l for l in qe(r["prompt"], agree + 1, dict(os.environ, QE_TOP2="1")).splitlines() if l.startswith("top2:")).split()[1:]
        i1, l1, i2, l2 = int(top[0]), float(top[1]), int(top[2]), float(top[3])
        ok = i1 == ids[agree] and i2 == r["greedy_ids"][agree] and l1 - l2 < TIE
        ties += ok
        note = f" (top-2 {i1}/{i2} margin {l1 - l2:.4f}{', near-tie' if ok else ''})"
    fails += not ok
    print(f"prompt {i}: first divergence at token {agree} / 64{note} -> {'ok' if ok else 'FAIL'}")
if ties > 1:
    print(f"{ties} prompts passed only at a near-tie (at most 1 allowed) -> FAIL"); fails += 1
print("engine greedy test" + (" " + " ".join(sys.argv[1:]) if sys.argv[1:] else "") + ":", "PASS" if not fails else "FAIL")
sys.exit(fails != 0)
