#!/usr/bin/env python3
"""Chunked prefill (up to 32 prompt positions per graph, padded to 2, 4, 8, 16 or 32 rows, the GEMM from 8 rows)
must leave the same KV cache as feeding the prompt one token per step: the first 24 generated ids of `qe --raw -p P`
must equal sequence 0 of `QE_STEPWISE=1 qe --raw --batch 2 -p P -p P` (lock-step, no prefill). Prompt lengths cover
every padded size, full 32-position chunks and prompts of two to five chunks.
Batched prefill with prefix sharing (a sequence copies the K/V of an earlier one's common prompt prefix, in levels):
every sequence of `qe --raw --batch 8` over prompts that nest (20 < 45 < 70 words: levels 0, 1, 2), one unrelated
prompt and four repeats must equal the same batch under QE_STEPWISE."""
import os, re, subprocess, sys
ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
QE = os.path.join(ROOT, "qe")
WORDS = ("the quick brown fox jumps over a lazy dog while seven wizards quietly judge boxing matches near "
         "an old harbour where ships unload grain coffee and iron every morning before the tide turns").split()
def text(k): return " ".join(WORDS[i % len(WORDS)] for i in range(k))
def run(args, env=None):
    r = subprocess.run([QE, "--raw", "-n", "24", "--bench", "--ids"] + args, capture_output=True, text=True, check=True,
                       env=env)
    return r.stdout, r.stderr
fails, sizes = 0, set()
for k in (1, 2, 3, 5, 7, 12, 20, 32, 33, 40, 63, 64, 65, 90, 150):
    out, err = run(["-p", text(k)])
    np_ = int(re.search(r"prompt (\d+) tok", err).group(1))
    single = next(l for l in out.splitlines() if l.startswith("ids:")).split()[1:]
    bout, _ = run(["--batch", "2", "-p", text(k), "-p", text(k)], dict(os.environ, QE_STEPWISE="1"))
    step = next(l for l in bout.splitlines() if l.startswith("ids[0]")).split(":", 1)[1].split()
    ok = single == step
    fails += not ok
    print(f"{k:3d} words -> {np_:3d} prompt tokens: prefill == stepwise over 24 tokens: {'ok' if ok else 'FAIL'}")
ps = ["-p", text(20), "-p", text(45), "-p", text(70), "-p", "zebras " + text(30)]
def ids(out): return [l for l in out.splitlines() if l.startswith("ids[")]
shared, _ = run(["--batch", "8"] + ps)
step, _ = run(["--batch", "8"] + ps, dict(os.environ, QE_STEPWISE="1"))
ok = ids(shared) == ids(step) and len(ids(step)) == 8
fails += not ok
print(f"batch 8, nested prompt prefixes (shared K/V) == stepwise over 24 tokens: {'ok' if ok else 'FAIL'}")
print("prefill test:", "PASS" if not fails else "FAIL")
sys.exit(fails != 0)
