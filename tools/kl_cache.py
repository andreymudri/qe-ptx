#!/usr/bin/env python3
"""Next-token KL divergence of KV cache modes against the f16 cache (REPORT, "Full trained context: --kv4").

At N cut points of a long text (raw prompt, -n 1), qe writes the last position's logits (QE_LOGITS); for each mode the
mean / max KL(f16 || mode) and the top-1 agreement are printed. Usage:
  tools/kl_cache.py build/long6k.txt [--kv8] [--kv4] ['--yarn 2'] ...   (N = 24 cuts from 15% to 100% of the text; env CUTS=n;
  a mode with spaces is several flags)
Logit files are cached in build/kl/ by mode and cut."""
import array, math, os, subprocess, sys
ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
text = open(sys.argv[1], errors="ignore").read()
modes = sys.argv[2:] or ["--kv8", "--kv4"]
n = int(os.environ.get("CUTS", "24"))
cuts = [int(len(text) * (0.15 + 0.85 * i / (n - 1))) for i in range(n)]
os.makedirs(os.path.join(ROOT, "build", "kl"), exist_ok=True)


def logits(mode, c):
    f = os.path.join(ROOT, "build", "kl", f"{os.path.basename(sys.argv[1])}_{mode.replace(' ', '').strip('-') or 'f16'}_{c}.bin")
    if not os.path.exists(f):
        subprocess.run([os.path.join(ROOT, "qe"), "--raw", "-p", text[:c], "-n", "1", "--bench"] + mode.split(),
                       capture_output=True, check=True, cwd=ROOT, env=dict(os.environ, QE_LOGITS=f))
    a = array.array("f"); a.frombytes(open(f, "rb").read()); return a


def logsoftmax(x):
    m = max(x); z = math.log(sum(math.exp(v - m) for v in x)) + m; return [v - z for v in x]


base = [logsoftmax(logits("", c)) for c in cuts]
for mode in modes:
    kl, top = [], 0
    for b, c in zip(base, cuts):
        q = logsoftmax(logits(mode, c))
        kl.append(sum(math.exp(x) * (x - y) for x, y in zip(b, q) if x > -30))
        top += max(range(len(b)), key=b.__getitem__) == max(range(len(q)), key=q.__getitem__)
    print(f"{mode:8s} KL mean {sum(kl) / len(kl):.5f} max {max(kl):.5f}  top-1 {top}/{len(cuts)}", flush=True)
