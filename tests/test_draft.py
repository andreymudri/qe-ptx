#!/usr/bin/env python3
"""Draft-model speculation (--draft) must give exactly the plain greedy output (QE_NOSPEC=1): ids with --bench, and the
streamed text without it. QE_DALWAYS=1 drafts with the model in every round without an in-text match (no rate choice),
QE_DWIN=16 shifts the draft's window (it sees the last 16 prompt tokens), QE_DCHAIN=1 catches the draft up one step per
position instead of in one prefill step, QE_DRAFT_PIN=1 keeps its token_embd in pinned host memory (else in VRAM). The draft's acceptance (QE_SPECSTAT) must stay high: a wrong draft forward
pass (e.g. a kernel race on its shapes) keeps the output exact but drops the acceptance to ~0.
The draft model: $QE_DRAFT_MODEL (default build/draft/Qwen3-0.6B-Q4_K_M.gguf); skipped when missing."""
import os, re, subprocess, sys
ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
DRAFT = os.environ.get("QE_DRAFT_MODEL", os.path.join(ROOT, "build/draft/Qwen3-0.6B-Q4_K_M.gguf"))
if not os.path.exists(DRAFT):
    print(f"draft model {DRAFT} missing: skipped"); sys.exit(0)
PROMPTS = ["Explain what a CPU cache is in two sentences.",
           "Write a short story about a lighthouse keeper who finds a message in a bottle.",
           "Write a Python function that prints a 5x5 multiplication table, then the same function in C."]
def qe(prompt, n, env, extra=(), bench=True):
    e = {k: v for k, v in os.environ.items() if not k.startswith("QE_D") and k != "QE_NOSPEC"}
    e.update(env)
    args = [os.path.join(ROOT, "qe"), "-p", prompt, "-n", str(n)] + (["--bench", "--ids"] if bench else []) + list(extra)
    r = subprocess.run(args, capture_output=True, text=True, cwd=ROOT, check=True, env=e)
    return r.stdout, r.stderr
def ids(out): return next(l for l in out.splitlines() if l.startswith("ids:"))
fails = 0
def check(name, ok):
    global fails
    fails += not ok
    print(f"{name}: {'ok' if ok else 'FAIL'}")
cases = [("default", {}, []), ("every round, window 16", {"QE_DALWAYS": "1", "QE_DWIN": "16"}, []),
         ("every round, chained catch-up", {"QE_DALWAYS": "1", "QE_DCHAIN": "1"}, []), ("--kv8", {}, ["--kv8"]),
         ("every round, its token_embd in pinned host memory", {"QE_DALWAYS": "1", "QE_DRAFT_PIN": "1"}, [])]
for i, p in enumerate(PROMPTS):
    ref = ids(qe(p, 200, {"QE_NOSPEC": "1"})[0])
    ref8 = ids(qe(p, 200, {"QE_NOSPEC": "1"}, ["--kv8"])[0])
    for name, env, extra in cases:
        out, err = qe(p, 200, dict(env, QE_SPECSTAT="1"), ["--draft", DRAFT] + extra)
        check(f"prompt {i} ids, {name}", ids(out) == (ref8 if "--kv8" in extra else ref) and len(ref) > 100)
        if name == "default":   # the rate choice must try the draft model (it goes first) and get drafts accepted
            m = re.search(r"draft model: (\d+) steps, (\d+) drafts, (\d+) accepted", err)
            check(f"prompt {i} draft model used by default", m is not None and int(m.group(1)) >= 1 and int(m.group(3)) >= 1)
        if name.startswith("every round"):
            m = re.search(r"draft model: (\d+) steps, (\d+) drafts, (\d+) accepted", err)
            ok = m is not None and int(m.group(1)) > 10 and int(m.group(3)) >= 0.2 * int(m.group(2))
            check(f"prompt {i} draft acceptance, {name} ({m.group(3) if m else '?'} of {m.group(2) if m else '?'})", ok)
# the draft's token_embd (128 MB) sits in VRAM when it fits (the cases above, but QE_DRAFT_PIN): the host RSS drops
rss = lambda env: int(re.search(r"RSS (\d+) MiB", qe(PROMPTS[0], 8, env, ["--draft", DRAFT])[1]).group(1))
r_v, r_p = rss({}), rss({"QE_DRAFT_PIN": "1"})
check(f"draft token_embd in VRAM: RSS {r_v} MiB vs {r_p} MiB pinned", r_p - r_v > 100)
a = qe(PROMPTS[1], 200, {}, ["--draft", DRAFT], bench=False)[0]
b = qe(PROMPTS[1], 200, {"QE_NOSPEC": "1"}, bench=False)[0]
check("prompt 1 streamed text", a == b and len(a) > 100)
# --chat with the draft: each turn prefills the draft's window again (QE_DWIN=64: it shifts between turns), and every
# turn's ids must equal the chat without speculation; the draft must be used and accepted in the later turns too
def chat(env, extra=()):
    e = {k: v for k, v in os.environ.items() if not k.startswith("QE_D") and k != "QE_NOSPEC"}; e.update(env)
    r = subprocess.run([os.path.join(ROOT, "qe"), "--chat", "--ids", "-n", "120", "-p", PROMPTS[1], "-p", PROMPTS[2],
                        "-p", "Now explain the C version line by line."] + list(extra), capture_output=True, text=True,
                       cwd=ROOT, check=True, env=e)
    return [l for l in r.stdout.splitlines() if l.startswith("ids:")], r.stderr
for name, env in [("default", {}), ("every round, window 64", {"QE_DALWAYS": "1", "QE_DWIN": "64"})]:
    got, err = chat(dict(env, QE_SPECSTAT="1"), ["--draft", DRAFT])
    ref, _ = chat({"QE_NOSPEC": "1"})
    acc = [int(m) for m in re.findall(r"draft model: \d+ steps, \d+ drafts, (\d+) accepted", err)]
    check(f"--chat, {name}: 3 turns == without speculation, drafts accepted per turn {acc}",
          got == ref and len(ref) == 3 and len(acc) == 3 and min(acc[1:]) >= 1)
# the draft's K/V kept between turns (its window offset stays 0 here): drafting in every round, the draft's drafts and
# acceptances per turn must equal those of a draft that prefills its whole window every turn (QE_NODREUSE=1)
stat = lambda err: re.findall(r"draft model: \d+ steps, \d+ drafts, \d+ accepted", err)
got, err = chat({"QE_DALWAYS": "1", "QE_SPECSTAT": "1"}, ["--draft", DRAFT])
ref, eref = chat({"QE_DALWAYS": "1", "QE_SPECSTAT": "1", "QE_NODREUSE": "1"}, ["--draft", DRAFT])
kept = [int(k) for k in re.findall(r"; draft (\d+)\)", err)]
reused = [int(k) for k in re.findall(r"\((\d+) reused;", err)]   # offset 0, the draft caught up: it keeps the same prefix
check(f"--chat, draft K/V kept between turns {kept}: same drafts as prefilling it again",
      got == ref and stat(err) == stat(eref) and len(stat(err)) == 3 and len(kept) == 3 and min(kept[1:]) > 0 and kept == reused
      and re.findall(r"; draft (\d+)\)", eref) == ["0"] * 3)
sys.exit(1 if fails else 0)
