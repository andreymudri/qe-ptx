#!/usr/bin/env python3
"""Repetition penalties (--repeat-penalty R, --repeat-last-n N, --frequency-penalty F, --presence-penalty P; llama.cpp's
order, over the last N tokens of prompt + output):
1. the first token's logits (QE_LOGITS) with penalties equal the logits without them with the penalties applied here
   in float32, bit for bit, for a --raw prompt of special tokens (known ids), with the window longer than the prompt
   (N 64) and shorter (N 3);
2. speculative == plain (QE_NOSPEC) ids with penalties, greedy, sampled and with the draft model (when present), and the
   penalties change the output;
3. --chat with penalties: each turn equals a fresh --raw run of its conversation;
4. --batch with penalties is refused."""
import array, os, re, struct, subprocess, sys, tempfile
ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
QE = os.path.join(ROOT, "qe")
DRAFT = os.environ.get("QE_DRAFT_MODEL", os.path.join(ROOT, "build/draft/Qwen3-0.6B-Q4_K_M.gguf"))
fails = 0
def check(name, ok):
    global fails
    fails += not ok
    print(f"{name}: {'ok' if ok else 'FAIL'}")
def env(**kw):
    e = {k: v for k, v in os.environ.items() if not k.startswith("QE_")}; e.update(kw); return e
def run(args, **kw):
    return subprocess.run([QE] + args, capture_output=True, text=True, check=True, env=env(**kw))
def ids(out): return next(l for l in out.splitlines() if l.startswith("ids:")).split()[1:]

# 1. logits against a float32 oracle
SPECIAL = "<|im_start|><|im_end|><|im_end|><think></think><|im_start|><think>"
PIDS = [151644, 151645, 151645, 151667, 151668, 151644, 151667]
R, F, P = 1.3, 0.25, 0.75
def logits(extra):
    with tempfile.NamedTemporaryFile(suffix=".f32") as f:
        run(["--raw", "-n", "1", "--bench", "-p", SPECIAL] + extra, QE_LOGITS=f.name)
        a = array.array("f"); a.frombytes(open(f.name, "rb").read()); return a
# float32 arithmetic: an op on float32 values done in double and rounded once is the correctly rounded float32 result
f32 = lambda x: struct.unpack("f", struct.pack("f", x))[0]
base = logits([])
for n in (64, 3):
    got = logits(["--repeat-penalty", str(R), "--frequency-penalty", str(F), "--presence-penalty", str(P),
                  "--repeat-last-n", str(n)])
    ref = array.array("f", base); win = PIDS[-n:]
    for t in set(win):
        x = ref[t]; x = f32(x / f32(R)) if x > 0 else f32(x * f32(R))
        ref[t] = f32(x - f32(f32(win.count(t) * f32(F)) + f32(P)))
    changed = sorted(i for i in range(len(base)) if base[i] != got[i])
    check(f"first-token logits, window {n}: penalized {changed} == float32 oracle",
          got.tobytes() == ref.tobytes() and changed == sorted(set(win)))

# 2. speculative == plain
PEN = ["--repeat-penalty", "1.3", "--presence-penalty", "0.5", "--frequency-penalty", "0.2"]
PROMPTS = ["Write a Python function that prints a 5x5 multiplication table, then the same function in C.",
           "List the numbers from 1 to 40, one per line."]
for i, p in enumerate(PROMPTS):
    plain = ids(run(["-p", p, "-n", "160", "--bench", "--ids"] + PEN, QE_NOSPEC="1").stdout)
    spec = ids(run(["-p", p, "-n", "160", "--bench", "--ids"] + PEN).stdout)
    nopen = ids(run(["-p", p, "-n", "160", "--bench", "--ids"]).stdout)
    check(f"prompt {i} greedy with penalties: speculative == plain, != without penalties", spec == plain and spec != nopen)
    S = ["--temp", "0.8", "--seed", "7"]
    plain = ids(run(["-p", p, "-n", "160", "--bench", "--ids"] + PEN + S, QE_NOSPEC="1").stdout)
    spec = ids(run(["-p", p, "-n", "160", "--bench", "--ids"] + PEN + S).stdout)
    nopen = ids(run(["-p", p, "-n", "160", "--bench", "--ids"] + S).stdout)
    check(f"prompt {i} T 0.8 with penalties: speculative == plain, != without penalties", spec == plain and spec != nopen)
    if os.path.exists(DRAFT):
        d = ids(run(["-p", p, "-n", "160", "--bench", "--ids", "--draft", DRAFT] + PEN, QE_DALWAYS="1").stdout)
        plain = ids(run(["-p", p, "-n", "160", "--bench", "--ids"] + PEN, QE_NOSPEC="1").stdout)
        check(f"prompt {i} with penalties and the draft model: == plain", d == plain)
# a 1-token window with a negative presence penalty (a +8 bonus) makes the model repeat its input token, and the n-gram
# drafts then predict the repeats: a speculative row's window is its preceding draft (a row that took it from the history
# instead would lose the bonus and the run would differ from plain)
for i, p in enumerate(PROMPTS):
    W2 = ["--repeat-last-n", "1", "--presence-penalty", "-8"]
    plain = ids(run(["-p", p, "-n", "160", "--bench", "--ids"] + W2, QE_NOSPEC="1").stdout)
    spec, err = (lambda r: (ids(r.stdout), r.stderr))(run(["-p", p, "-n", "160", "--bench", "--ids"] + W2, QE_SPECSTAT="1"))
    acc = sum(int(x) for x in re.findall(r"(\d+) tokens accepted", err))
    check(f"prompt {i} window 1, presence -8: speculative == plain ({acc} n-gram drafts accepted)", spec == plain and acc > 0)
# streamed text (the per-token callback path) equals the bench path's
a = run(["-p", PROMPTS[1], "-n", "120"] + PEN).stdout
b = run(["-p", PROMPTS[1], "-n", "120"] + PEN, QE_NOSPEC="1").stdout
check("streamed text with penalties: speculative == plain", a == b and len(a) > 50)

# 3. --chat
USER = ["Name five fruits.", "Now five more, without repeating any."]
r = subprocess.run([QE, "--chat", "--ids", "-n", "60"] + PEN + [x for u in USER for x in ("-p", u)], capture_output=True,
                   check=True, env=env())
turns, rest = [], r.stdout
for _ in USER:
    m = re.match(rb"(.*?)\nids:([^\n]*)\n", rest, re.S); turns.append((m.group(1), m.group(2).split())); rest = rest[m.end():]
ok, conv = True, b""
for u, (reply, got) in zip(USER, turns):
    conv += b"<|im_start|>user\n" + u.encode() + b"<|im_end|>\n<|im_start|>assistant\n"
    f = subprocess.run([QE, "--raw", "-n", "60", "--bench", "--ids", "-p", conv + b"<think>\n\n</think>\n\n"] + [x.encode() for x in PEN],
                       capture_output=True, check=True, env=env())
    fresh = next(l for l in f.stdout.splitlines() if l.startswith(b"ids:")).split()[1:]
    ok = ok and len(got) > 0 and got == fresh[:len(got)]
    conv += reply + b"<|im_end|>\n"
check("--chat with penalties: each turn == a fresh run", ok and b"reused" in r.stderr)

# 4. refused in a batch
r = subprocess.run([QE, "--batch", "2", "-n", "4", "-p", "hi", "--repeat-penalty", "1.1"], capture_output=True, text=True)
check("--batch 2 with penalties refused", r.returncode == 2 and "single stream" in r.stderr)
print("penalty test:", "PASS" if not fails else "FAIL")
sys.exit(fails != 0)
