#!/usr/bin/env python3
"""Chunked prefill (up to 32 prompt positions per graph, padded to 2, 4, 8, 16 or 32 rows, the GEMM from 8 rows)
must leave the same KV cache as feeding the prompt one token per step: the first 24 generated ids of `qe --raw -p P`
must equal sequence 0 of `QE_STEPWISE=1 qe --raw --batch 2 -p P -p P` (lock-step, no prefill). Prompt lengths cover
every padded size, full 32-position chunks and prompts of two to five chunks; 420 words, and 150 under QE_NOPIPE, run
the chunks after the pipelined load as pair graphs (two chunks on parallel branches), a lone full chunk and a tail;
QE_PAIR_DELAY holds each pair's first chunk back, so a missing wait between the branches changes the last token's
logits (compared with QE_TOP2 against QE_NOPAIR=1; the ids of this repeated phrase do not change).
Batched prefill with prefix sharing (a sequence copies the K/V of an earlier one's common prompt prefix, in levels):
every sequence of `qe --raw --batch 8` over prompts that nest (20 < 45 < 70 words: levels 0, 1, 2), one unrelated
prompt and four repeats must equal the same batch under QE_STEPWISE."""
import os, re, subprocess, sys, time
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
for k, pe in [(k, None) for k in (1, 2, 3, 5, 7, 12, 20, 32, 33, 40, 63, 64, 65, 90, 150, 420)] + [(150, "QE_NOPIPE"),
                                                                                                (420, "QE_PAIR_DELAY")]:
    out, err = run(["-p", text(k)], dict(os.environ, **{pe: "1" if pe == "QE_NOPIPE" else "40"}) if pe else None)
    np_ = int(re.search(r"prompt (\d+) tok", err).group(1))
    single = next(l for l in out.splitlines() if l.startswith("ids:")).split()[1:]
    bout, _ = run(["--batch", "2", "-p", text(k), "-p", text(k)], dict(os.environ, QE_STEPWISE="1"))
    step = next(l for l in bout.splitlines() if l.startswith("ids[0]")).split(":", 1)[1].split()
    ok = single == step
    if pe or k == 420:   # pair graphs: the repeated-phrase ids barely react to one corrupted row, so also require the
        # last token's two best logits to equal the one-chunk-per-graph run's (a missing branch wait changes them)
        top = lambda ev: next(l for l in run(["-p", text(k)], dict(os.environ, QE_TOP2="1", **ev))[0].splitlines()
                              if l.startswith("top2:"))
        ev = {pe: "1" if pe == "QE_NOPIPE" else "40"} if pe else {}
        ok = ok and top(ev) == top(dict(ev, QE_NOPAIR="1"))
    fails += not ok
    print(f"{k:3d} words -> {np_:3d} prompt tokens{' (' + pe + ')' if pe else ''}: prefill == stepwise over 24 tokens: {'ok' if ok else 'FAIL'}")
# int8 cache: attn_fa_kv8 (QE_FA=0: prefill attn_prefill_r2w2_kv8, steps attn_decode_kv8); --kv4 (int8 K, 4-bit V:
# attn_fa_kv4 only, so not under QE_FA=0). (The batch runs stepwise, without prefix sharing: the nested-prefix
# batch below tests --kv4's K/V prefix copies)
for kv, k in [(kv, k) for kv in ("--kv8", "--kv4") for k in (90, 420) if kv == "--kv8" or os.environ.get("QE_FA") != "0"]:
    out, _ = run([kv, "-p", text(k)])
    single = next(l for l in out.splitlines() if l.startswith("ids:")).split()[1:]
    bout, _ = run([kv, "--batch", "2", "-p", text(k), "-p", text(k)], dict(os.environ, QE_STEPWISE="1"))
    steps = [next(l for l in bout.splitlines() if l.startswith(f"ids[{i}]")).split(":", 1)[1].split() for i in (0, 1)]
    ok = single == steps[0] == steps[1] and len(single) == 24
    fails += not ok
    print(f"{k:3d} words {kv}: prefill == stepwise over 24 tokens: {'ok' if ok else 'FAIL'}")
# tensor-core attention (the f16 cache's default; forced here, also under QE_FA=0): prefill quads of 4 rows, steps of one row,
# batched steps (one pass per slot in a quad), and the nested-prefix batch below
FA = dict(os.environ, QE_FA="1", QE_ATTNLONG="1")
for k in (90, 420):
    out, _ = run(["-p", text(k)], FA)
    single = next(l for l in out.splitlines() if l.startswith("ids:")).split()[1:]
    bout, _ = run(["--batch", "2", "-p", text(k), "-p", text(k)], dict(FA, QE_STEPWISE="1"))
    step = next(l for l in bout.splitlines() if l.startswith("ids[0]")).split(":", 1)[1].split()
    ok = single == step and len(single) == 24
    fails += not ok
    print(f"{k:3d} words, attn_fa: prefill == stepwise over 24 tokens: {'ok' if ok else 'FAIL'}")
ps = ["-p", text(20), "-p", text(45), "-p", text(70), "-p", "zebras " + text(30)]
def ids(out): return [l for l in out.splitlines() if l.startswith("ids[")]
shared, _ = run(["--batch", "8"] + ps)
step, _ = run(["--batch", "8"] + ps, dict(os.environ, QE_STEPWISE="1"))
ok = ids(shared) == ids(step) and len(ids(step)) == 8
fails += not ok
print(f"batch 8, nested prompt prefixes (shared K/V) == stepwise over 24 tokens: {'ok' if ok else 'FAIL'}")
shared, _ = run(["--batch", "8"] + ps, FA)
step, _ = run(["--batch", "8"] + ps, dict(FA, QE_STEPWISE="1"))
ok = ids(shared) == ids(step) and len(ids(step)) == 8
fails += not ok
print(f"batch 8, nested prompt prefixes, attn_fa == stepwise over 24 tokens: {'ok' if ok else 'FAIL'}")
if os.environ.get("QE_FA") != "0":   # --kv4: K and V rows of different sizes, each copied with its own
    shared, _ = run(["--kv4", "--batch", "8"] + ps)
    step, _ = run(["--kv4", "--batch", "8"] + ps, dict(os.environ, QE_STEPWISE="1"))
    ok = ids(shared) == ids(step) and len(ids(step)) == 8
    fails += not ok
    print(f"batch 8, nested prompt prefixes, --kv4 == stepwise over 24 tokens: {'ok' if ok else 'FAIL'}")
# past the token_embd staging ring (1,024 device rows per slot, engine.c embd_row): the last prompt token's row must be
# staged after the prefill, single stream and batched (staged before, it was overwritten: first id wrong)
k = 1200
out, err = run(["-p", text(k)])
np_ = int(re.search(r"prompt (\d+) tok", err).group(1))
single = next(l for l in out.splitlines() if l.startswith("ids:")).split()[1:]
bat, _ = run(["--batch", "2", "-p", text(k), "-p", text(k) + " zebras"])
bout, _ = run(["--batch", "2", "-p", text(k), "-p", text(k) + " zebras"], dict(os.environ, QE_STEPWISE="1"))
ok = np_ > 1024 + 24 and single == ids(bout)[0].split(":", 1)[1].split() and ids(bat) == ids(bout) and len(single) == 24
fails += not ok
print(f"{k} words -> {np_} prompt tokens (past the staging ring), single and batch == stepwise: {'ok' if ok else 'FAIL'}")
# the host side of the staging is a ring too (4,096 rows per slot; QE_HRING for tests): a 100-row ring (one part-filled
# 256-row block) wraps 12 times in this prompt, and one prefill launch stages up to 256 positions, so the host reuses
# rows whose copies have not run unless it waits on the block's event (without the wait: other ids), single and batched
hr = dict(os.environ, QE_HRING="100")
ok = run(["-p", text(k)], hr)[0] == out and ids(run(["--batch", "2", "-p", text(k), "-p", text(k) + " zebras"], hr)[0]) == ids(bat)
fails += not ok
print(f"{k} words, a 100-row host staging ring (wraps 12 times): the same ids, single and batch: {'ok' if ok else 'FAIL'}")
# no cache flag and an f16 cache that cannot fit on this card (4 x 7,000 positions: 4.1 GB; ~2.9 GB free next to the
# weights): the engine takes the int8 one, says so, and gives --kv8's ids
auto, aerr = run(["--batch", "4", "--ctx", "7000"] + ps)
kv8o, _ = run(["--kv8", "--batch", "4", "--ctx", "7000"] + ps)
ok = "using the int8 one" in aerr and ids(auto) == ids(kv8o) and len(ids(auto)) == 4
fails += not ok
print(f"batch 4 x ctx 7000, no cache flag: falls back to --kv8: {'ok' if ok else 'FAIL'}")
# --yarn F (YaRN RoPE scaling, contexts past the trained 40,960): the table qe builds equals HF transformers'
# _compute_yarn_parameters (beta_fast 32, beta_slow 1, original context 32,768, attention factor 0.1 ln F + 1 on cos and
# sin), recomputed here; prefill == stepwise with it; a ctx past 40,960 needs it (and runs with it)
import array, math, tempfile
def hf_yarn(F, dim=128, base=1e6, orig=32768):
    cd = lambda r: dim * math.log(orig / (r * 2 * math.pi)) / (2 * math.log(base))
    lo, hi = max(math.floor(cd(32)), 0), min(math.ceil(cd(1)), dim - 1)
    if lo == hi: hi += 0.001
    out = []
    for i in range(dim // 2):
        ext = 1 - min(1, max(0, (i - lo) / (hi - lo)))
        pf = base ** (2 * i / dim)
        out.append(1 / (F * pf) * (1 - ext) + 1 / pf * ext)
    return out, 0.1 * math.log(F) + 1
with tempfile.TemporaryDirectory() as td:
    f = os.path.join(td, "rope.bin")
    out, _ = run(["--yarn", "1.5", "--ctx", "300", "-p", text(20)], dict(os.environ, QE_ROPE=f))
    t = array.array("f"); t.frombytes(open(f, "rb").read())
inv, ms = hf_yarn(1.5)
worst = max(abs(t[(p * 64 + i) * 2 + j] - (math.cos, math.sin)[j](p * inv[i]) * ms)
            for p in range(0, 300, 7) for i in range(64) for j in (0, 1))
single = next(l for l in out.splitlines() if l.startswith("ids:")).split()[1:]
top = lambda a: next(l for l in run(a + ["-p", text(20)], dict(os.environ, QE_TOP2="1"))[0].splitlines() if l.startswith("top2:"))
bout, _ = run(["--yarn", "1.5", "--batch", "2", "-p", text(20), "-p", text(20)], dict(os.environ, QE_STEPWISE="1"))
step = next(l for l in bout.splitlines() if l.startswith("ids[0]")).split(":", 1)[1].split()
ok = len(t) == 300 * 128 and worst < 1e-6 and single == step and len(single) == 24 and top(["--yarn", "1.5"]) != top([])
fails += not ok
print(f"--yarn 1.5: RoPE table == HF yarn (max err {worst:.1e}), prefill == stepwise, logits differ from no --yarn: {'ok' if ok else 'FAIL'}")
r = subprocess.run([QE, "--raw", "-n", "1", "--ctx", "41000", "-p", "hi"], capture_output=True, text=True)
ok = r.returncode != 0 and "--yarn" in r.stderr
r = subprocess.run([QE, "--raw", "-n", "1", "--kv4", "--yarn", "1.25", "--ctx", "41000", "-p", "hi"], capture_output=True, text=True)
ok = ok and r.returncode != 0 and "--yarn F allows" in r.stderr   # 1.25 x 32,768 = 40,960
for _ in range(10):   # 41,000 positions need ~2.7 GB beside the weights: within ~40 MiB of what this card has free
    # next to the desktop, whose own use moves; a refusal for free VRAM (and only that) is tried again
    r = subprocess.run([QE, "--raw", "-n", "1", "--kv4", "--yarn", "1.3", "--ctx", "41000", "-p", "hi"], capture_output=True,
                       text=True, env=dict(os.environ, QE_FA="1"))   # --kv4 needs the tensor-core attention
    if r.returncode == 0 or "MiB of VRAM free" not in r.stderr: break
    time.sleep(3)
ok = ok and r.returncode == 0
fails += not ok
print(f"ctx 41,000: refused without --yarn and with --yarn 1.25, runs with --yarn 1.3 --kv4: {'ok' if ok else 'FAIL'}")
# --chat keeps the KV cache between turns and prefills from the longest cached prefix (here past a 150-word first
# message, so the rest starts mid-chunk): every turn's ids must equal a fresh --raw run of the conversation the turn
# rendered (earlier replies as printed, without the empty think block), greedy and sampled.
USER = [text(150) + " Summarize that in one sentence.", "Now in French, and also translate this: " + text(60),
        "Which word did you translate first?"]   # turn 2 prefills > 64 rows from an offset: pair graphs
def chat_turns(extra):
    r = subprocess.run([QE, "--chat", "--ids", "-n", "40"] + extra + [a for u in USER for a in ("-p", u)],
                       capture_output=True, check=True)
    turns, rest = [], r.stdout   # per turn: reply bytes + b"\n" + b"ids: ...\n"
    for _ in USER:
        m = re.match(rb"(.*?)\nids:([^\n]*)\n", rest, re.S); turns.append((m.group(1), m.group(2).split())); rest = rest[m.end():]
    return turns, [int(x) for x in re.findall(rb"\((\d+) reused\)", r.stderr)], [int(x) for x in re.findall(rb"prompt (\d+) tok \(", r.stderr)]
for extra in ([], ["--temp", "0.8", "--seed", "7"]):
    turns, reused, prompts = chat_turns(extra)
    ok, conv = len(reused) == 3 and reused[1] > 150 and reused[2] > reused[1], b""
    for u, (reply, got) in zip(USER, turns):
        conv += b"<|im_start|>user\n" + u.encode() + b"<|im_end|>\n<|im_start|>assistant\n"
        r = subprocess.run([QE, "--raw", "-n", "40", "--bench", "--ids", "-p", conv + b"<think>\n\n</think>\n\n"] + extra,
                           capture_output=True, check=True)
        fresh = next(l for l in r.stdout.splitlines() if l.startswith(b"ids:")).split()[1:]
        ok = ok and (len(got) == 40 or got[-1] == b"151645") and got == fresh[:len(got)]   # full length or <|im_end|>
        conv += reply + b"<|im_end|>\n"
    fails += not ok
    rows = [b - 1 - a for a, b in zip(reused, prompts)]
    ok = ok and max(rows[1:]) >= 64
    print(f"--chat {' '.join(extra) or 'greedy'}: 3 turns, {rows} rows prefilled, {reused} tokens reused, each == a fresh run of its conversation: {'ok' if ok else 'FAIL'}")
print("prefill test:", "PASS" if not fails else "FAIL")
sys.exit(fails != 0)
