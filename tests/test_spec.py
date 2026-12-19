#!/usr/bin/env python3
"""Speculative (prompt-lookup) single-stream decode must give exactly the plain greedy output: ids with --bench, and
the streamed text (on_token, stop at EOS) without it, against QE_NOSPEC=1. The prompts make the model repeat itself,
so 2-, 4- and 8-row verification steps run with both accepted and rejected drafts, and tree leaves are taken. Extra arguments go to qe (e.g. --kv8, --kv4)."""
import json, os, subprocess, sys
QUANT = "--kv8" in sys.argv[1:] or "--kv4" in sys.argv[1:]   # int8 / int8-K 4-bit-V cache
KV4 = "--kv4" in sys.argv[1:]   # (tensor-core attention only: no QE_FA=0 checks)
ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
PROMPTS = ["Write the numbers from 1 to 80 separated by commas, nothing else.",
           "Repeat this sentence five times: the quick brown fox jumps over the lazy dog.",
           "Write a Python function that prints a 5x5 multiplication table, then the same function in C.",
           "Explain what a CPU cache is in two sentences."]
def qe(prompt, n, nospec, bench, extra=()):
    env = dict(os.environ, QE_NOSPEC="1") if nospec else {k: v for k, v in os.environ.items() if k != "QE_NOSPEC"}
    args = [os.path.join(ROOT, "qe"), "-p", prompt, "-n", str(n)] + (["--bench", "--ids"] if bench else []) + list(extra) + sys.argv[1:]
    return subprocess.run(args, capture_output=True, text=True, cwd=ROOT, check=True, env=env).stdout
fails = 0
def setenv(**kv):   # set, returning what to restore (the suite also runs under QE_FA=0)
    old = {k: os.environ.get(k) for k in kv}
    os.environ.update(kv)
    return old
def restore(old):
    for k, v in old.items():
        if v is None: os.environ.pop(k, None)
        else: os.environ[k] = v
for i, p in enumerate(PROMPTS):
    for bench in (True, False):
        a, b = qe(p, 200, False, bench), qe(p, 200, True, bench)
        if bench:
            a, b = (next(l for l in x.splitlines() if l.startswith("ids:")) for x in (a, b))
        ok = a == b and len(a) > 100
        fails += not ok
        print(f"prompt {i} {'ids' if bench else 'text'}: {'ok' if ok else 'FAIL'}")
for i, p in enumerate(PROMPTS[:3]):   # the long-context graphs (two rows per CTA) from the first step (QE_R2POS=0), or from
    # position 100 (switching mid-generation, out of the tree-leaf graphs); --ctx 2048 sizes the kernels' shared memory
    # past its 8 KB floor (scores of 2,048 positions per row), as at the long contexts these graphs are meant for
    os.environ["QE_R2POS"] = "100" if i == 1 else "0"
    a = next(l for l in qe(p, 200, False, True, ["--ctx", "2048"]).splitlines() if l.startswith("ids:"))
    del os.environ["QE_R2POS"]
    b = next(l for l in qe(p, 200, True, True).splitlines() if l.startswith("ids:"))
    ok = a == b and len(a) > 100
    fails += not ok
    print(f"prompt {i} ids, long-context steps{' from position 100' if i == 1 else ''}, ctx 2048: {'ok' if ok else 'FAIL'}")
# past ctx 4,096 the attention kernels keep their scores in dynamic shared memory sized for ctx (the *_w1 variants of
# tools/gen_attnw.py, the tree leaf's included; attn_prefill_r2 for steps): same ids as at the request's own ctx
for i, p in enumerate(PROMPTS[:2]):
    a = next(l for l in qe(p, 200, False, True, ["--ctx", "6000"]).splitlines() if l.startswith("ids:"))
    b = next(l for l in qe(p, 200, False, True).splitlines() if l.startswith("ids:"))
    ok = a == b and len(a) > 100
    fails += not ok
    print(f"prompt {i} ids at ctx 6000: {'ok' if ok else 'FAIL'}")
    # past ctx 8,176 the scores go to global memory (the *_long kernels, prefill pairs off), as at ctx 8192
    # (prompt 1: its speculative steps take the two-row kernel from the first step, QE_R2POS=0)
    if KV4: continue
    old = setenv(QE_FA="0", **({"QE_R2POS": "0"} if i == 1 else {}))   # (the f16 cache's tensor-core kernels: below)
    a, b = (next(l for l in qe(p, 200, False, True, x).splitlines() if l.startswith("ids:")) for x in (["--ctx", "8192"], []))
    restore(old)
    ok = a == b
    fails += not ok
    print(f"prompt {i} ids, scores in global memory: {'ok' if ok else 'FAIL'}")
# tensor-core attention (the default, also under QE_FA=0 here; attn_fa_kv8 with --kv8): speculative steps
# (2-8 rows in quads) == one row per step, and each sequence of a batch == its single-stream run
old = setenv(QE_FA="1", QE_ATTNLONG="1")
fa1 = []
for i, p in enumerate(PROMPTS[:2]):
    a, b = (next(l for l in qe(p, 160, ns, True).splitlines() if l.startswith("ids:")) for ns in (False, True))
    ok = a == b and len(a) > 100
    fails += not ok; fa1.append(a.split(":", 1)[1].split())
    print(f"prompt {i} ids, attn_fa, speculative == plain: {'ok' if ok else 'FAIL'}")
args = [os.path.join(ROOT, "qe"), "--batch", "2", "-n", "160", "--bench", "--ids"] + sum([["-p", p] for p in PROMPTS[:2]], []) + sys.argv[1:]
fb = [l.split(":", 1)[1].split() for l in subprocess.run(args, capture_output=True, cwd=ROOT, check=True).stdout.decode("utf-8", "replace").splitlines() if l.startswith("ids[")]
restore(old)
ok = fb == fa1 and len(fb) == 2
fails += not ok
print(f"--batch 2, attn_fa, == single-stream: {'ok' if ok else 'FAIL'}")
args = [os.path.join(ROOT, "qe"), "--batch", "2", "-n", "160", "--bench", "--ids"] + sum([["-p", p] for p in PROMPTS[:2]], []) + sys.argv[1:]
big = lambda x: [l for l in subprocess.run(args + x, capture_output=True, cwd=ROOT, check=True).stdout.decode("utf-8", "replace").splitlines() if l.startswith("ids[")]
a, b = big(["--ctx", "6000"]), big([])
ok = a == b and len(a) == 2
fails += not ok
print(f"--batch 2 ids at ctx 6000: {'ok' if ok else 'FAIL'}")
if not KV4:
    old = setenv(QE_FA="0")   # fp32 kernels: global scores at ctx 8192 against shared ones at the request's ctx
    a, b = big(["--ctx", "8192"]), big([])
    restore(old)
    ok = a == b
    fails += not ok
    print(f"--batch 2 ids, scores in global memory: {'ok' if ok else 'FAIL'}")
for n in (1, 2):   # no speculative step at n = 1; one at n = 2
    a, b = (next(l for l in qe(PROMPTS[0], n, ns, True).splitlines() if l.startswith("ids:")) for ns in (False, True))
    ok = a == b and len(a.split()) == n + 1
    fails += not ok
    print(f"-n {n} ids: {'ok' if ok else 'FAIL'}")
# batched (B = 2, 3, 4, 6, 8): every sequence's ids against QE_NOSPEC=1 (one row per sequence per step), at the default
# row budget and at the largest one (QE_BSPEC_ROWS=16, 32 for B > 4: 3-token drafts for every sequence)
BP = PROMPTS + [p + " Keep it short." for p in PROMPTS]
for B in (2, 3, 4, 6, 8):
    for rows in ("", "16" if B <= 4 else "32"):
        args = [os.path.join(ROOT, "qe"), "--batch", str(B), "-n", "160", "--bench", "--ids"] + sum([["-p", p] for p in BP[:B]], []) + sys.argv[1:]
        run = lambda env: [l for l in subprocess.run(args, capture_output=True, cwd=ROOT, check=True, env=env).stdout.decode("utf-8", "replace").splitlines() if l.startswith("ids[")]
        env = {k: v for k, v in os.environ.items() if k not in ("QE_NOSPEC", "QE_BSPEC_ROWS")}
        a = run(dict(env, QE_BSPEC_ROWS=rows) if rows else env); b = run(dict(env, QE_NOSPEC="1"))
        ok = a == b and len(a) == B and all(len(l.split()) == 161 for l in a)
        fails += not ok
        print(f"--batch {B}{' rows ' + rows if rows else ''} ids: {'ok' if ok else 'FAIL'}")
    if not QUANT:   # (an int8 cache has no two-heads graphs: W2_POS does not apply)
        a = run(dict(env, QE_NOSPEC="1", QE_W2POS="0"))   # plain batched steps in the two-heads-per-CTA graphs
        ok = a == b and len(a) == B
        fails += not ok
        print(f"--batch {B} plain long-context steps ids: {'ok' if ok else 'FAIL'}")
    if B in (2, 3, 4):   # QE_R2POS=0: every step uses the long-context graphs (row pairs of one sequence share K/V
        # loads; a pair straddling two sequences runs two passes)
        args += ["--ctx", "2048"]   # shared memory past its floor, as above
        for rows in ("", "16"):   # default row budget, and the largest (16-row graphs: 8 row pairs per head)
            a = run(dict(env, QE_R2POS="0", **({"QE_BSPEC_ROWS": rows} if rows else {})))
            ok = a == b and len(a) == B and all(len(l.split()) == 161 for l in a)
            fails += not ok
            print(f"--batch {B}{' rows ' + rows if rows else ''} long-context steps ids: {'ok' if ok else 'FAIL'}")
# B = 16 (int8 GEMM rows, no speculation): the two-heads-per-CTA graphs from position 60 (switching mid-generation),
# with ctx 1024 (its shared memory grows with ctx), give the step graphs' ids (f16 cache only: W2_POS does not apply to an int8 cache)
if not QUANT:
    BP16 = [p + f" ({k})" for k in range(2) for p in BP]
    args = [os.path.join(ROOT, "qe"), "--batch", "16", "-n", "96", "--bench", "--ids"] + sum([["-p", p] for p in BP16], []) + sys.argv[1:]
    run = lambda env, x=(): [l for l in subprocess.run(args + list(x), capture_output=True, cwd=ROOT, check=True, env=env).stdout.decode("utf-8", "replace").splitlines() if l.startswith("ids[")]
    a, b = run(dict(os.environ, QE_W2POS="60"), ["--ctx", "1024"]), run(dict(os.environ))   # (16 x 2048 positions of KV do not fit)
    ok = a == b and len(a) == 16 and all(len(l.split()) == 97 for l in a)
    fails += not ok
    print(f"--batch 16 plain long-context steps from position 60, ctx 1024, ids: {'ok' if ok else 'FAIL'}")
    # batches > 8 read token_embd on the device: in VRAM when it fits after the cache (default), else (QE_PINEMBD=1)
    # mapped pinned host memory; the same ids, and the VRAM table keeps the host RSS low
    c = run(dict(os.environ, QE_PINEMBD="1"))
    jr = lambda env: json.loads(subprocess.run([os.path.join(ROOT, "qe"), "--batch", "16", "-n", "8", "--bench", "--json"] + sum([["-p", p] for p in BP16], []) + sys.argv[1:],
                                               capture_output=True, text=True, cwd=ROOT, check=True, env=env).stdout.strip().splitlines()[-1])["rss_kb"]
    rv, rp = jr(dict(os.environ)), jr(dict(os.environ, QE_PINEMBD="1"))
    ok = c == b and rv < 400000 and rp - rv > 250000
    fails += not ok
    print(f"--batch 16 token_embd pinned in host memory: the same ids; RSS {rv // 1024} MiB in VRAM vs {rp // 1024} MiB pinned: {'ok' if ok else 'FAIL'}")
# the embedded n-gram table loads and its drafts are taken and accepted on ordinary prose (not only on repeats); its
# fallback section loads and drafts when nothing else does
o = subprocess.run([os.path.join(ROOT, "qe"), "-p", PROMPTS[3], "-n", "200", "--bench"] + sys.argv[1:], capture_output=True,
                   text=True, cwd=ROOT, check=True, env=dict(os.environ, QE_SPECSTAT="1")).stderr
st = [l for l in o.splitlines() if "n-gram table" in l]
nums = [int(w) for w in st[0].replace(",", " ").split() if w.isdigit()] if st else []
ok = len(nums) == 8 and nums[0] > 1000 and nums[1] > 1000 and nums[2] > 1000 and nums[3] >= 5 and nums[4] >= 3 and nums[5] > 10000 and nums[6] >= 3
fails += not ok
print(f"n-gram drafts: {'ok' if ok else 'FAIL'} ({st[0].strip() if st else 'no stats line'})")
# long in-text matches (>= 3 tokens) draft up to 7 tokens into 8-row steps; on a repeat most of them are accepted
o = subprocess.run([os.path.join(ROOT, "qe"), "-p", PROMPTS[1], "-n", "200", "--bench"] + sys.argv[1:], capture_output=True,
                   text=True, cwd=ROOT, check=True, env=dict(os.environ, QE_SPECSTAT="1")).stderr
st = [l for l in o.splitlines() if "8-row steps" in l]
nums = [int(w) for w in st[0].replace(",", " ").split() if w.isdigit()] if st else []
ok = len(nums) == 2 and nums[0] >= 3 and nums[1] > 3 * nums[0]
fails += not ok
print(f"8-row steps: {'ok' if ok else 'FAIL'} ({st[0].strip() if st else 'no stats line'})")
# tree speculation (f16 cache): a leaf row checks an alternative first draft token; on the counting prompt some are
# taken (a taken leaf adds its own next token, and its scratch K/V becomes the position's; dropping that copy
# (QE_TREE_NOCOPY=1) or reading the cache row instead of the scratch row breaks the ids comparisons above). The fp32
# attention kernels only (QE_FA=0): the tensor-core ones have no tree
if not QUANT and os.environ.get("QE_FA") == "0":
    o = subprocess.run([os.path.join(ROOT, "qe"), "-p", PROMPTS[0], "-n", "200", "--bench"] + sys.argv[1:], capture_output=True,
                       text=True, cwd=ROOT, check=True, env=dict(os.environ, QE_SPECSTAT="1")).stderr
    st = [l for l in o.splitlines() if "tree leaves" in l]
    nums = [int(w) for w in st[0].replace(",", " ").replace(";", " ").split() if w.isdigit()] if st else []
    ok = len(nums) >= 2 and nums[0] >= 10 and nums[1] >= 3
    fails += not ok
    print(f"tree leaves: {'ok' if ok else 'FAIL'} ({st[0].strip() if st else 'no stats line'})")
# single stream reads token_embd rows from the file per position (host-fed embeddings): no 350 MB pinned copy
# sampling (--temp, min-p 0.05): the noise is a hash of (seed, KV slot, position), so speculative steps keep a draft
# only where it equals the sample, and ids equal QE_NOSPEC=1's; batch sequence 0 equals the single stream, a batch
# equals its stepwise run, another seed or the greedy run give other ids (on an open-ended prompt: the repetitive ones
# are near-certain at every token, so every seed samples their greedy ids)
POEM = "Write a short poem about the sea."
SAMP = ["--temp", "0.8", "--seed", "7"]
ids1 = lambda out: next(l for l in out.splitlines() if l.startswith("ids:"))
idsb = lambda out: [l.split(":", 1)[1] for l in out.splitlines() if l.startswith("ids[")]
for i, p in [(0, PROMPTS[0]), (1, PROMPTS[1]), ("poem", POEM)]:
    a, b = ids1(qe(p, 200, False, True, SAMP)), ids1(qe(p, 200, True, True, SAMP))
    ta, tb = qe(p, 200, False, False, SAMP), qe(p, 200, True, False, SAMP)
    ok = a == b and ta == tb and len(a) > 100
    if p == POEM: ok = ok and a != ids1(qe(p, 200, False, True)) and a != ids1(qe(p, 200, False, True, ["--temp", "0.8", "--seed", "8"]))
    fails += not ok
    print(f"prompt {i} --temp 0.8: speculative == plain (ids and text){', != greedy, != seed 8' if p == POEM else ''}: {'ok' if ok else 'FAIL'}")
bat = idsb(qe(POEM, 64, False, True, SAMP + ["--batch", "4", "-p", PROMPTS[1]]))
old_env = setenv(QE_STEPWISE="1")
stp = idsb(qe(POEM, 64, False, True, SAMP + ["--batch", "4", "-p", PROMPTS[1]]))
restore(old_env)
one = ids1(qe(POEM, 64, False, True, SAMP)).split(":", 1)[1]
ok = len(bat) == 4 and bat == stp and bat[0] == one and bat[0] != bat[2]
fails += not ok
print(f"--temp 0.8 --batch 4: sequence 0 == single stream, == stepwise, same prompt in slot 2 sampled apart: {'ok' if ok else 'FAIL'}")
import json
j = json.loads(subprocess.run([os.path.join(ROOT, "qe"), "-p", PROMPTS[3], "-n", "16", "--bench", "--json"] + sys.argv[1:],
                              capture_output=True, text=True, cwd=ROOT, check=True).stdout.strip().splitlines()[-1])
ok = j["rss_kb"] < 400000
fails += not ok
print(f"single-stream RSS {j['rss_kb'] // 1024} MiB < 390 MiB: {'ok' if ok else 'FAIL'}")
# so do batches of up to 8 (their speculative steps sync with the host anyway); the --batch ids above compare those
# staged rows, one per (sequence, position), against QE_NOSPEC=1, which falls back to the pinned table
j = json.loads(subprocess.run([os.path.join(ROOT, "qe"), "--batch", "8", "-n", "16", "--bench", "--json"] + sum([["-p", p] for p in BP], [])
                              + sys.argv[1:], capture_output=True, text=True, cwd=ROOT, check=True).stdout.strip().splitlines()[-1])
ok = j["rss_kb"] < 400000
fails += not ok
print(f"--batch 8 RSS {j['rss_kb'] // 1024} MiB < 390 MiB: {'ok' if ok else 'FAIL'}")
print("speculative decode test" + (" " + " ".join(sys.argv[1:]) if sys.argv[1:] else "") + ":", "PASS" if not fails else "FAIL")
sys.exit(fails != 0)
