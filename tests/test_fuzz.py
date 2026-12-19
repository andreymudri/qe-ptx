#!/usr/bin/env python3
"""qe --listen's request path under AddressSanitizer and UBSan, without a GPU: tests/fuzz_server.c includes
src/server.c with the engine and tokenizer stubbed (one token per byte; generation emits canned replies, or random
tokens the JSON mask allows, through the server's on_token), and tests/fuzz_gen.py writes valid requests for every
endpoint and feature (chat, generate, /v1, tools, think, stop, format json / schema, long and truncated
conversations) plus mutations: JSON values swapped or deleted, bytes inserted, dropped or repeated, deep nesting.
4 seeds x 5,000 mutations at ctx 300, 1,200 and 8,192: no sanitizer report, no mask that allows nothing, and every
request handled; the runs must reach generation on all three endpoints, context truncation and the prompt stash
(saves and restores), so a harness that stops reaching them fails too. The HTTP framing (read_req) gets 2 x 4,000
requests (Content-Length or chunked bodies up to 200 KB, header case and spacing, Expect: 100-continue) written in
random fragments: valid ones decode to exactly their body, mutated ones (bytes flipped, dropped, stream cut) only
must not trip a sanitizer."""
import os, re, subprocess, sys
ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
B = os.path.join(ROOT, "build", "fuzz_server")
CUDA = os.environ.get("CUDA", "/opt/cuda")
subprocess.run(["cc", "-g", "-O1", "-fsanitize=address,undefined", "-fno-omit-frame-pointer", f"-I{CUDA}/include", "-I" + os.path.join(ROOT, "src"),
                "-Wall", "-Wno-unused-function", "-o", B, os.path.join(ROOT, "tests", "fuzz_server.c"), "-lm", "-lpthread"], check=True)
env = dict(os.environ, ASAN_OPTIONS="detect_leaks=1:abort_on_error=0", UBSAN_OPTIONS="print_stacktrace=1:halt_on_error=1")
fails, seen = 0, {}
for seed, ctx in [(11, 300), (12, 1200), (13, 8192), (14, 1200)]:
    corpus = f"{B}_{seed}.txt"
    with open(corpus, "w") as f: subprocess.run([sys.executable, "-I", os.path.join(ROOT, "tests", "fuzz_gen.py"), "5000", str(seed)], stdout=f, check=True)
    n = open(corpus, "rb").read().count(b"\n")   # lines as fgets reads them (bodies may hold \r)
    p = subprocess.run([B, corpus, str(ctx)], capture_output=True, env=env, text=True, errors="replace")
    err = [l for l in p.stderr.splitlines() if re.search(r"ERROR: |runtime error|FUZZ:|SUMMARY", l)]
    done = re.search(r"fuzz: (\d+) requests handled", p.stderr)
    for k in ["/api/chat:", "/api/generate:", "/v1/chat/completions:", "context: kept", "prompt stash: kept", "prompt stash: restored"]:
        seen[k] = seen.get(k, 0) + p.stderr.count(k)
    ok = p.returncode == 0 and not err and done and int(done.group(1)) == n
    fails += not ok
    print(f"seed {seed}, ctx {ctx}: {done.group(1) if done else '?'} of {n} requests, {'ok' if ok else 'FAIL'}")
    for l in err[:5]: print("   ", l)
for seed in (21, 22):   # the HTTP framing (read_req): valid requests in random fragments decode to their bodies
    p = subprocess.run([B, "--http", "4000", str(seed)], capture_output=True, env=env, text=True, errors="replace")
    err = [l for l in p.stderr.splitlines() if re.search(r"ERROR: |runtime error|HTTP FUZZ:|SUMMARY", l)]
    m = re.search(r"http fuzz: (\d+) requests, (\d+) parsed, (\d+) refused, (\d+) valid ones wrong", p.stderr)
    ok = p.returncode == 0 and not err and m and m.group(4) == "0" and int(m.group(2)) > 1000 and int(m.group(3)) > 100
    fails += not ok
    print(f"http framing, seed {seed}: {m.group(0) if m else '?'}: {'ok' if ok else 'FAIL'}")
    for l in err[:5]: print("   ", l)
cov = all(seen[k] > 0 for k in seen)
fails += not cov
print("reached:", ", ".join(f"{k} {v}" for k, v in seen.items()), "->", "ok" if cov else "FAIL")
print("server fuzz test:", "PASS" if not fails else "FAIL")
sys.exit(fails != 0)
