#!/usr/bin/env bash
# T6/T7: measure qe exactly like bench/ollama_bench.py: 3 prompts x 256 tokens single-stream,
# 10 Hz board power during decode, footprint (per-process VRAM via nvidia-smi, like Ollama),
# startup = wall clock from spawning qe to its first generated token (Ollama: spawn serve -> first token). -> results/engine.json
set -euo pipefail
cd "$(dirname "$0")/.."
make -s qe
nice -n 19 python3 -I - "$@" <<'PY'
import datetime, json, os, statistics, subprocess, sys, threading, time
prompts = json.load(open("bench/prompts.json"))
class Power:
    def __init__(s):
        s.p = subprocess.Popen(["nvidia-smi", "--query-gpu=power.draw", "--format=csv,noheader,nounits", "-lms", "100"],
                               stdout=subprocess.PIPE, text=True); s.v = []
        threading.Thread(target=s.rd, daemon=True).start()
    def rd(s):
        for l in s.p.stdout:
            try: s.v.append((time.time(), float(l)))
            except ValueError: pass
    def win(s, a, b):
        x = [w for t, w in s.v if a <= t <= b]; return (statistics.mean(x), len(x)) if x else (None, 0)
class Vram:
    """max per-process VRAM of the running qe, the same nvidia-smi query bench/ollama_bench.py uses"""
    def __init__(s, pid):
        s.pid, s.mib, s.run = str(pid), 0, True
        threading.Thread(target=s.loop, daemon=True).start()
    def loop(s):
        while s.run:
            out = subprocess.run(["nvidia-smi", "--query-compute-apps=pid,used_memory", "--format=csv,noheader,nounits"],
                                 capture_output=True, text=True).stdout
            for l in out.splitlines():
                p, m = [x.strip() for x in l.split(",")]
                if p == s.pid: s.mib = max(s.mib, int(m))
            time.sleep(0.05)
def run_qe(args):
    """-> (stdout, spawn time, max process VRAM MiB)"""
    t0 = time.time(); p = subprocess.Popen(args, stdout=subprocess.PIPE, stderr=subprocess.DEVNULL, text=True)
    v = Vram(p.pid); out = p.communicate()[0]; v.run = False
    if p.returncode: raise SystemExit(f"{args} failed")
    return out, t0, v.mib
pw = Power(); time.sleep(2)
res = {"date": datetime.datetime.now().isoformat(timespec="seconds"), "uptime": subprocess.getoutput("uptime"),
       "n_predict": 256, "kv_cache": "f16", "binary_bytes": os.path.getsize("qe")}
single = []
for i, p in enumerate(prompts):
    subprocess.run(["./qe", "-p", p, "-n", "8", "--bench"], capture_output=True, check=True)   # warm page cache
    out, t0, vram = run_qe(["./qe", "-p", p, "-n", "256", "--bench", "--json"])
    t1 = time.time()
    j = json.loads(out.strip().splitlines()[-1])
    j["vram_process_mib"] = vram
    # decode window ends when generation ends; process teardown is ~ms
    w, ns = pw.win(t1 - j["decode_s"], t1)
    j.update({"prompt": i, "wall_s": t1 - t0, "process_start_to_first_token_s": j["first_token_unix"] - t0,
              "decode_power_w": w, "power_samples": ns, "decode_tok_per_j": (j["gen_tokens"] - 1) / (w * j["decode_s"]) if w else None})
    single.append(j); print(j, file=sys.stderr)
res["single"] = single
# the same single-stream runs without speculative decoding (QE_NOSPEC: one token per step), for comparison
os.environ["QE_NOSPEC"] = "1"; nospec = []
for i, p in enumerate(prompts):
    out, t0, vram = run_qe(["./qe", "-p", p, "-n", "256", "--bench", "--json"]); t1 = time.time()
    j = json.loads(out.strip().splitlines()[-1]); w, ns = pw.win(t1 - j["decode_s"], t1)
    nospec.append((j["decode_tok_s"], (j["gen_tokens"] - 1) / (w * j["decode_s"]) if w else None))
del os.environ["QE_NOSPEC"]
res["single_nospec_decode_tok_s_median"] = statistics.median(a for a, _ in nospec)
res["single_nospec_tok_per_j_median"] = statistics.median(b for _, b in nospec if b)
res["single_decode_tok_s_median"] = statistics.median(s["decode_tok_s"] for s in single)
res["single_tok_per_j_median"] = statistics.median(s["decode_tok_per_j"] for s in single if s["decode_tok_per_j"])
res["startup_s_median"] = statistics.median(s["process_start_to_first_token_s"] for s in single)
res["rss_kb_median"] = statistics.median(s["rss_kb"] for s in single)
res["vram_process_mib_median"] = statistics.median(s["vram_process_mib"] for s in single)
# batched: same grid and prompts as Ollama (sequence k uses prompt k % 3), 256 tokens each, prefill included
res["batched"] = []
for n in [1, 2, 4, 8, 16, 32]:
    args = ["./qe", "--batch", str(n), "-n", "256", "--bench", "--json"] + sum([["-p", p] for p in prompts], [])
    if n == 1:
        args = ["./qe", "-p", prompts[0], "-n", "256", "--bench", "--json"]
    subprocess.run(args[:1] + ["--batch", str(max(n, 1)), "-n", "4", "--bench", "-p", "hi"], capture_output=True)  # warm
    out, t0, vram = run_qe(args); t1 = time.time()
    j = json.loads(out.strip().splitlines()[-1])
    if n == 1:
        busy = j["prefill_s"] + j["decode_s"]; toks = j["gen_tokens"]
        j = {"batch": 1, "total_s": busy, "aggregate_tok_s": toks / busy, "vram_used_mib": j["vram_used_mib"]}
    j["vram_process_mib"] = vram
    w, ns = pw.win(t1 - j["total_s"], t1)
    j.update({"n": n, "tokens": n * 256, "power_w": w, "power_samples": ns,
              "tok_per_j": n * 256 / (w * j["total_s"]) if w else None})
    res["batched"].append(j); print(j, file=sys.stderr)
# the same B = 32 run without prefix sharing (every sequence prefills its whole prompt), for an apples-to-apples row
os.environ["QE_NOSHARE"] = "1"
out, t0, vram = run_qe(["./qe", "--batch", "32", "-n", "256", "--bench", "--json"] + sum([["-p", p] for p in prompts], []))
del os.environ["QE_NOSHARE"]
j = json.loads(out.strip().splitlines()[-1]); j["vram_process_mib"] = vram
res["batched32_noshare"] = j; print(j, file=sys.stderr)
pw.p.terminate()
old = json.load(open("results/engine.json")) if os.path.exists("results/engine.json") else {}
old.update(res)
json.dump(old, open("results/engine.json", "w"), indent=1)
print(json.dumps({k: v for k, v in res.items() if k != "single"}, indent=1))
PY
