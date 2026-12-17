#!/usr/bin/env bash
# T6/T7: measure qe exactly like bench/ollama_bench.py: 3 prompts x 256 tokens single-stream,
# 10 Hz board power during decode, footprint, process-start-to-first-token. -> results/engine.json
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
pw = Power(); time.sleep(2)
res = {"date": datetime.datetime.now().isoformat(timespec="seconds"), "uptime": subprocess.getoutput("uptime"),
       "n_predict": 256, "kv_cache": "f16", "binary_bytes": os.path.getsize("qe")}
single = []
for i, p in enumerate(prompts):
    subprocess.run(["./qe", "-p", p, "-n", "8", "--bench"], capture_output=True, check=True)   # warm page cache
    t0 = time.time()
    out = subprocess.run(["./qe", "-p", p, "-n", "256", "--bench", "--json"], capture_output=True, text=True, check=True).stdout
    t1 = time.time()
    j = json.loads(out.strip().splitlines()[-1])
    # decode window ends when generation ends; process teardown is ~ms
    w, ns = pw.win(t1 - j["decode_s"], t1)
    j.update({"prompt": i, "wall_s": t1 - t0, "process_start_to_first_token_s": j["load_s"] + j["prefill_s"],
              "decode_power_w": w, "power_samples": ns, "decode_tok_per_j": (j["gen_tokens"] - 1) / (w * j["decode_s"]) if w else None})
    single.append(j); print(j, file=sys.stderr)
res["single"] = single
res["single_decode_tok_s_median"] = statistics.median(s["decode_tok_s"] for s in single)
res["single_tok_per_j_median"] = statistics.median(s["decode_tok_per_j"] for s in single if s["decode_tok_per_j"])
res["startup_s_median"] = statistics.median(s["process_start_to_first_token_s"] for s in single)
res["rss_kb_median"] = statistics.median(s["rss_kb"] for s in single)
# batched: same grid and prompts as Ollama (sequence k uses prompt k % 3), 256 tokens each, prefill included
res["batched"] = []
for n in [1, 2, 4, 8, 16, 32]:
    args = ["./qe", "--batch", str(n), "-n", "256", "--bench", "--json"] + sum([["-p", p] for p in prompts], [])
    if n == 1:
        args = ["./qe", "-p", prompts[0], "-n", "256", "--bench", "--json"]
    subprocess.run(args[:1] + ["--batch", str(max(n, 1)), "-n", "4", "--bench", "-p", "hi"], capture_output=True)  # warm
    t0 = time.time(); out = subprocess.run(args, capture_output=True, text=True, check=True).stdout; t1 = time.time()
    j = json.loads(out.strip().splitlines()[-1])
    if n == 1:
        busy = j["prefill_s"] + j["decode_s"]; toks = j["gen_tokens"]
        j = {"batch": 1, "total_s": busy, "aggregate_tok_s": toks / busy, "vram_used_mib": j["vram_used_mib"]}
    w, ns = pw.win(t1 - j["total_s"], t1)
    j.update({"n": n, "tokens": n * 256, "power_w": w, "power_samples": ns,
              "tok_per_j": n * 256 / (w * j["total_s"]) if w else None})
    res["batched"].append(j); print(j, file=sys.stderr)
pw.p.terminate()
old = json.load(open("results/engine.json")) if os.path.exists("results/engine.json") else {}
old.update(res)
json.dump(old, open("results/engine.json", "w"), indent=1)
print(json.dumps({k: v for k, v in res.items() if k != "single"}, indent=1))
PY
