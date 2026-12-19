"""Multi-turn chat through the same API on both engines: Ollama (its own `ollama serve` on 127.0.0.1:11500, as
bench/ollama_bench.py; the system service is untouched) and `qe --listen`. A client that resends the whole conversation
every turn, as chat UIs do: a 4,555-token first message (the first 12 KB of docs/REPORT.md) and three short follow-ups,
greedy (temperature 0, repeat_penalty 1), 120 tokens per reply, num_ctx 8,192 on both. Per turn: wall time from the
request to the first streamed token and decode tok/s (eval_count / eval_duration). -> results/chat.json.
stdlib only; run with python3 -I. One engine at a time (VRAM)."""
import datetime, json, os, subprocess, sys, time, urllib.request
ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(ROOT, "bench"))
from ollama_bench import models_dir, MODEL   # noqa: E402  (the same model files, linked into build/)
DOC = open(os.path.join(ROOT, "docs", "REPORT.md"), encoding="utf-8").read()[:12000]
TURNS = [DOC + "\nWhat is this text about?", "Give one more detail.", "Which number in it stands out most?", "Thanks. Summarize in five words."]
OPTS = {"temperature": 0, "repeat_penalty": 1, "num_predict": 120, "num_ctx": 8192, "seed": 0}

def conversation(host, model):
    msgs, rows = [], []
    for u in TURNS:
        msgs.append({"role": "user", "content": u})
        body = json.dumps({"model": model, "messages": msgs, "stream": True, "think": False, "options": OPTS}).encode()
        t0 = time.time(); first = None; text = ""; final = None
        with urllib.request.urlopen(urllib.request.Request(f"http://{host}/api/chat", body), timeout=600) as r:
            for line in r:
                o = json.loads(line)
                if o.get("message", {}).get("content") and first is None: first = time.time() - t0
                text += o.get("message", {}).get("content", "")
                if o.get("done"): final = o
        msgs.append({"role": "assistant", "content": text})
        rows.append({"ttft_s": first, "total_s": time.time() - t0, "prompt_eval_count": final.get("prompt_eval_count"),
                     "eval_count": final["eval_count"], "decode_tok_s": final["eval_count"] / (final["eval_duration"] / 1e9)})
        print(model, rows[-1], file=sys.stderr)
    return rows

def wait(host, p):
    for _ in range(600):
        try: urllib.request.urlopen(f"http://{host}/api/version", timeout=1); return
        except OSError:
            if p.poll() is not None: raise SystemExit("server exited")
            time.sleep(0.1)
    raise SystemExit("server did not start")

res = {"date": datetime.datetime.now().isoformat(timespec="seconds"), "uptime": subprocess.getoutput("uptime"), "options": OPTS}
# Ollama
host = "127.0.0.1:11500"
env = dict(os.environ, OLLAMA_HOST=host, OLLAMA_MODELS=models_dir(), OLLAMA_NOPRUNE="1", OLLAMA_NUM_PARALLEL="1",
           OLLAMA_FLASH_ATTENTION="1", OLLAMA_KEEP_ALIVE="10m", OLLAMA_MAX_LOADED_MODELS="1")
p = subprocess.Popen(["ollama", "serve"], env=env, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
try:
    wait(host, p)
    urllib.request.urlopen(urllib.request.Request(f"http://{host}/api/generate", json.dumps(
        {"model": MODEL, "prompt": "hi", "options": {"num_predict": 1, "num_ctx": 8192}, "stream": False}).encode()), timeout=600).read()   # load
    res["ollama"] = conversation(host, MODEL)
finally:
    p.terminate(); p.wait()
time.sleep(2)
# qe
host = "127.0.0.1:11501"
p = subprocess.Popen([os.path.join(ROOT, "qe"), "--listen", host, "--ctx", "8192"] + sys.argv[1:], stderr=subprocess.DEVNULL)
try:
    wait(host, p)
    res["qe"] = conversation(host, "qe")
finally:
    p.terminate(); p.wait()
json.dump(res, open(os.path.join(ROOT, "results", "chat.json"), "w"), indent=1)
for k in ("ollama", "qe"):
    print(k, " | ".join(f"ttft {r['ttft_s']:.3f} s, {r['decode_tok_s']:.1f} tok/s" for r in res[k]))
