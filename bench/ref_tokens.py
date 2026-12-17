#!/usr/bin/env python3
"""Reference token ids from Ollama's bundled llama-server (same ggml build Ollama runs): prompt ids via
/tokenize and 64 greedy completion ids via /completion. Writes results/ref_tokens.json."""
import json, os, subprocess, sys, time, urllib.request
ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
MODEL = "/var/lib/ollama/blobs/sha256-d3d1f4bba1791055f8906f95aa63fc80d03ddde9ae2ef8a78f46654892a8720b"
PROMPTS = json.load(open(os.path.join(ROOT, "bench", "prompts.json")))
chat = lambda p: f"<|im_start|>user\n{p}<|im_end|>\n<|im_start|>assistant\n<think>\n\n</think>\n\n"
URL = "http://127.0.0.1:11600"
def post(path, body):
    r = urllib.request.Request(URL + path, data=json.dumps(body).encode(), headers={"Content-Type": "application/json"})
    return json.load(urllib.request.urlopen(r, timeout=600))
env = dict(os.environ, LD_LIBRARY_PATH="/usr/lib/ollama:/usr/lib/ollama/cuda_v13")
srv = subprocess.Popen(["/usr/lib/ollama/llama-server", "-m", MODEL, "-ngl", "99", "-c", "2048", "-np", "1", "--port", "11600"],
                       env=env, stdout=subprocess.DEVNULL, stderr=open(os.path.join(ROOT, "build", "ref_server.log"), "w"))
try:
    for _ in range(600):
        try: urllib.request.urlopen(URL + "/health", timeout=1); break
        except Exception: time.sleep(0.2)
    out = []
    extra = ["Hello world", "  leading spaces\tand\ttabs\n\nnewlines", "naïve café 日本語 🤖 1234567 x+y=z", "don't won't I'm we'll"]
    for p in PROMPTS + extra:
        ids = post("/tokenize", {"content": chat(p) if p in PROMPTS else p, "add_special": False, "parse_special": True})["tokens"]
        rec = {"prompt": p, "chat": p in PROMPTS, "ids": ids}
        if p in PROMPTS:
            c = post("/completion", {"prompt": ids, "n_predict": 64, "temperature": 0, "top_k": 1, "seed": 0,
                                     "return_tokens": True, "cache_prompt": False})
            rec["greedy_ids"] = c.get("tokens"); rec["greedy_text"] = c["content"]
        out.append(rec)
    json.dump(out, open(os.path.join(ROOT, "results", "ref_tokens.json"), "w"), indent=1, ensure_ascii=False)
    for r in out: print(len(r["ids"]), r["ids"][:12], (r.get("greedy_ids") or [])[:8])
finally:
    srv.terminate(); srv.wait()
