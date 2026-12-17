#!/usr/bin/env python3
"""T2: Ollama baseline on this machine. Runs its own `ollama serve` on 127.0.0.1:11500 (the system
service is untouched), measures single-stream, batched, footprint/startup and energy, and writes
results/ollama.json. stdlib only; run with python3 -I."""
import datetime, json, os, shutil, statistics, subprocess, sys, threading, time, urllib.request

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
BLOB = "sha256-d3d1f4bba1791055f8906f95aa63fc80d03ddde9ae2ef8a78f46654892a8720b"
SRC = "/var/lib/ollama"
MANIFEST = "manifests/registry.ollama.ai/richardyoung/qwen3-8b-abliterated/Q4_K_M"
MODEL = "richardyoung/qwen3-8b-abliterated:Q4_K_M"
HOST = "127.0.0.1:11500"
NPRED = int(os.environ.get("NPRED", 256))
NCTX = int(os.environ.get("NCTX", 512))
PROMPTS = json.load(open(os.path.join(ROOT, "bench", "prompts.json")))


def chat(p):  # Qwen3 chat format, thinking disabled, as raw prompt so both engines see identical text
    return f"<|im_start|>user\n{p}<|im_end|>\n<|im_start|>assistant\n<think>\n\n</think>\n\n"


def models_dir():
    d = os.path.join(ROOT, "build", "ollama_models")
    os.makedirs(os.path.join(d, "blobs"), exist_ok=True)
    os.makedirs(os.path.join(d, os.path.dirname(MANIFEST)), exist_ok=True)
    shutil.copy(os.path.join(SRC, MANIFEST), os.path.join(d, MANIFEST))
    man = json.load(open(os.path.join(SRC, MANIFEST)))
    for dg in [man["config"]["digest"]] + [l["digest"] for l in man["layers"]]:
        name = dg.replace(":", "-")
        dst = os.path.join(d, "blobs", name)
        if not os.path.lexists(dst):
            os.symlink(os.path.join(SRC, "blobs", name), dst)
    return d


class Power:
    def __init__(self):
        self.p = subprocess.Popen(["nvidia-smi", "--query-gpu=timestamp,power.draw", "--format=csv,noheader,nounits",
                                   "-lms", "100"], stdout=subprocess.PIPE, text=True)
        self.samples = []
        threading.Thread(target=self._rd, daemon=True).start()

    def _rd(self):
        for line in self.p.stdout:
            try:
                self.samples.append((time.time(), float(line.split(",")[1])))
            except (ValueError, IndexError):
                pass

    def joules(self, t0, t1):
        s = [w for t, w in self.samples if t0 <= t <= t1]
        return (statistics.mean(s) * (t1 - t0), statistics.mean(s), len(s)) if s else (None, None, 0)

    def stop(self):
        self.p.terminate()


def post(path, body, timeout=600):
    r = urllib.request.Request(f"http://{HOST}{path}", data=json.dumps(body).encode(), headers={"Content-Type": "application/json"})
    return json.load(urllib.request.urlopen(r, timeout=timeout))


def gen(prompt, n=NPRED, keep=None):
    b = {"model": MODEL, "prompt": chat(prompt), "raw": True, "stream": False,
         "options": {"temperature": 0, "top_k": 1, "seed": 0, "num_predict": n, "num_ctx": NCTX}}
    if keep is not None:
        b["keep_alive"] = keep
    return post("/api/generate", b)


def tree_rss_kb(pid):
    out = subprocess.run(["ps", "-o", "pid=,ppid=,rss=,comm=", "-A"], capture_output=True, text=True).stdout
    procs = [l.split(None, 3) for l in out.splitlines()]
    kids, total, names = {str(pid)}, 0, []
    changed = True
    while changed:
        changed = False
        for p, pp, rss, c in procs:
            if pp in kids and p not in kids:
                kids.add(p); changed = True
    for p, pp, rss, c in procs:
        if p in kids:
            total += int(rss); names.append(c)
    return total, names


def vram_mib():
    out = subprocess.run(["nvidia-smi", "--query-compute-apps=pid,used_memory", "--format=csv,noheader,nounits"],
                         capture_output=True, text=True).stdout
    return sum(int(l.split(",")[1]) for l in out.splitlines() if l.strip())


def serve(parallel):
    env = dict(os.environ, OLLAMA_HOST=HOST, OLLAMA_MODELS=models_dir(), OLLAMA_NOPRUNE="1",
               OLLAMA_NUM_PARALLEL=str(parallel), OLLAMA_FLASH_ATTENTION="1", OLLAMA_KEEP_ALIVE="10m",
               OLLAMA_MAX_LOADED_MODELS="1")
    t0 = time.time()
    p = subprocess.Popen(["ollama", "serve"], env=env, stdout=subprocess.DEVNULL,
                         stderr=open(os.path.join(ROOT, "build", f"ollama_serve_p{parallel}.log"), "w"))
    for _ in range(200):
        try:
            urllib.request.urlopen(f"http://{HOST}/api/version", timeout=1); break
        except Exception:
            time.sleep(0.1)
    return p, t0


def main():
    res = {"date": datetime.datetime.now().isoformat(timespec="seconds"), "uptime": subprocess.getoutput("uptime"),
           "ollama_version": subprocess.getoutput("ollama --version"), "n_predict": NPRED,
           "settings": {"flash_attention": True, "kv_cache": "f16 (default)", "num_ctx_per_slot": NCTX}}
    pw = Power()
    time.sleep(3)
    # ---- footprint & startup (warm page cache: no root to drop it)
    du = lambda p: int(subprocess.getoutput(f"du -sbL {p}").split()[0])
    res["footprint"] = {"ollama_bin_bytes": du("/usr/bin/ollama"), "ollama_libs_bytes": du("/usr/lib/ollama")}
    srv, t_start = serve(1)
    try:
        t_req = time.time()
        r = gen(PROMPTS[0], n=1)
        t_first = time.time()
        rss, names = tree_rss_kb(srv.pid)
        res["startup"] = {"server_start_to_first_token_s": t_first - t_start, "request_to_first_token_s": t_first - t_req,
                          "load_duration_s": r["load_duration"] / 1e9, "page_cache": "warm (not dropped)"}
        res["footprint"].update({"rss_kb_server_and_runner": rss, "procs": names, "vram_mib": vram_mib()})
        # ---- single stream
        single = []
        for i, p in enumerate(PROMPTS):
            gen(p, n=8)  # warm
            t0 = time.time(); r = gen(p); t1 = time.time()
            j, w, ns = pw.joules(t1 - r["eval_duration"] / 1e9, t1)
            single.append({"prompt": i, "eval_count": r["eval_count"], "eval_tok_s": r["eval_count"] / (r["eval_duration"] / 1e9),
                           "prompt_tokens": r["prompt_eval_count"], "prompt_tok_s": r["prompt_eval_count"] / (r["prompt_eval_duration"] / 1e9),
                           "decode_power_w": w, "decode_tok_per_j": r["eval_count"] / j if j else None, "power_samples": ns,
                           "response": r["response"], "context": r.get("context")})
        res["single"] = single
        res["single_eval_tok_s_median"] = statistics.median(s["eval_tok_s"] for s in single)
        res["single_tok_per_j_median"] = statistics.median(s["decode_tok_per_j"] for s in single if s["decode_tok_per_j"])
    finally:
        srv.terminate(); srv.wait()
    # ---- batched
    res["batched"] = []
    for n in [1, 2, 4, 8, 16, 32]:
        srv, _ = serve(n)
        try:
            gen(PROMPTS[0], n=8)
            out = [None] * n

            def run(k):
                out[k] = gen(PROMPTS[k % len(PROMPTS)])
            th = [threading.Thread(target=run, args=(k,)) for k in range(n)]
            t0 = time.time()
            for t in th: t.start()
            for t in th: t.join()
            t1 = time.time()
            toks = sum(o["eval_count"] for o in out)
            j, w, ns = pw.joules(t0, t1)
            res["batched"].append({"n": n, "wall_s": t1 - t0, "tokens": toks, "aggregate_tok_s": toks / (t1 - t0),
                                   "per_stream_eval_tok_s_median": statistics.median(o["eval_count"] / (o["eval_duration"] / 1e9) for o in out),
                                   "power_w": w, "tok_per_j": toks / j if j else None, "vram_mib": vram_mib()})
            print(res["batched"][-1], file=sys.stderr)
        finally:
            srv.terminate(); srv.wait()
    idle_j, idle_w, _ = pw.joules(time.time() - 3, time.time())
    pw.stop()
    os.makedirs(os.path.join(ROOT, "results"), exist_ok=True)
    json.dump(res, open(os.path.join(ROOT, "results", "ollama.json"), "w"), indent=1)
    print(json.dumps({k: v for k, v in res.items() if k != "single"}, indent=1))
    print("single tok/s:", [round(s["eval_tok_s"], 1) for s in res["single"]])


if __name__ == "__main__":
    main()
