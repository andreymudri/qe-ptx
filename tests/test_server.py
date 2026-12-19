#!/usr/bin/env python3
"""qe --listen (the Ollama-compatible API, src/server.c). Oracle: the CLI. With the same options, a reply equals the text
`qe` prints for the same rendered conversation (--raw), greedy, sampled and with penalties; requests alternate option
sets, so the step graphs are captured again between them. Also: a later turn keeps the KV cache of the common prefix
(and still equals the CLI); streamed chunks are valid NDJSON and UTF-8 whose concatenation is the non-streamed reply;
a client that disconnects mid-stream ends the generation and the next request is still exact; JSON escapes (\\u,
surrogate pairs) decode to the same prompt; bad JSON, tools and unknown paths are refused. With the draft model
(when present) the greedy reply is the same."""
import http.client, json, os, re, socket, subprocess, sys, time
ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
QE = os.path.join(ROOT, "qe")
DRAFT = os.environ.get("QE_DRAFT_MODEL", os.path.join(ROOT, "build/draft/Qwen3-0.6B-Q4_K_M.gguf"))
fails = 0
def check(name, ok):
    global fails
    fails += not ok
    print(f"{name}: {'ok' if ok else 'FAIL'}")
ENV = {k: v for k, v in os.environ.items() if not k.startswith("QE_")}

def free_port():
    s = socket.socket(); s.bind(("127.0.0.1", 0)); p = s.getsockname()[1]; s.close(); return p
class Server:
    def __init__(self, extra=()):
        self.port = free_port()
        self.log = open(os.path.join(ROOT, "build", f"test_server_{self.port}.log"), "w+")
        self.p = subprocess.Popen([QE, "--listen", f"127.0.0.1:{self.port}"] + list(extra), stderr=self.log, env=ENV)
        for _ in range(200):
            try:
                c = http.client.HTTPConnection("127.0.0.1", self.port, timeout=2); c.request("GET", "/"); c.getresponse().read(); return
            except OSError: time.sleep(0.05)
        raise SystemExit("server did not start")
    def post(self, path, body, raw=False):
        c = http.client.HTTPConnection("127.0.0.1", self.port, timeout=300)
        c.request("POST", path, body if raw else json.dumps(body)); r = c.getresponse()
        return r.status, r.read()
    def stderr(self): self.log.flush(); self.log.seek(0); return self.log.read()
    def stop(self): self.p.terminate(); self.p.wait()

def cli(conv, extra, n):
    r = subprocess.run([QE, "--raw", "-n", str(n), "-p", conv] + extra, capture_output=True, check=True, env=ENV)
    return r.stdout[:-1].decode()   # the text, then "\n"
PENDING = []   # (name, conv, CLI flags, n, the server's reply, other conditions): checked once the server has stopped
def expect(name, conv, extra, n, got, other=True): PENDING.append((name, conv, extra, n, got, other))
def strip(c):   # Qwen3's template: content.split('</think>')[-1].lstrip('\n') when it holds a </think>
    return c.split("</think>")[-1].lstrip("\n") if "</think>" in c else c
def render(msgs):
    t = "".join(f"<|im_start|>{m['role']}\n{strip(m['content']) if m['role'] == 'assistant' else m['content']}<|im_end|>\n" for m in msgs)
    return t + "<|im_start|>assistant\n<think>\n\n</think>\n\n"
GREEDY = {"temperature": 0, "repeat_penalty": 1}
SAMPLED = {"temperature": 0.8, "seed": 7, "top_k": 40, "top_p": 0.95, "min_p": 0.05, "repeat_penalty": 1}
PEN = {"temperature": 0, "repeat_penalty": 1.3, "presence_penalty": 0.5, "frequency_penalty": 0.2}
CLI = {"greedy": [], "sampled": ["--temp", "0.8", "--seed", "7"],
       "penalties": ["--repeat-penalty", "1.3", "--presence-penalty", "0.5", "--frequency-penalty", "0.2"]}
OPTS = {"greedy": GREEDY, "sampled": SAMPLED, "penalties": PEN}

s = Server()
try:
    # options alternate between requests; every reply equals the CLI's
    msgs = [{"role": "system", "content": "You are terse."}, {"role": "user", "content": "Write a haiku about rain."}]
    for kind in ["greedy", "sampled", "greedy", "penalties", "sampled"]:
        st, b = s.post("/api/chat", {"model": "qe", "messages": msgs, "stream": False, "options": dict(OPTS[kind], num_predict=60)})
        got = json.loads(b)["message"]["content"]
        expect(f"/api/chat {kind}: == the CLI", render(msgs), CLI[kind], 60, got, st == 200 and len(got) > 10)
    # a second turn: the cache keeps the common prefix, the reply still equals the CLI
    st, b = s.post("/api/chat", {"messages": msgs, "stream": False, "options": dict(GREEDY, num_predict=60)})
    m2 = msgs + [{"role": "assistant", "content": json.loads(b)["message"]["content"]}, {"role": "user", "content": "Now one about snow."}]
    st, b = s.post("/api/chat", {"messages": m2, "stream": False, "options": dict(GREEDY, num_predict=60)})
    r = json.loads(b); np_, reused = map(int, re.findall(r"prompt (\d+) tok \((\d+) reused\)", s.stderr())[-1])
    expect(f"second turn: {reused} of {np_} tokens reused, == the CLI", render(m2), [], 60, r["message"]["content"],
           reused > 20 and r["prompt_eval_count"] == np_ - reused)
    # only the seed changes, then only a penalty value, then the window: each a new capture, each == the CLI
    for name, o, f in [("seed 8", dict(SAMPLED, seed=8), ["--temp", "0.8", "--seed", "8"]),
                       ("repeat_penalty 1.5", dict(PEN, repeat_penalty=1.5), ["--repeat-penalty", "1.5", "--presence-penalty", "0.5", "--frequency-penalty", "0.2"]),
                       ("repeat_last_n 8", dict(PEN, repeat_penalty=1.5, repeat_last_n=8), ["--repeat-penalty", "1.5", "--presence-penalty", "0.5", "--frequency-penalty", "0.2", "--repeat-last-n", "8"])]:
        st, b = s.post("/api/chat", {"messages": msgs, "stream": False, "options": dict(o, num_predict=60)})
        expect(f"/api/chat {name} only: == the CLI", render(msgs), f, 60, json.loads(b)["message"]["content"])
    # no options: Ollama's defaults (seed given so that the CLI can repeat it)
    st, b = s.post("/api/chat", {"messages": msgs, "stream": False, "options": {"seed": 11, "num_predict": 60}})
    expect("/api/chat Ollama's default options: == the CLI", render(msgs),
           ["--temp", "0.8", "--top-k", "40", "--top-p", "0.9", "--min-p", "0", "--repeat-penalty", "1.1", "--repeat-last-n", "64", "--seed", "11"],
           60, json.loads(b)["message"]["content"])
    # an assistant message with a think block in the history (the template keeps the text after </think>)
    mt = msgs + [{"role": "assistant", "content": "<think>\nrain is wet\n</think>\n\nDrops on the window."}, {"role": "user", "content": "Shorter."}]
    st, b = s.post("/api/chat", {"messages": mt, "stream": False, "options": dict(GREEDY, num_predict=30)})
    expect("history with a think block: == the CLI", render(mt), [], 30, json.loads(b)["message"]["content"])
    # a raw continuation (prompt + the previous response) reuses the K/V of generated tokens too
    st, b = s.post("/api/generate", {"prompt": "The three primary colors are", "raw": True, "stream": False, "options": dict(GREEDY, num_predict=20)})
    cont = "The three primary colors are" + json.loads(b)["response"]
    st, b = s.post("/api/generate", {"prompt": cont, "raw": True, "stream": False, "options": dict(GREEDY, num_predict=20)})
    np_, reused = map(int, re.findall(r"prompt (\d+) tok \((\d+) reused\)", s.stderr())[-1])
    expect(f"raw continuation: {reused} of {np_} tokens reused, == the CLI", cont, [], 20, json.loads(b)["response"], reused > 10)
    # streaming: NDJSON lines, UTF-8 whole per chunk, concatenation == the non-streamed reply
    um = [{"role": "user", "content": "Write 'good morning' in Chinese, Japanese, Russian and Arabic, one per line."}]
    st, b = s.post("/api/chat", {"messages": um, "options": dict(GREEDY, num_predict=80)})
    lines = b.decode("utf-8").splitlines(); objs = [json.loads(l) for l in lines]
    text = "".join(o["message"]["content"] for o in objs)
    st2, b2 = s.post("/api/chat", {"messages": um, "stream": False, "options": dict(GREEDY, num_predict=80)})
    final = objs[-1]
    check(f"streamed: {len(objs)} chunks, == non-streamed, non-ASCII {sum(ord(c) > 127 for c in text)} chars",
          st == 200 and all(not o["done"] for o in objs[:-1]) and final["done"] and final["eval_count"] > 10
          and text == json.loads(b2)["message"]["content"] and any(ord(c) > 0x3000 for c in text))
    # /api/generate (templated and raw)
    st, b = s.post("/api/generate", {"prompt": "Say hi in Spanish.", "stream": False, "options": dict(GREEDY, num_predict=20)})
    expect("/api/generate: == the CLI", render([{"role": "user", "content": "Say hi in Spanish."}]), [], 20, json.loads(b)["response"])
    st, b = s.post("/api/generate", {"prompt": "The capital of France is", "raw": True, "stream": False, "options": dict(GREEDY, num_predict=8)})
    expect("/api/generate raw: == the CLI", "The capital of France is", [], 8, json.loads(b)["response"])
    # JSON escapes decode to the same prompt
    body = '{"messages":[{"role":"user","content":"Translate: \\u00bfC\\u00f3mo est\\u00e1s? \\ud83d\\ude00\\nThanks"}],"stream":false,"options":{"temperature":0,"repeat_penalty":1,"num_predict":30}}'
    st, b = s.post("/api/chat", body, raw=True)
    expect("\\u escapes and a surrogate pair", render([{"role": "user", "content": "Translate: ¿Cómo estás? 😀\nThanks"}]), [], 30,
           json.loads(b)["message"]["content"], st == 200)
    # a client that disconnects mid-stream
    c = socket.create_connection(("127.0.0.1", s.port))
    req = json.dumps({"messages": [{"role": "user", "content": "Count from 1 to 500."}], "options": dict(GREEDY, num_predict=1500)})
    c.sendall(f"POST /api/chat HTTP/1.1\r\nHost: x\r\nContent-Length: {len(req)}\r\n\r\n{req}".encode())
    got = b""
    while got.count(b"\n") < 12: got += c.recv(4096)
    c.close(); time.sleep(0.5)
    st, b = s.post("/api/chat", {"messages": msgs, "stream": False, "options": dict(GREEDY, num_predict=60)})
    gone = re.search(r"gen (\d+) tok, [\d.]+ tok/s \| client gone", s.stderr())
    expect(f"client gone after {gone.group(1) if gone else '?'} tokens, the next request == the CLI", render(msgs), [], 60,
           json.loads(b)["message"]["content"], gone is not None and int(gone.group(1)) < 1500)
    # what Ollama's clients send on every call: empty tools / images / format, null
    st, b = s.post("/api/chat", {"messages": msgs, "tools": [], "format": "", "images": None, "stream": False, "options": dict(GREEDY, num_predict=60)})
    expect("empty tools, format, images accepted: == the CLI", render(msgs), [], 60, json.loads(b)["message"]["content"] if st == 200 else None, st == 200)
    # refusals
    st1, _ = s.post("/api/chat", "{bad", raw=True)
    st2, _ = s.post("/api/chat", {"messages": msgs, "tools": [{"type": "function", "function": {"name": "f"}}]})
    st3, _ = s.post("/api/nope", {})
    check("bad JSON 400, tools 400, unknown path 404", (st1, st2, st3) == (400, 400, 404))
finally:
    s.stop()
if os.path.exists(DRAFT):
    s = Server(["--draft", DRAFT])
    try:
        m = [{"role": "user", "content": "Write a Python function that prints a 5x5 multiplication table."}]
        st, b = s.post("/api/chat", {"messages": m, "stream": False, "options": dict(GREEDY, num_predict=120)})
        expect("--draft: == the CLI", render(m), [], 120, json.loads(b)["message"]["content"])
    finally:
        s.stop()
for name, conv, extra, n, got, other in PENDING:   # the server has stopped: the CLI can load the model
    check(name, other and got == cli(conv, extra, n))
print("server test:", "PASS" if not fails else "FAIL")
sys.exit(fails != 0)
