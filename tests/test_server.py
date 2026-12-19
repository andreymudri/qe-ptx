#!/usr/bin/env python3
"""qe --listen (the Ollama-compatible API and OpenAI's /v1/chat/completions, src/server.c). Oracle: the CLI. With the same options, a reply equals the text
`qe` prints for the same rendered conversation (--raw), greedy, sampled and with penalties; requests alternate option
sets, so the step graphs are captured again between them. Also: a later turn keeps the KV cache of the common prefix
(and still equals the CLI); streamed chunks are valid NDJSON and UTF-8 whose concatenation is the non-streamed reply;
a client that disconnects mid-stream ends the generation and the next request is still exact; JSON escapes (\\u,
surrogate pairs) decode to the same prompt; tool calls (Ollama and OpenAI, streamed and not) equal the JSON the CLI
generates for a conversation rendered here from Qwen3's template, and so do replies after tool results; stop strings cut
the CLI's text at their first occurrence; a conversation longer than --ctx drops its oldest messages; "format": "json" gives one JSON object, a JSON schema one valid under it
(== the CLI where the model writes such JSON anyway); bad JSON, images
and unknown paths are refused. With the draft model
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
        self.pfile = os.path.join(ROOT, "build", f"test_server_{self.port}.prompt")
        self.p = subprocess.Popen([QE, "--listen", f"127.0.0.1:{self.port}"] + list(extra), stderr=self.log, env=dict(ENV, QE_PROMPT=self.pfile))
        for _ in range(200):
            try:
                c = http.client.HTTPConnection("127.0.0.1", self.port, timeout=2); c.request("GET", "/"); c.getresponse().read(); return
            except OSError: time.sleep(0.05)
        raise SystemExit("server did not start")
    def post(self, path, body, raw=False):
        c = http.client.HTTPConnection("127.0.0.1", self.port, timeout=300)
        c.request("POST", path, body if raw else json.dumps(body)); r = c.getresponse()
        return r.status, r.read()
    def prompt(self): return open(self.pfile, encoding="utf-8").read()   # the last request's rendered prompt
    def stderr(self): self.log.flush(); self.log.seek(0); return self.log.read()
    def stop(self): self.p.terminate(); self.p.wait()

def cli(conv, extra, n):
    r = subprocess.run([QE, "--raw", "-n", str(n), "-p", conv] + extra, capture_output=True, check=True, env=ENV)
    return r.stdout[:-1].decode()   # the text, then "\n"
PENDING = []   # (name, conv, CLI flags, n, the server's reply, other conditions): checked once the server has stopped
def expect(name, conv, extra, n, got, other=True, cmp=None): PENDING.append((name, conv, extra, n, got, other, cmp))
def strip(c):   # Qwen3's template: content.split('</think>')[-1].lstrip('\n') when it holds a </think>
    return c.split("</think>")[-1].lstrip("\n") if "</think>" in c else c
def render(msgs):
    t = "".join(f"<|im_start|>{m['role']}\n{strip(m['content']) if m['role'] == 'assistant' else m['content']}<|im_end|>\n" for m in msgs)
    return t + "<|im_start|>assistant\n<think>\n\n</think>\n\n"
# Qwen3's chat template with tools (its HF Jinja, written out here independently of src/server.c): the tools in a system
# block, json.dumps for each; assistant tool calls as <tool_call> JSON; consecutive tool messages in one user turn
TH = ("# Tools\n\nYou may call one or more functions to assist with the user query.\n\nYou are provided with function "
      "signatures within <tools></tools> XML tags:\n<tools>")
TT = ("\n</tools>\n\nFor each function call, return a json object with function name and arguments within "
      "<tool_call></tool_call> XML tags:\n<tool_call>\n{\"name\": <function-name>, \"arguments\": <args-json-object>}\n</tool_call><|im_end|>\n")
def render_tools(msgs, tools):
    t = "<|im_start|>system\n"
    if msgs[0]["role"] == "system": t += msgs[0]["content"] + "\n\n"; msgs = msgs[1:]
    t += TH + "".join("\n" + json.dumps(x, ensure_ascii=False) for x in tools) + TT
    for i, m in enumerate(msgs):
        c = m.get("content") or ""
        if isinstance(c, list): c = "".join(p["text"] for p in c)
        if m["role"] == "tool":
            if i == 0 or msgs[i - 1]["role"] != "tool": t += "<|im_start|>user"
            t += "\n<tool_response>\n" + c + "\n</tool_response>"
            if i == len(msgs) - 1 or msgs[i + 1]["role"] != "tool": t += "<|im_end|>\n"
        elif m["role"] == "assistant":
            c = strip(c); t += "<|im_start|>assistant\n" + c
            for k, tc in enumerate(m.get("tool_calls") or []):
                if (k == 0 and c) or k > 0: t += "\n"
                f = tc.get("function", tc); a = f["arguments"]
                t += '<tool_call>\n{"name": "' + f["name"] + '", "arguments": ' + (a if isinstance(a, str) else json.dumps(a, ensure_ascii=False)) + "}\n</tool_call>"
            t += "<|im_end|>\n"
        else: t += f"<|im_start|>{m['role']}\n{c}<|im_end|>\n"
    return t + "<|im_start|>assistant\n<think>\n\n</think>\n\n"
def qwen3(msgs, tools=None, think=False):   # Qwen3's whole jinja (reasoning after the last query, loop.last, think)
    t = ""
    if tools:
        t = "<|im_start|>system\n" + (msgs[0]["content"] + "\n\n" if msgs[0]["role"] == "system" else "")
        t += TH + "".join("\n" + json.dumps(x, ensure_ascii=False) for x in tools) + TT
    elif msgs[0]["role"] == "system": t = "<|im_start|>system\n" + msgs[0]["content"] + "<|im_end|>\n"
    lq = len(msgs) - 1
    for i in range(len(msgs) - 1, -1, -1):
        c = msgs[i].get("content")
        if msgs[i]["role"] == "user" and isinstance(c, str) and not (c.startswith("<tool_response>") and c.endswith("</tool_response>")): lq = i; break
    for i, m in enumerate(msgs):
        c = m.get("content") or ""
        if m["role"] == "user" or (m["role"] == "system" and i > 0): t += f"<|im_start|>{m['role']}\n{c}<|im_end|>\n"
        elif m["role"] == "assistant":
            rc = m.get("reasoning_content", m.get("thinking"))
            if rc is None:
                rc = ""
                if "</think>" in c: rc = c.split("</think>")[0].rstrip("\n").split("<think>")[-1].lstrip("\n"); c = c.split("</think>")[-1].lstrip("\n")
            if i > lq and (i == len(msgs) - 1 or rc): t += "<|im_start|>assistant\n<think>\n" + rc.strip("\n") + "\n</think>\n\n" + c.lstrip("\n")
            else: t += "<|im_start|>assistant\n" + c
            for k, tc in enumerate(m.get("tool_calls") or []):
                if (k == 0 and c) or k > 0: t += "\n"
                f = tc.get("function", tc); a = f["arguments"]
                t += '<tool_call>\n{"name": "' + f["name"] + '", "arguments": ' + (a if isinstance(a, str) else json.dumps(a, ensure_ascii=False)) + "}\n</tool_call>"
            t += "<|im_end|>\n"
        elif m["role"] == "tool":
            if i == 0 or msgs[i - 1]["role"] != "tool": t += "<|im_start|>user"
            t += "\n<tool_response>\n" + c + "\n</tool_response>"
            if i == len(msgs) - 1 or msgs[i + 1]["role"] != "tool": t += "<|im_end|>\n"
    return t + ("<|im_start|>assistant\n" if think else "<|im_start|>assistant\n<think>\n\n</think>\n\n")
def think_exact(conv, n, thinking, content):   # the CLI's ids place </think> (151668): its first k tokens are the reasoning
    r = subprocess.run([QE, "--raw", "--ids", "-n", str(n), "-p", conv], capture_output=True, check=True, env=ENV).stdout.decode()
    text, ids = r[:r.rindex("\nids:")], [int(x) for x in r[r.rindex("\nids:") + 5:].split()]
    if 151668 not in ids: return content == "" and text.strip("\n") == thinking   # cut inside the reasoning
    k = ids.index(151668); th = cli(conv, [], k)
    return ids[0] == 151667 and text.startswith(th) and th.strip("\n") == thinking and text[len(th):].lstrip("\n") == content
def calls_from_cli(text):   # the CLI prints the call's JSON without the <tool_call> markers (type-4 tokens)
    out = []
    for part in text.strip().split("\n\n") if text.strip() else []:
        try: out.append(json.loads(part.strip()))
        except ValueError: return None
    return out
TOOLS = [{"type": "function", "function": {"name": "get_weather", "description": "Get the current weather for a city",
          "parameters": {"type": "object", "properties": {"city": {"type": "string", "description": "City name, e.g. Zürich"}},
                         "required": ["city"]}}},
         {"type": "function", "function": {"name": "get_time", "description": "Current local time in a city",
          "parameters": {"type": "object", "properties": {"city": {"type": "string"}, "hour24": {"type": "boolean"}}}}},
         # numbers as json.dumps writes them (5.0 stays 5.0, a 17-digit integer stays exact), \f, null, a nested array
         {"type": "function", "function": {"name": "set_thermostat", "description": "Set a target temperature.\fTab:\there.",
          "parameters": {"type": "object", "properties": {"celsius": {"type": "number", "minimum": 5.0, "maximum": 30.0, "default": 20.5},
                         "zone": {"type": "integer", "minimum": 1, "maximum": 10000000000000000}, "step": {"type": "number", "default": 1e-05},
                         "eco": {"type": "boolean", "default": False}, "label": {"type": ["string", "null"], "default": None}},
                         "required": ["celsius"]}}}]
GREEDY = {"temperature": 0, "repeat_penalty": 1}
SAMPLED = {"temperature": 0.8, "seed": 7, "top_k": 40, "top_p": 0.95, "min_p": 0.05, "repeat_penalty": 1}
PEN = {"temperature": 0, "repeat_penalty": 1.3, "presence_penalty": 0.5, "frequency_penalty": 0.2}
CLI = {"greedy": [], "sampled": ["--temp", "0.8", "--seed", "7"],
       "penalties": ["--repeat-penalty", "1.3", "--presence-penalty", "0.5", "--frequency-penalty", "0.2"]}
OPTS = {"greedy": GREEDY, "sampled": SAMPLED, "penalties": PEN}

def stash_case(s, label, extra=()):   # the prompt stash: conversation A (long), conversation B (long, unrelated: its
    # prefill overwrites A's rows and stashes A), A continued (restores A, stashes B: a swap), B continued (restores the
    # B the swap stashed). Both continuations reuse > 1,000 tokens and equal the CLI's replies
    base = len(re.findall(r"prompt stash: restored", s.stderr()))
    def post(m):
        st, b = s.post("/api/chat", {"messages": m, "stream": False, "options": dict(GREEDY, num_predict=20)})
        return json.loads(b)["message"]["content"] if st == 200 else None
    la = [{"role": "system", "content": "You are a helpful assistant. " + " ".join(f"Rule {i}: answer topic {i} in one line." for i in range(150))},
          {"role": "user", "content": "Name a fruit."}]
    lb = [{"role": "system", "content": "You are a quiz host. " + " ".join(f"Fact {i}: item {i} weighs {3 * i + 1} grams." for i in range(170))},
          {"role": "user", "content": "Name a colour."}]
    ra, rb = post(la), post(lb)
    la2 = la + [{"role": "assistant", "content": ra or ""}, {"role": "user", "content": "Name another one."}]
    lb2 = lb + [{"role": "assistant", "content": rb or ""}, {"role": "user", "content": "Name another one."}]
    ra2, rb2 = post(la2), post(lb2)
    log = s.stderr(); rs = re.findall(r"prompt stash: restored \d+ positions \([\d.]+ s\)(, stashed the live ones)?", log)[base:]
    ru = [tuple(map(int, x)) for x in re.findall(r"prompt (\d+) tok \((\d+) reused\)", log)[-2:]]
    ok = len(rs) == 2 and rs[0] != "" and all(r > 1000 for _, r in ru)
    expect(f"{label}prompt stash: A continued after B (a swap; {ru[0][1]} of {ru[0][0]} reused): == the CLI", render(la2), list(extra), 20, ra2, ok)
    expect(f"{label}prompt stash: B continued (the swapped-out B restored; {ru[1][1]} of {ru[1][0]} reused): == the CLI", render(lb2), list(extra), 20, rb2, ok)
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
    # tools on /api/chat: the call equals the JSON the CLI generates for the independently rendered prompt
    tm = [{"role": "system", "content": "Use tools when helpful."}, {"role": "user", "content": "What's the weather in Paris?"}]
    st, b = s.post("/api/chat", {"messages": tm, "tools": TOOLS, "stream": False, "options": dict(GREEDY, num_predict=80)})
    check("/api/chat tools: the rendered prompt == the template's", s.prompt() == render_tools(tm, TOOLS))
    msg = json.loads(b)["message"]; calls = [{"name": c["function"]["name"], "arguments": c["function"]["arguments"]} for c in msg.get("tool_calls", [])]
    expect(f"/api/chat tools: {calls} == the CLI's", render_tools(tm, TOOLS), [], 80, calls,
           st == 200 and len(calls) == 1 and msg["content"] == "", lambda want, got: calls_from_cli(want) == got)
    # streamed (Ollama's default): no content, one chunk with the same tool_calls, then done
    st, b = s.post("/api/chat", {"messages": tm, "tools": TOOLS, "options": dict(GREEDY, num_predict=80)})
    objs = [json.loads(l) for l in b.decode().splitlines()]
    scalls = [{"name": c["function"]["name"], "arguments": c["function"]["arguments"]} for o2 in objs for c in o2["message"].get("tool_calls", [])]
    check("/api/chat tools streamed: == non-streamed, no content, done last",
          scalls == calls and "".join(o2["message"]["content"] for o2 in objs) == "" and objs[-1]["done"] and not any(o2["done"] for o2 in objs[:-1]))
    # text before a call, and three calls in one reply (Ollama and OpenAI, streamed and not): content + calls == the
    # CLI's text (markers are not printed; whitespace ignored), streamed == non-streamed, OpenAI index and ids per call
    def flat(content, cs): return re.sub(r"\s", "", content + "".join(json.dumps(c) for c in cs))
    for q, ncall in [("Before calling any tool, first tell me in one sentence what you are going to do. Then get the weather in Paris.", 1),
                     ("What's the weather in Paris and in Tokyo, and the time in Tokyo?", 3)]:
        mq = [tm[0], {"role": "user", "content": q}]
        st, b = s.post("/api/chat", {"messages": mq, "tools": TOOLS, "stream": False, "options": dict(GREEDY, num_predict=150)})
        m = json.loads(b)["message"]; cs = [{"name": c["function"]["name"], "arguments": c["function"]["arguments"]} for c in m.get("tool_calls", [])]
        objs = [json.loads(l) for l in s.post("/api/chat", {"messages": mq, "tools": TOOLS, "options": dict(GREEDY, num_predict=150)})[1].decode().splitlines()]
        scs = [{"name": c["function"]["name"], "arguments": c["function"]["arguments"]} for o2 in objs for c in o2["message"].get("tool_calls", [])]
        st, b = s.post("/v1/chat/completions", {"messages": mq, "tools": TOOLS, "temperature": 0, "repeat_penalty": 1, "max_tokens": 150, "stream": True})
        ev = [json.loads(l[6:]) for l in b.decode().split("\n\n") if l.startswith("data: {")]
        otc = [c for e in ev for c in e["choices"][0]["delta"].get("tool_calls", [])]
        ocs = [{"name": c["function"]["name"], "arguments": json.loads(c["function"]["arguments"])} for c in otc]
        otext = "".join(e["choices"][0]["delta"].get("content") or "" for e in ev)
        expect(f"tools, {len(cs)} call(s) after {len(m['content'])} chars of text: == the CLI, streamed == non-streamed (Ollama, OpenAI)",
               render_tools(mq, TOOLS), [], 150, flat(m["content"], cs),
               len(cs) == ncall and (ncall > 1 or m["content"]) and "".join(o2["message"]["content"] for o2 in objs) == m["content"] and scs == cs
               and otext == m["content"] and ocs == cs and [c["index"] for c in otc] == list(range(ncall)) and len({c["id"] for c in otc}) == ncall,
               lambda want, got: re.sub(r"\s", "", want) == got)
    # tools without a system message first, and a system message later: the rendered prompt == the template's
    for name, mm in [("no system message", [tm[1]]), ("a later system message", [tm[1], {"role": "system", "content": "Be brief."}, tm[1]])]:
        s.post("/api/chat", {"messages": mm, "tools": TOOLS, "stream": False, "options": dict(GREEDY, num_predict=1)})
        check(f"/api/chat tools, {name}: the rendered prompt == the template's", s.prompt() == render_tools(mm, TOOLS))
    # the tool's result in the next turn (Ollama's message as returned, then a tool message): text == the CLI
    tm2 = tm + [msg, {"role": "tool", "content": '{"temp_c": 18, "sky": "cloudy"}'}]
    st, b = s.post("/api/chat", {"messages": tm2, "tools": TOOLS, "stream": False, "options": dict(GREEDY, num_predict=60)})
    check("/api/chat tools, the result turn: the rendered prompt == the template's", s.prompt() == render_tools(tm2, TOOLS))
    expect("/api/chat tools, the result turn: == the CLI", render_tools(tm2, TOOLS), [], 60, json.loads(b)["message"]["content"], st == 200)
    # OpenAI: the same call (arguments as a JSON string, an id, finish_reason tool_calls), streamed and not
    st, b = s.post("/v1/chat/completions", {"model": "qe", "messages": tm, "tools": TOOLS, "temperature": 0, "repeat_penalty": 1, "max_tokens": 80})
    o = json.loads(b); ch = o["choices"][0]; oc = ch["message"].get("tool_calls") or []
    ocalls = [{"name": c["function"]["name"], "arguments": json.loads(c["function"]["arguments"])} for c in oc]
    expect(f"/v1/chat/completions tools: == the CLI's, finish_reason {ch['finish_reason']}", render_tools(tm, TOOLS), [], 80, ocalls,
           st == 200 and ch["finish_reason"] == "tool_calls" and ch["message"]["content"] is None and all(c["id"] and c["type"] == "function" for c in oc)
           and o["usage"]["completion_tokens"] > 0, lambda want, got: calls_from_cli(want) == got)
    st, b = s.post("/v1/chat/completions", {"model": "qe", "messages": tm, "tools": TOOLS, "temperature": 0, "repeat_penalty": 1, "max_tokens": 80, "stream": True})
    ev = [l[6:] for l in b.decode().split("\n\n") if l.startswith("data: ")]
    objs = [json.loads(e) for e in ev[:-1]]
    sc = [{"name": c["function"]["name"], "arguments": json.loads(c["function"]["arguments"])} for o2 in objs for c in o2["choices"][0]["delta"].get("tool_calls", [])]
    check("/v1 streamed tool call == non-streamed, finish_reason tool_calls, [DONE]",
          ev[-1] == "[DONE]" and sc == ocalls and objs[-1]["choices"][0]["finish_reason"] == "tool_calls" and len(sc) == 1)
    # OpenAI history: the assistant's tool call (content null, arguments a string), two tool results, content as parts
    om = tm + [{"role": "assistant", "content": None, "tool_calls": oc},
               {"role": "tool", "tool_call_id": oc[0]["id"] if oc else "x", "content": '{"temp_c": 18, "sky": "cloudy"}'},
               {"role": "tool", "tool_call_id": "y", "content": "no other data"},
               {"role": "user", "content": [{"type": "text", "text": "And in "}, {"type": "text", "text": "Zürich?"}]}]
    st, b = s.post("/v1/chat/completions", {"messages": om, "tools": TOOLS, "temperature": 0, "repeat_penalty": 1, "max_tokens": 60})
    check("/v1 history with tool calls, results and parts: the rendered prompt == the template's", s.prompt() == render_tools(om, TOOLS))
    m = json.loads(b)["choices"][0]["message"]
    got = (m["content"] or "") + "".join(json.dumps({"name": c["function"]["name"], "arguments": json.loads(c["function"]["arguments"])}) for c in m.get("tool_calls") or [])
    expect("/v1 history with tool calls and results, content parts: == the CLI", render_tools(om, TOOLS), [], 60, got, st == 200,
           lambda want, got: (calls_from_cli(want) is not None and json.dumps(calls_from_cli(want)[0]) == got) or want == got)
    # OpenAI streaming text: deltas joined == non-streamed; usage chunk; the role chunk first
    st, b = s.post("/v1/chat/completions", {"messages": msgs, "temperature": 0, "repeat_penalty": 1, "max_tokens": 60, "stream": True, "stream_options": {"include_usage": True}})
    ev = [json.loads(l[6:]) for l in b.decode().split("\n\n") if l.startswith("data: {")]
    txt = "".join(e["choices"][0]["delta"].get("content", "") for e in ev if e["choices"])
    st2, b2 = s.post("/v1/chat/completions", {"messages": msgs, "temperature": 0, "repeat_penalty": 1, "max_tokens": 60})
    check("/v1 streamed text == non-streamed, role first, usage last",
          txt == json.loads(b2)["choices"][0]["message"]["content"] and ev[0]["choices"][0]["delta"].get("role") == "assistant" and ev[-1]["usage"]["completion_tokens"] > 0)
    expect("/v1/chat/completions text: == the CLI", render(msgs), [], 60, txt)
    # stop strings (cut from the middle of the greedy reply, so they span tokens): the reply == the CLI's text up to the
    # first one, done_reason stop, streamed == non-streamed; a string whose prefix appears but which never completes
    # holds text back and then releases it
    st, b = s.post("/api/chat", {"messages": msgs, "stream": False, "options": dict(GREEDY, num_predict=60)})
    R = json.loads(b)["message"]["content"]; stp = R[12:18]
    def cut(want, stops):
        k = min([want.find(x) for x in stops if x in want] or [len(want)]); return want[:k]
    for name, body, path in [("Ollama", {"messages": msgs, "options": dict(GREEDY, num_predict=60, stop=["never-there", stp])}, "/api/chat"),
                             ("OpenAI, a string", {"messages": msgs, "temperature": 0, "repeat_penalty": 1, "max_tokens": 60, "stop": stp}, "/v1/chat/completions"),
                             ("Ollama, only a prefix", {"messages": msgs, "options": dict(GREEDY, num_predict=60, stop=[stp + "\u0001"])}, "/api/chat")]:
        oa = path.startswith("/v1")
        st, b = s.post(path, dict(body, stream=False)); r = json.loads(b)
        txt, why = (r["choices"][0]["message"]["content"], r["choices"][0]["finish_reason"]) if oa else (r["message"]["content"], r["done_reason"])
        st, b = s.post(path, dict(body, stream=True))
        if oa: stxt = "".join(e["choices"][0]["delta"].get("content") or "" for e in (json.loads(l[6:]) for l in b.decode().split("\n\n") if l.startswith("data: {")))
        else: stxt = "".join(json.loads(l)["message"]["content"] for l in b.decode().splitlines())
        stops = [body["stop"]] if oa else body["options"]["stop"]
        prefix = "prefix" in name
        expect(f"stop {stops!r} ({name}): == the CLI's text up to it, finish {why}, streamed == non-streamed", render(msgs), [], 60, txt,
               stxt == txt and (why == "stop") != (prefix and why == "length") and (txt == R if prefix else len(txt) < len(R)), lambda want, got, stops=stops: cut(want, stops) == got)
    # "think": true: the generation prompt has no empty think block; the reasoning comes back as "thinking", the CLI
    # prints it (without the markers) before the content; streamed == non-streamed
    tq = [{"role": "user", "content": "What is 17 + 25? Answer with the number only."}]
    for path, body, n in [("/api/chat", {"messages": tq}, 800), ("/api/generate", {"prompt": tq[0]["content"]}, 800), ("/api/chat", {"messages": tq}, 25)]:
        body = dict(body, think=True, options=dict(GREEDY, num_predict=n))
        st, b = s.post(path, dict(body, stream=False)); r = json.loads(b)
        ok_prompt = s.prompt() == qwen3(tq, think=True)
        th, ct = (r["message"].get("thinking", ""), r["message"]["content"]) if path == "/api/chat" else (r.get("thinking", ""), r["response"])
        st, b = s.post(path, dict(body, stream=True)); objs = [json.loads(l) for l in b.decode().splitlines()]
        get = (lambda o, k: o["message"].get(k, "")) if path == "/api/chat" else (lambda o, k: o.get(k, ""))
        sth, sct = "".join(get(o, "thinking") for o in objs), "".join(get(o, "content" if path == "/api/chat" else "response") for o in objs)
        first_ct = next((i for i, o in enumerate(objs) if get(o, "content" if path == "/api/chat" else "response")), len(objs))
        expect(f"{path} think, {n} tokens: {len(th)} chars of thinking, then {ct!r}, {r['done_reason']}: == the CLI, streamed == non-streamed",
               qwen3(tq, think=True), [], n, (th, ct),
               ok_prompt and r["done_reason"] == ("stop" if n > 25 else "length") and bool(th) and (bool(ct) == (n > 25)) and sth == th and sct == ct
               and all(not get(o, "thinking") for o in objs[first_ct:]),
               lambda want, got, n=n: think_exact(qwen3(tq, think=True), n, *got))
    # the template's reasoning in the history: kept for an assistant message after the last user query (a tool loop),
    # and for a last assistant message; dropped before the query
    hist = [("tool loop", [tm[0], tm[1], {"role": "assistant", "content": "", "thinking": "\nI should call the tool.\n", "tool_calls": [{"function": {"name": "get_weather", "arguments": {"city": "Paris"}}}]},
                           {"role": "tool", "content": '{"temp_c": 18}'}], TOOLS),
            ("a last assistant message", [tq[0], {"role": "assistant", "content": "<think>\nadd them\n</think>\n\n42"}], None),
            ("a two-step tool loop, the first call without reasoning", [tm[1], {"role": "assistant", "content": "", "tool_calls": [{"function": {"name": "get_weather", "arguments": {"city": "Paris"}}}]},
                {"role": "tool", "content": '{"temp_c": 18}'}, {"role": "assistant", "content": "", "thinking": "now the time", "tool_calls": [{"function": {"name": "get_time", "arguments": {"city": "Paris"}}}]},
                {"role": "tool", "content": "12:00"}], TOOLS),
            ("reasoning_content, and a </think> kept in the content", [tq[0], {"role": "assistant", "content": "A</think>\n\nB", "reasoning_content": "r"}], None),
            ("reasoning before the query", [tq[0], {"role": "assistant", "content": "42", "thinking": "add"}, {"role": "user", "content": "And 1 + 1?"}], None)]
    for name, hm, ht in hist:
        for think in (False, True):
            s.post("/api/chat", {"messages": hm, "tools": ht or [], "think": think, "stream": False, "options": dict(GREEDY, num_predict=1)})
            check(f"history, {name}, think {think}: the rendered prompt == the template's", s.prompt() == qwen3(hm, ht, think))
    # "format": "json": every step masked to tokens that keep the reply a valid JSON object prefix (llama.cpp's json
    # grammar). Where the model already answers in such JSON, the mask removes nothing: == the CLI, byte for byte.
    # Where it would write prose, the reply is still one JSON object, ended by EOS; streamed == non-streamed
    for q in ["Reply with only a compact JSON object on one line, no code fences, no other text: the name and capital of France.",
              'Return {"answer": <number>} for 6 times 7. Output only the JSON, no code block.']:
        jm = [{"role": "user", "content": q}]
        st, b = s.post("/api/chat", {"messages": jm, "format": "json", "stream": False, "options": dict(GREEDY, num_predict=60)})
        expect(f"format json, already JSON: == the CLI", render(jm), [], 60, json.loads(b)["message"]["content"], st == 200)
    jm = [{"role": "user", "content": "Tell me a joke."}]
    st, b = s.post("/api/chat", {"messages": jm, "format": "json", "stream": False, "options": dict(GREEDY, num_predict=200)})
    r = json.loads(b); jt = r["message"]["content"]
    try: jo = json.loads(jt)
    except ValueError: jo = None
    st2, b2 = s.post("/api/chat", {"messages": jm, "format": "json", "options": dict(GREEDY, num_predict=200)})
    sj = "".join(json.loads(l)["message"]["content"] for l in b2.decode().splitlines())
    check(f"format json on prose ({jt[:40]!r}...): one JSON object, done stop, streamed == non-streamed",
          isinstance(jo, dict) and r["done_reason"] == "stop" and sj == jt and not jt[:1].isspace())
    st, b = s.post("/v1/chat/completions", {"messages": jm, "response_format": {"type": "json_object"}, "temperature": 0, "repeat_penalty": 1, "max_tokens": 200, "stream": True})
    ot = "".join(e["choices"][0]["delta"].get("content") or "" for e in (json.loads(l[6:]) for l in b.decode().split("\n\n") if l.startswith("data: {")) if e["choices"])
    check("/v1 response_format json_object, streamed: == /api/chat's", ot == jt)
    # sampled with Ollama's default options (T 0.8, top_k 40, top_p 0.9, repeat_penalty 1.1): still one object
    st, b = s.post("/api/chat", {"messages": jm, "format": "json", "stream": False, "options": {"seed": 3, "num_predict": 300}})
    r = json.loads(b)
    try: jo = json.loads(r["message"]["content"])
    except ValueError: jo = None
    check("format json, sampled with the default options: one JSON object, done stop", isinstance(jo, dict) and r["done_reason"] == "stop")
    # "format": a JSON schema (properties in order, required, integer, enum, an array of objects): the reply is valid
    # under it, keys in schema order; streamed == non-streamed; OpenAI's json_schema form == Ollama's
    SCH = {"type": "object", "properties": {"country": {"type": "string"}, "capital": {"type": "string"},
           "population_millions": {"type": "integer"}, "continent": {"enum": ["Africa", "Asia", "Europe", "Americas", "Oceania"]},
           "cities": {"type": "array", "items": {"type": "object", "properties": {"name": {"type": "string"}, "big": {"type": "boolean"}},
                      "required": ["name", "big"]}, "minItems": 1, "maxItems": 3}},
           "required": ["country", "capital", "population_millions", "continent", "cities"]}
    def sch_ok(t):
        try: o = json.loads(t)
        except ValueError: return False
        return (isinstance(o, dict) and list(o) == list(SCH["properties"]) and isinstance(o["population_millions"], int)
                and o["continent"] in SCH["properties"]["continent"]["enum"] and 1 <= len(o["cities"]) <= 3
                and all(list(c) == ["name", "big"] and isinstance(c["big"], bool) for c in o["cities"]))
    sm = [{"role": "user", "content": "Tell me about Japan."}]
    st, b = s.post("/api/chat", {"messages": sm, "format": SCH, "stream": False, "options": dict(GREEDY, num_predict=300)})
    r = json.loads(b) if st == 200 else {"done_reason": None}; stt = r["message"]["content"] if st == 200 else ""
    st2, b2 = s.post("/api/chat", {"messages": sm, "format": SCH, "options": dict(GREEDY, num_predict=300)})
    sj = "".join(json.loads(l)["message"]["content"] for l in b2.decode().splitlines()) if st2 == 200 else None
    tps = r.get("eval_count", 0) / max(r.get("eval_duration", 1), 1) * 1e9
    check(f"format schema ({stt[:50]!r}...; {tps:.1f} tok/s): valid, keys in order, done stop, streamed == non-streamed",
          sch_ok(stt) and r["done_reason"] == "stop" and sj == stt)
    st, b = s.post("/v1/chat/completions", {"messages": sm, "response_format": {"type": "json_schema", "json_schema": {"name": "c", "schema": SCH, "strict": True}},
                                            "temperature": 0, "repeat_penalty": 1, "max_tokens": 300})
    check("/v1 response_format json_schema: == /api/chat's", st == 200 and json.loads(b)["choices"][0]["message"]["content"] == stt)
    st, b = s.post("/api/chat", {"messages": sm, "format": SCH, "stream": False, "options": {"seed": 5, "num_predict": 400}})
    r = json.loads(b) if st == 200 else {}
    check("format schema, sampled with the default options: valid, done stop", st == 200 and sch_ok(r["message"]["content"]) and r["done_reason"] == "stop")
    # a root that is not an object (an enum): the reply is one of its values, ended by EOS (jf_done at the root)
    st, b = s.post("/api/generate", {"prompt": "Is the sky blue on a clear day? Answer yes or no.", "format": {"enum": ["yes", "no"]},
                                      "stream": False, "options": dict(GREEDY, num_predict=20)})
    r = json.loads(b) if st == 200 else {}
    check(f"format enum root ({r.get('response')!r}): one of its values, done stop", r.get("response") in ('"yes"', '"no"') and r.get("done_reason") == "stop")
    # the mask off again (graphs re-captured without it, speculation and the tree leaf back): == the CLI; and
    # response_format "text" is plain text
    stash_case(s, "")
    st, b = s.post("/v1/chat/completions", {"messages": msgs, "response_format": {"type": "text"}, "temperature": 0, "repeat_penalty": 1, "max_tokens": 60})
    expect("after JSON mode, an unmasked request (response_format text): == the CLI", render(msgs), [], 60,
           json.loads(b)["choices"][0]["message"]["content"] if st == 200 else None, st == 200)
    # refusals
    st1, _ = s.post("/api/chat", "{bad", raw=True)
    st2, _ = s.post("/api/chat", {"messages": msgs, "images": ["aGk="]})
    st3, _ = s.post("/api/nope", {})
    st4, _ = s.post("/api/generate", {"prompt": "hi", "tools": TOOLS})
    st5, _ = s.post("/v1/chat/completions", {"messages": msgs, "response_format": {"type": "json_schema", "json_schema": {}}})
    st6, _ = s.post("/v1/chat/completions", {"messages": msgs, "think": True})
    st7, b7 = s.post("/api/chat", {"messages": msgs, "format": {"type": "string", "pattern": "a+"}})
    st8, _ = s.post("/api/chat", {"messages": msgs, "format": "json", "think": True})
    st9, _ = s.post("/api/chat", {"messages": msgs, "format": "json", "tools": TOOLS})
    check("format: an unsupported schema keyword 400 (named), with think 400, with tools 400", (st7, st8, st9) == (400, 400, 400) and b"pattern" in b7)
    check("bad JSON 400, images 400, unknown path 404, tools on /api/generate 400, response_format json_schema 400, think on /v1 400", (st1, st2, st3, st4, st5, st6) == (400, 400, 404, 400, 400, 400))
    c = http.client.HTTPConnection("127.0.0.1", s.port, timeout=10); c.request("GET", "/v1/models"); r = c.getresponse(); ms = json.loads(r.read())
    check("GET /v1/models", r.status == 200 and ms["object"] == "list" and len(ms["data"]) == 1)
    # request bodies: chunked (as streaming HTTP clients send them) and with Expect: 100-continue (curl, large bodies):
    # the same reply as a Content-Length request; the 100 Continue comes before the body is sent
    pl = json.dumps({"messages": msgs, "stream": False, "options": dict(GREEDY, num_predict=10)}).encode()
    c = http.client.HTTPConnection("127.0.0.1", s.port, timeout=60)
    c.request("POST", "/api/chat", body=iter([pl[:7], pl[7:100], pl[100:]]), encode_chunked=True); rc = c.getresponse(); cb = rc.read()
    st0, b0 = s.post("/api/chat", json.loads(pl))
    so = socket.create_connection(("127.0.0.1", s.port), timeout=60)
    so.sendall(b"POST /api/chat HTTP/1.1\r\nHost: x\r\nExpect: 100-continue\r\nContent-Length: %d\r\n\r\n" % len(pl))
    interim = so.recv(64); so.sendall(pl); eb = b""
    while True:
        x = so.recv(65536)
        if not x: break
        eb += x
    so.close()
    same = lambda raw: json.loads(raw)["message"]["content"] == json.loads(b0)["message"]["content"]
    check("chunked request body and Expect: 100-continue: the same reply as with Content-Length",
          rc.status == 200 and st0 == 200 and same(cb) and interim.startswith(b"HTTP/1.1 100 Continue") and same(eb.split(b"\r\n\r\n", 1)[1]))
    # what Ollama clients probe: GET / (the exact text), HEAD / (the CLI's heartbeat), /api/show (context length and
    # capabilities), /api/tags with modified_at
    def get(method, path, body=None):
        c = http.client.HTTPConnection("127.0.0.1", s.port, timeout=10); c.request(method, path, body); r = c.getresponse(); return r.status, r.read()
    g1, g2, g3 = get("GET", "/"), get("HEAD", "/"), get("POST", "/api/show", json.dumps({"model": "qe"}))
    sh = json.loads(g3[1]) if g3[0] == 200 else {}
    tg = json.loads(get("GET", "/api/tags")[1])["models"][0]
    check("GET / 'Ollama is running', HEAD / 200, /api/show context_length and capabilities, /api/tags modified_at",
          g1 == (200, b"Ollama is running") and g2[0] == 200 and sh.get("model_info", {}).get("qwen3.context_length") == 8192
          and "tools" in sh.get("capabilities", []) and tg.get("modified_at", "").startswith("1970"))
finally:
    s.stop()
# a conversation longer than the context: the oldest messages are dropped (system messages kept), as Ollama does; the
# fewest that fit (one more message would not), the prompt == the template's for the kept ones, the reply == the CLI's
s = Server(["--ctx", "512"])
try:
    colors = ["red", "green", "blue", "amber", "violet", "teal", "ochre", "silver"]
    lm = [{"role": "system", "content": "You are a helpful assistant. Keep answers short."}]
    for i, c in enumerate(colors):
        lm += [{"role": "user", "content": f"Message {i}: " + " ".join(f"word{i}{k}" for k in range(25)) + f" My favourite colour today is {c}."},
               {"role": "assistant", "content": f"Noted: your favourite colour is {c}. " + " ".join(f"ack{i}{k}" for k in range(10))}]
    lm.append({"role": "user", "content": "What is my favourite colour today? One word."})
    st, b = s.post("/api/chat", {"messages": lm, "stream": False, "options": dict(GREEDY, num_predict=10)})
    k = re.findall(r"context: kept messages (\d+)\.\. of (\d+) \((\d+) tokens; (\d+) with one more\)", s.stderr())
    i, n, npk, npm = map(int, k[-1]) if k else (0, 0, 0, 0)
    kept = [m for m in lm[:i] if m["role"] == "system"] + lm[i:]
    check(f"--ctx 512: kept messages {i}.. of {n} ({npk} tokens, {npm} with one more): the template's prompt for them",
          st == 200 and n == len(lm) and 1 < i < n - 1 and npk < 512 <= npm and s.prompt() == qwen3(kept))
    expect("--ctx 512, cut conversation: == the CLI", qwen3(kept), [], 10, json.loads(b)["message"]["content"] if st == 200 else None)
    st, b = s.post("/api/chat", {"messages": [lm[0], {"role": "user", "content": "x " * 2000}], "stream": False})
    check("--ctx 512, one message longer than the context: 400", st == 400)
finally:
    s.stop()
if os.path.exists(DRAFT):
    s = Server(["--draft", DRAFT])
    try:
        m = [{"role": "user", "content": "Write a Python function that prints a 5x5 multiplication table."}]
        st, b = s.post("/api/chat", {"messages": m, "stream": False, "options": dict(GREEDY, num_predict=120)})
        expect("--draft: == the CLI", render(m), [], 120, json.loads(b)["message"]["content"])
        stash_case(s, "--draft, ")   # a restore with a draft attached (its K/V reset only changes acceptance, not the reply)
        # a stop string while a speculative step accepts several tokens: the tokens after it are dropped
        R = json.loads(b)["message"]["content"]; stp = R[40:46]
        st, b = s.post("/api/chat", {"messages": m, "stream": False, "options": dict(GREEDY, num_predict=120, stop=[stp])})
        r = json.loads(b)
        expect(f"--draft, stop {stp!r}: == the CLI's text up to it", render(m), [], 120, r["message"]["content"],
               r["done_reason"] == "stop" and r["message"]["content"] == R[:R.find(stp)], lambda want, got, stp=stp: want[:want.find(stp)] == got)
    finally:
        s.stop()
s = Server(["--kv4"])   # the stash with int8 K / 4-bit V rows (other row sizes than f16); the CLI oracle runs --kv4 too
try:
    stash_case(s, "--kv4, ", ["--kv4"])
finally:
    s.stop()
for name, conv, extra, n, got, other, cmp in PENDING:   # the server has stopped: the CLI can load the model
    want = cli(conv, extra, n)
    check(name, other and (cmp(want, got) if cmp else got == want))
print("server test:", "PASS" if not fails else "FAIL")
sys.exit(fails != 0)
