#!/usr/bin/env python3
"""Fuzz corpus for tests/fuzz_server.c (built by tests/test_fuzz.py): lines "<path> <seed> <body>" (the body on one line)."""
import json, random, sys
r = random.Random(int(sys.argv[2]) if len(sys.argv) > 2 else 1)
TOOLS = [{"type": "function", "function": {"name": "get_weather", "description": "Weather", "parameters": {"type": "object",
          "properties": {"city": {"type": "string"}, "n": {"type": "number"}}, "required": ["city"]}}}]
SCH = {"type": "object", "properties": {"a": {"type": "integer"}, "b": {"anyOf": [{"type": "string"}, {"type": "null"}]},
       "c": {"type": "array", "items": {"enum": ["x", "y", 1, True]}, "maxItems": 3}}, "required": ["a"]}
def msgs():
    m = []
    if r.random() < .5: m.append({"role": "system", "content": "Be brief. " * r.randint(0, 50)})
    for i in range(r.randint(1, 6)):
        m.append({"role": "user", "content": r.choice(["hi", "What is 2+2?", "x" * r.randint(0, 3000), "日本 😀", "<tool_response>ok</tool_response>"])})
        if r.random() < .6:
            a = {"role": "assistant", "content": r.choice(["ok", "<think>\nhm\n</think>\n\nfine", ""])}
            if r.random() < .3: a["tool_calls"] = [{"function": {"name": "get_weather", "arguments": r.choice([{"city": "Paris"}, "{\"city\": 1}", {}])}}]
            if r.random() < .2: a["reasoning_content"] = "because"
            m.append(a)
            if r.random() < .2: m.append({"role": "tool", "content": "sunny", "tool_call_id": "1"})
    return m
def opts():
    o = {}
    for k, v in [("temperature", [0, 0.7, 2]), ("num_predict", [1, 5, 50, -1]), ("stop", [["e"], "re", ["</", "x"], []]),
                 ("seed", [1, 7]), ("top_k", [0, 40]), ("top_p", [0.9, 1]), ("repeat_penalty", [1, 1.1]), ("num_ctx", [512])]:
        if r.random() < .3: o[k] = r.choice(v)
    return o
def seeds():
    out = []
    for _ in range(40):
        m = msgs(); o = opts()
        b = {"messages": m, "options": o, "stream": r.random() < .5}
        x = r.random()
        if x < .2: b["tools"] = TOOLS
        elif x < .35: b["format"] = "json"
        elif x < .5: b["format"] = SCH
        elif x < .6: b["think"] = True
        out.append(("/api/chat", b))
        g = {"prompt": r.choice(["The capital of France is", "", "x" * 2000]), "raw": r.random() < .3, "options": o, "stream": r.random() < .5}
        if r.random() < .3: g["format"] = r.choice(["json", SCH, {"enum": ["yes", "no"]}])
        if r.random() < .2: g["system"] = "sys"
        out.append(("/api/generate", g))
        v = {"messages": m, "temperature": 0, "max_tokens": r.choice([5, 50]), "stream": r.random() < .5}
        y = r.random()
        if y < .2: v["tools"] = TOOLS
        elif y < .35: v["response_format"] = {"type": "json_object"}
        elif y < .5: v["response_format"] = {"type": "json_schema", "json_schema": {"name": "s", "schema": SCH}}
        if r.random() < .2: v["stop"] = r.choice(["e", ["a", "b"]])
        out.append(("/v1/chat/completions", v))
        out.append(("/api/show", {"model": "qe"}))
    return out
def mutate_obj(o, d=0):
    if isinstance(o, dict) and o and r.random() < .5:
        k = r.choice(list(o)); op = r.random()
        if op < .3: del o[k]
        elif op < .6: o[k] = r.choice([None, 1, -1, 1e308, "", [], {}, True, "x" * 10, [None], {"a": []}])
        else: mutate_obj(o[k], d + 1)
    elif isinstance(o, list) and o and r.random() < .5:
        i = r.randrange(len(o)); op = r.random()
        if op < .3: del o[i]
        elif op < .6: o[i] = r.choice([None, 1, "", [], {}, {"role": "user"}, {"content": 5}])
        else: mutate_obj(o[i], d + 1)
    return o
def mutate_text(t):
    b = bytearray(t.encode())
    for _ in range(r.randint(1, 4)):
        if not b: break
        i = r.randrange(len(b)); op = r.random()
        if op < .3: del b[i]
        elif op < .6: b.insert(i, r.choice(b'{}[]",:\\u0\x00\xff\xc3 -eE.'))
        elif op < .8: b[i] = r.randrange(256)
        else: b[i:i] = b[max(0, i - 20):i] * r.randint(1, 50)
    return b.replace(b"\n", b" ").decode("latin-1")
n = int(sys.argv[1])
base = seeds()
for p, b in base: print(p, r.randrange(1 << 30), json.dumps(b, ensure_ascii=False).replace("\n", "\\n"))
for i in range(n):
    p, b = r.choice(base); x = r.random()
    if x < .45: print(p, r.randrange(1 << 30), json.dumps(mutate_obj(json.loads(json.dumps(b))), ensure_ascii=False))
    elif x < .9: print(p, r.randrange(1 << 30), mutate_text(json.dumps(b, ensure_ascii=r.random() < .5)))
    else: print(p, r.randrange(1 << 30), r.choice(["[" * 5000, "{\"messages\":" * 3000, "\"" + "\\u" * 100, "{\"a\":1e999999}", "{}", "null", "{\"messages\": [{\"role\": \"user\", \"content\": \"" + "\\ud800" * 50 + "\"}]}"]))
