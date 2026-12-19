#!/usr/bin/env python3
"""The JSON automaton of qe --listen's "format" (src/server.c, js_comp and jf_byte), compiled alone (with the server's
JSON parser) and checked against Python's json module and llama.cpp's json grammar (root an object; ws ::= "" | " " |
"\\n" [ \\t]{0,20}, none before the root; numbers of at most 16 integer / 16 fraction / 3 exponent digits; strings of
whole UTF-8 characters, no control bytes or DEL). Every prefix of a valid object is accepted and only the whole is
complete; mutated objects are complete exactly when Python parses them as an object; hand-written cases cover each
rule. JSON schemas: valid instances of several schemas (and their prefixes) are accepted, mutated ones are complete
exactly when a Python validator of the same subset accepts them (properties in schema order, no others, required
ones present), the unsupported keywords are refused, and hand-written cases cover each keyword. No GPU."""
import json, os, random, re, subprocess, sys
ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
src = open(os.path.join(ROOT, "src", "server.c")).read()
a, b = src.index('// ---- "format": "json"'), src.index("// the mask of tokens")
pa, pb = src.index("// ---- JSON: a parsed value tree"), src.index("static int wall(")
harness = os.path.join(ROOT, "build", "test_jsonmask")
os.makedirs(os.path.dirname(harness), exist_ok=True)
open(harness + ".c", "w").write("#include <ctype.h>\n#include <math.h>\n#include <stdarg.h>\n#include <stddef.h>\n"
    "#include <stdint.h>\n#include <stdio.h>\n#include <stdlib.h>\n#include <string.h>\n" + src[pa:pb] + src[a:b] + r"""
int main(void) {   // a line "S<schema JSON>" (or "Sjson") sets the root and prints "E <error>" or "N <node>"; other
    // lines: hex bytes; prints how many bytes were accepted and whether the reply is complete
    static char line[1 << 17]; static unsigned char s[1 << 16]; int root = -1;
    while (fgets(line, sizeof line, stdin)) {
        if (line[0] == 'S') {
            line[strcspn(line, "\n")] = 0;
            if (!strcmp(line + 1, "json")) { root = js_object(); printf("N %d\n", root); continue; }
            J *v = jparse(line + 1);
            if (!v) { printf("E bad JSON\n"); continue; }
            root = js_compile(v);
            if (js_err) printf("E %s\n", js_err); else printf("N %d\n", root);
            continue;
        }
        size_t n = strlen(line) / 2, ok = 0;
        for (size_t i = 0; i < n; i++) { unsigned v; sscanf(line + 2 * i, "%2x", &v); s[i] = (unsigned char)v; }
        JF f, g; jf_init(&f, root);
        for (; ok < n; ok++) {   // through jf_cp onto garbage each byte (the mask's copies hold only depth frames)
            memset(&g, 0xA5, sizeof g); jf_cp(&g, &f); f = g;
            if (!jf_byte(&f, s[ok])) break;
        }
        printf("%zu %d\n", ok, ok == n && jf_done(&f));
    }
}
""")
subprocess.run(["cc", "-O1", "-Wall", "-Wno-unused-function", "-o", harness, harness + ".c"], check=True)
def run(cases, schema="json"):
    inp = "S" + (schema if isinstance(schema, str) else json.dumps(schema)) + "\n" + "".join(c.hex() + "\n" for c in cases)
    out = subprocess.run([harness], input=inp.encode(), capture_output=True, check=True).stdout.decode().splitlines()
    assert out[0].startswith("N "), out[0]
    return [tuple(map(int, l.split())) for l in out[1:]]
def compile_error(schema):
    out = subprocess.run([harness], input=("S" + json.dumps(schema) + "\n").encode(), capture_output=True, check=True).stdout.decode()
    return out[2:].strip() if out.startswith("E ") else None
fails = 0
def check(name, ok):
    global fails
    fails += not ok
    print(f"{name}: {'ok' if ok else 'FAIL'}")

r = random.Random(7)
def value(d=0):
    k = r.random()
    if d > 3 or k < .3:
        return r.choice([0, -1, 12, 3.5, -0.25, 1e-3, 2.5e10, True, False, None, "x", "héllo \"q\" \\ \t\n", "", "a/b",
                         "\u0001", "日本語", "emoji 😀", 1234567890123456])
    if k < .65: return {f"k{i}": value(d + 1) for i in range(r.randint(0, 3))}
    return [value(d + 1) for _ in range(r.randint(0, 3))]
valid = []
for _ in range(1500):
    o = {f"key{i}": value() for i in range(r.randint(0, 4))}
    form = r.choice([dict(separators=(",", ":")), dict(separators=(", ", ": ")), dict(indent=2), dict(indent=4)])
    valid.append(json.dumps(o, ensure_ascii=r.random() < .5, **form).encode())
res = run(valid)
check(f"{len(valid)} valid objects (compact, spaced, indented; escapes, UTF-8): accepted and complete",
      all(x == (len(v), 1) for v, x in zip(valid, res)))
pre = [v[:k] for v in valid[:300] for k in range(len(v))]
check(f"{len(pre)} proper prefixes: accepted, not complete", all(x == (len(p), 0) for p, x in zip(pre, run(pre))))

mut = []
for v in valid:
    m = list(v.decode())
    for _ in range(r.randint(1, 3)):
        i = r.randrange(len(m) + 1); op = r.random()
        if op < .4 and m: del m[min(i, len(m) - 1)]
        elif op < .8: m.insert(i, r.choice('{}[]",:.eE+-tfnulax\\/'))
        else: m = m[:i]
    mut.append("".join(m).encode())
def python_object(t):
    try: return isinstance(json.loads(t), dict)
    except ValueError: return False
def grammar_excludes(t):   # what the grammar refuses on purpose but Python accepts
    s = t.decode("utf-8", "replace")
    return bool(re.search(r" \n|\n\n|  |\n[ \t]{21}|\d{17}|[eE][+-]?\d{4}|^\s|\x7f", s))
bad = [t for t, x in zip(mut, run(mut)) if (x == (len(t), 1)) != python_object(t) and not grammar_excludes(t)]
check(f"{len(mut)} mutated objects: complete exactly when Python parses an object ({len(bad)} differ)", not bad)
for t in bad[:5]: print("   ", t[:120])

cases = [  # (bytes, accepted bytes or -1 for all, complete)
    (b'{"a":1}', -1, 1), (b'{"a" : [1, 2]}', -1, 1), (b'{"a":-0.5e+10}', -1, 1), (b'{ }', -1, 1), (b'{}', -1, 1),
    (b'{"a":true,"b":null,"c":false}', -1, 1), (b'{"a":1 ,"b":2}', -1, 1), (b'{}\n    ', -1, 1), (b'{\n\t"a": 1}', -1, 1),
    (b'{"a":"\\u00e9\\n\\"x"}', -1, 1), ('{"a":"é😀"}'.encode(), -1, 1),
    (b'{"a":[1,]}', 8, 0), (b'{"a":01}', 6, 0), (b' {}', 0, 0), (b'{}  ', 3, 0), (b'{"a":1.}', 7, 0), (b'{"a":1e}', 7, 0),
    (b'{"a":-}', 6, 0), (b'{"a":"\n"}', 6, 0), (b'{"a":' + b"1" * 17 + b"}", 21, 0), (b'[1]', 0, 0), (b'{"a":1}x', 7, 0),
    (b'{"a":tru}', 8, 0), (b'{"a",}', 4, 0), (b'{"a":1,}', 7, 0), (b'{\n\n"a":1}', 2, 0), (b'{\n' + b" " * 21 + b'"a":1}', 22, 0),
    (b'{"a":1e1234}', 10, 0), (b'{"a":"\x7f"}', 6, 0), (b'{"a":"\xe4"}', 7, 0), (b'{"a":"\x80"}', 6, 0), (b'{"a":"\xc3\xa9"}', -1, 1),
    (b'{"a":"\\x"}', 7, 0), (b'{"a":"\\u12g4"}', 10, 0), (b'{"a":' * 65, 320, 0)]
res = run([c for c, _, _ in cases])
wrong = [(c, x) for (c, n, d), x in zip(cases, res) if x != ((len(c) if n < 0 else n), d)]
check(f"{len(cases)} hand-written cases (whitespace, numbers, literals, escapes, UTF-8, DEL, depth)", not wrong)
for c, x in wrong: print("   ", c[:60], x)
# ---- JSON schemas ----
DEFS = {"$defs": {"Node": {"type": "object", "properties": {"v": {"type": "integer"}, "next": {"anyOf": [{"$ref": "#/$defs/Node"}, {"type": "null"}]}},
                           "required": ["v", "next"]},
                  "Pet": {"type": "object", "properties": {"name": {"type": "string"}, "kind": {"enum": ["cat", "dog"]}},
                          "required": ["name", "kind"], "title": "Pet"}}}
SCHEMAS = [
    {"type": "object", "properties": {"name": {"type": "string"}, "age": {"type": "integer"}, "score": {"type": "number"},
     "ok": {"type": "boolean"}, "tags": {"type": "array", "items": {"type": "string"}, "maxItems": 3}},
     "required": ["name", "age"]},
    {"type": "object", "properties": {"a": {"type": "integer"}, "b": {"type": ["string", "null"]}, "c": {"const": "x"}},
     "required": ["c"], "additionalProperties": False},
    dict(DEFS, type="object", properties={"owner": {"type": "string"}, "pets": {"type": "array", "items": {"$ref": "#/$defs/Pet"},
         "minItems": 1}, "best": {"anyOf": [{"$ref": "#/$defs/Pet"}, {"type": "null"}], "default": None}}, required=["pets"]),
    {"type": "array", "items": {"type": "object", "properties": {"x": {"type": "number"}, "y": {"type": "number"}},
     "required": ["x", "y"]}, "maxItems": 4},
    {"type": "object", "properties": {"meta": {"type": "object"}, "list": {"type": "array"}, "any": {}}, "required": ["meta"]},
    {"type": "object", "properties": {"color": {"anyOf": [{"enum": ["red", "green", "greenish", "blue"]}, {"type": "null"}]}, "n": {"type": "integer"}}},
    dict(DEFS, **{"$ref": "#/$defs/Node"}),   # recursive, a $ref root beside its $defs
    {"type": "object", "properties": {"a": {"type": "array", "maxItems": 2}, "b": {"type": "array", "items": {"type": "array", "maxItems": 1}, "minItems": 1, "maxItems": 2}},
     "required": ["a", "b"]},
]
def resolve(sch):
    while "$ref" in sch: sch = DEFS["$defs"][sch["$ref"].split("/")[-1]]
    return sch
def valid_inst(sch, v):   # the same subset, with llama.cpp's object rule (schema order, no other keys)
    sch = resolve(sch)
    if "anyOf" in sch: return any(valid_inst(b, v) for b in sch["anyOf"])
    if "const" in sch: return type(v) is type(sch["const"]) and v == sch["const"]
    if "enum" in sch: return any(type(v) is type(e) and v == e for e in sch["enum"])
    t = sch.get("type"); ts = t if isinstance(t, list) else [t] if t else None
    kind = {type(None): "null", bool: "boolean", int: "integer", float: "number", str: "string", list: "array"}.get(type(v), "object")
    if ts and not (kind in ts or (kind == "integer" and "number" in ts)): return False
    if kind == "object":
        if "properties" not in sch and sch.get("additionalProperties") is not False: return True
        props = list(sch.get("properties", {})); keys = [k for k, _ in v]
        if len(set(keys)) != len(keys) or any(k not in props for k in keys): return False
        if [props.index(k) for k in keys] != sorted(props.index(k) for k in keys): return False
        if any(r not in keys for r in sch.get("required", [])): return False
        return all(valid_inst(sch["properties"][k], x) for k, x in v)
    if kind == "array":
        if not sch.get("minItems", 0) <= len(v) <= sch.get("maxItems", 1 << 30): return False
        return "items" not in sch or all(valid_inst(sch["items"], x) for x in v)
    return True
class Obj(list): pass   # object as ordered pairs (json.loads object_pairs_hook), so key order and duplicates are seen
def loads_pairs(t): return json.loads(t, object_pairs_hook=Obj)
def gen(sch, d=0):
    sch = resolve(sch)
    if "anyOf" in sch: return gen(sch["anyOf"][-1] if d > 3 else r.choice(sch["anyOf"]), d + 1)
    if "const" in sch: return sch["const"]
    if "enum" in sch: return r.choice(sch["enum"])
    t = sch.get("type"); t = r.choice(t) if isinstance(t, list) else t
    if t is None: return value(d + 2)
    if t == "object":
        if "properties" not in sch: return {f"k{i}": value(d + 2) for i in range(r.randint(0, 2))}
        req = sch.get("required", [])
        return {k: gen(ps, d + 1) for k, ps in sch["properties"].items() if k in req or r.random() < .6}
    if t == "array":
        lo, hi = sch.get("minItems", 0), min(sch.get("maxItems", 3), 3)
        return [gen(sch.get("items", {}), d + 1) for _ in range(r.randint(lo, max(lo, hi)))]
    return {"string": lambda: r.choice(["", "a b", "é \"q\"", "日本"]), "integer": lambda: r.choice([0, -7, 42, 1234567]),
            "number": lambda: r.choice([0, 1.5, -2.25e-3, 7]), "boolean": lambda: r.random() < .5, "null": lambda: None}[t]()
def dumps(o):
    form = r.choice([dict(separators=(",", ":")), dict(separators=(", ", ": ")), dict(indent=2)])
    return json.dumps(o, ensure_ascii=r.random() < .5, **form).encode()
for si, sch in enumerate(SCHEMAS):
    err = compile_error(sch)
    if err: check(f"schema {si} compiles", False); print("   ", err); continue
    good = [dumps(gen(sch)) for _ in range(300)]
    res = run(good, sch)
    bad = [(g, x) for g, x in zip(good, res) if x != (len(g), 1)]
    check(f"schema {si}: {len(good)} valid instances accepted and complete", not bad)
    for g, x in bad[:3]: print("   ", g[:120], x)
    pre = [g[:k] for g in good[:60] for k in range(len(g))]
    bad = [(p, x) for p, x in zip(pre, run(pre, sch)) if x[0] != len(p)]
    check(f"schema {si}: {len(pre)} prefixes accepted", not bad)
    for g, x in bad[:3]: print("   ", g[:120], x)
    mut = []
    for g in good:
        m = list(g.decode())
        for _ in range(r.randint(1, 3)):
            i = r.randrange(len(m) + 1); op = r.random()
            if op < .4 and m: del m[min(i, len(m) - 1)]
            elif op < .8: m.insert(i, r.choice('{}[]",:.eE+-0123tfnulax'))
            else: m = m[:i]
        mut.append("".join(m).encode())
    for _ in range(300):
        o = gen(sch)
        if not isinstance(o, dict): continue
        ks = list(o); op = r.random()
        if op < .33 and ks: del o[r.choice(ks)]
        elif op < .66 and len(ks) > 1: i, j = r.sample(range(len(ks)), 2); ks[i], ks[j] = ks[j], ks[i]; o = {k: o[k] for k in ks}
        else: o["zz"] = 1
        mut.append(dumps(o))
    def py_ok(t):
        try: v = loads_pairs(t)
        except ValueError: return False
        return valid_inst(sch, v)
    bad = [t for t, x in zip(mut, run(mut, sch)) if (x == (len(t), 1)) != py_ok(t) and not grammar_excludes(t)]
    check(f"schema {si}: {len(mut)} mutated: complete exactly when valid under the schema ({len(bad)} differ)", not bad)
    for t in bad[:5]: print("   ", t[:120])
refused = [{"type": "string", "pattern": "a+"}, {"type": "string", "minLength": 2}, {"type": "object", "properties": {}, "additionalProperties": True},
           {"anyOf": [{"type": "string"}, {"enum": ["a"]}]}, {"items": [{"type": "string"}]}, {"$ref": "#/nowhere"}, {"enum": [[1]]},
           {"type": "strin"}, {"required": ["a"]}, {"type": "object", "properties": {"a": {}}, "required": ["b"]}, {"anyOf": [{"type": "string"}], "oneOf": [{"type": "integer"}]}, {"type": "array", "minItems": 3, "maxItems": 2}, False, "x"]
errs = [compile_error(x) for x in refused]
check(f"{len(refused)} unsupported schemas refused", all(errs))
for x, e in zip(refused, errs): print("   ", json.dumps(x)[:70], "->", e)
S0 = SCHEMAS[0]
NESTED = {"anyOf": [{"anyOf": [{"type": "object", "properties": {"a": {"type": "string"}}, "required": ["a"]}, {"type": "null"}]}, {"type": "string"}]}
REFU = {"$defs": {"U": {"anyOf": [{"type": "integer"}, {"type": "string"}]}}, "type": "object",
        "properties": {"x": {"anyOf": [{"$ref": "#/$defs/U"}, {"type": "null"}]}}}
REFROOT = {"$defs": {"A": {"type": "array", "items": {"$ref": "#/$defs/A"}}}, "$ref": "#/$defs/A", "title": "A"}
scases = [  # (schema, bytes, accepted bytes or -1 for all, complete)
    (S0, b'{"name":"x","age":3}', -1, 1), (S0, b'{"name":"x"}', 11, 0), (S0, b'{"age":3,"name":"x"}', 2, 0),
    (S0, b'{"name":"x","age":3.5}', 19, 0), (S0, b'{"name":"x","age":3e1}', 19, 0), (S0, b'{"name":"x","age":-0,"score":1e2}', -1, 1),
    (S0, b'{"name":"x","age":3,"tags":["a","b","c","d"]}', 39, 0), (S0, b'{"name":"x","age":3,"extra":1}', 21, 0),
    (S0, b'{"name":"x","age":3,"name":"y"}', 21, 0), (S0, b'{"name":1}', 8, 0), (S0, b'[]', 0, 0),
    (SCHEMAS[1], b'{"c":"x"}', -1, 1), (SCHEMAS[1], b'{"c":"y"}', 6, 0), (SCHEMAS[1], b'{"b":null,"c":"x"}', -1, 1), (SCHEMAS[1], b'{}', 1, 0),
    (SCHEMAS[3], b'[]', -1, 1), (SCHEMAS[3], b'[{"x":1,"y":2},{"x":1,"y":2},{"x":1,"y":2},{"x":1,"y":2}]', -1, 1),
    (SCHEMAS[3], b'[{"x":1,"y":2},{"x":1,"y":2},{"x":1,"y":2},{"x":1,"y":2},', 56, 0),
    (SCHEMAS[5], b'{"color":"green"}', -1, 1), (SCHEMAS[5], b'{"color":"greenish"}', -1, 1), (SCHEMAS[5], b'{"color":"gre"}', 13, 0),
    ({"type": "integer"}, b'12', -1, 1), ({"type": "integer"}, b'12.5', 2, 0), ({"enum": [1, 12, "a"]}, b'1', -1, 1),
    ({"enum": [1, 12, "a"]}, b'12', -1, 1), ({"enum": [1, 12, "a"]}, b'13', 1, 0), ({"enum": [1, 12, "a"]}, b'"a"', -1, 1),
    ({"enum": [True, None]}, b'null', -1, 1), ({"type": "string"}, b'"hi"\n', -1, 1), ({"type": "string"}, b' "hi"', 0, 0),
    ({"type": "object", "additionalProperties": False}, b'{}', -1, 1), ({"type": "object", "additionalProperties": False}, b'{"a":1}', 1, 0),
    ({"type": "array", "minItems": 2}, b'[1]', 2, 0), ({"type": "array", "minItems": 2}, b'[1, "x"]', -1, 1),
    ({"type": ["integer", "string"]}, b'"a"', -1, 1), ({"type": ["integer", "string"]}, b'true', 0, 0),
    ({}, b'[1, {"a": null}]', -1, 1), (SCHEMAS[2], b'{"pets":[{"name":"a","kind":"cat"}],"best":null}', -1, 1),
    (SCHEMAS[2], b'{"pets":[{"name":"a","kind":"cow"}]}', 30, 0), (SCHEMAS[2], b'{"pets":[]}', 9, 0),
    # a nested anyOf (directly, and through a $ref) follows the inner branch; a $ref root beside its $defs (Pydantic)
    (NESTED, b'{"zzz":1}', 2, 0), (NESTED, b'{"a":"x"}', -1, 1), (NESTED, b'null', -1, 1), (NESTED, b'"s"', -1, 1),
    (REFU, b'{"x":1.5}', 6, 0), (REFU, b'{"x":"s"}', -1, 1), (REFU, b'{"x":null}', -1, 1),
    (REFROOT, b'[[],[[]]]', -1, 1), (REFROOT, b'[1]', 1, 0),
    (SCHEMAS[6], b'{"v":1,"next":{"v":2,"next":null}}', -1, 1), (SCHEMAS[6], b'{"v":1,"next":{"x":2}}', 16, 0),
    (SCHEMAS[7], b'{"a":[1,2],"b":[[1],[]]}', -1, 1), (SCHEMAS[7], b'{"a":[1,2],"b":[[1,', 18, 0), (SCHEMAS[7], b'{"a":[],"b":[]}', 13, 0),
    ({"type": "object", "properties": {"a": {}, "b": {}}}, b'{"a":1,"b":2,', 12, 0),   # no ',' with no property left
    ({"type": "array", "maxItems": 0}, b'[]', -1, 1), ({"type": "array", "maxItems": 0}, b'[1]', 1, 0),
    ({"enum": ["a\"b", "é"]}, b'"a\\"b"', -1, 1), ({"enum": ["a\"b", "é"]}, '"é"'.encode(), -1, 1),
    ({"enum": ["a\"b", "é"]}, b'"\\u00e9"', 1, 0),   # enum strings as JSON-encodes them (raw UTF-8), not escaped
    (SCHEMAS[5], b'{"color":null,"n":1}', -1, 1), (SCHEMAS[5], b'{"color":"blue"}', -1, 1),
]
wrong = []
for sch, c, n, d in scases:
    x = run([c], sch)[0]
    if x != ((len(c) if n < 0 else n), d): wrong.append((sch, c, x))
check(f"{len(scases)} hand-written schema cases (order, required, extra keys, integer, enum, const, items, anyOf, nested anyOf, $ref)", not wrong)
for sch, c, x in wrong: print("   ", json.dumps(sch)[:60], c[:60], x)
print("json mask test:", "PASS" if not fails else "FAIL")
sys.exit(fails != 0)
