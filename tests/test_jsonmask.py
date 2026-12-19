#!/usr/bin/env python3
"""The JSON automaton of qe --listen's "format": "json" (src/server.c, jf_byte), compiled alone and checked against
Python's json module and llama.cpp's json grammar (root an object; ws ::= "" | " " | "\\n" [ \\t]{0,20}, none before
the root; numbers of at most 16 integer / 16 fraction / 3 exponent digits; strings of whole UTF-8 characters, no
control bytes or DEL). Every prefix of a valid object is accepted and only the whole is complete; mutated objects are
complete exactly when Python parses them as an object; hand-written cases cover each rule. No GPU."""
import json, os, random, re, subprocess, sys
ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
src = open(os.path.join(ROOT, "src", "server.c")).read()
a, b = src.index('// ---- "format": "json"'), src.index("// the mask of tokens")
harness = os.path.join(ROOT, "build", "test_jsonmask")
os.makedirs(os.path.dirname(harness), exist_ok=True)
open(harness + ".c", "w").write("#include <ctype.h>\n#include <stdio.h>\n#include <string.h>\n" + src[a:b] + r"""
int main(void) {   // each line: hex bytes; prints how many bytes were accepted and whether the object is complete
    static char line[1 << 17]; static unsigned char s[1 << 16];
    while (fgets(line, sizeof line, stdin)) {
        size_t n = strlen(line) / 2, ok = 0;
        for (size_t i = 0; i < n; i++) { unsigned v; sscanf(line + 2 * i, "%2x", &v); s[i] = (unsigned char)v; }
        JF f; jf_init(&f);
        for (; ok < n; ok++) if (!jf_byte(&f, s[ok])) break;
        printf("%zu %d\n", ok, ok == n && jf_done(&f));
    }
}
""")
subprocess.run(["cc", "-O1", "-o", harness, harness + ".c"], check=True)
def run(cases):
    out = subprocess.run([harness], input="".join(c.hex() + "\n" for c in cases).encode(), capture_output=True, check=True).stdout.decode()
    return [tuple(map(int, l.split())) for l in out.splitlines()]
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
print("json mask test:", "PASS" if not fails else "FAIL")
sys.exit(fails != 0)
