#!/usr/bin/env python3
"""Emit tokenizer test records: reference ids from results/ref_tokens.json, plus round-trip-only
records (nids = -1) from every UTF-8 file under src/, bench/, docs/."""
import glob, json, os, sys
ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
out = sys.stdout.buffer
chat = lambda p: f"<|im_start|>user\n{p}<|im_end|>\n<|im_start|>assistant\n<think>\n\n</think>\n\n"
for r in json.load(open(os.path.join(ROOT, "results", "ref_tokens.json"))):
    b = (chat(r["prompt"]) if r["chat"] else r["prompt"]).encode()
    out.write(b"%d\n" % len(b) + b + (" ".join(map(str, [len(r["ids"])] + r["ids"])) + "\n").encode())
for f in sorted(glob.glob(os.path.join(ROOT, "src", "*.[ch]")) + glob.glob(os.path.join(ROOT, "docs", "**", "*.md"), recursive=True)):
    b = open(f, "rb").read()
    out.write(b"%d\n" % len(b) + b + b"-1\n")
