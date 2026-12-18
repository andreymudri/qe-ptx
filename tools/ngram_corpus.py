#!/usr/bin/env python3
"""Generate the n-gram draft table's corpus: qe's own greedy output (-n 384, --batch 32) for every prompt in
tools/ngram_prompts.json (1,528 prompts on topics and tasks other than bench/prompts.json's), one line of ids per prompt.

usage: ngram_corpus.py OUT [qe binary [prompts.json]]"""
import json, os, subprocess, sys
ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
P = json.load(open(sys.argv[3] if len(sys.argv) > 3 else os.path.join(ROOT, "tools/ngram_prompts.json")))
qe = sys.argv[2] if len(sys.argv) > 2 else os.path.join(ROOT, "qe")
with open(sys.argv[1], "w") as out:
    for k in range(0, len(P), 32):
        c = P[k:k + 32]
        o = subprocess.run([qe, "--batch", str(len(c)), "-n", "384", "--ids"] + sum([["-p", p] for p in c], []),
                           capture_output=True, check=True, env=dict(os.environ, QE_NONGRAM="1"))
        ids = {}
        for line in o.stdout.decode("utf-8", "replace").splitlines():
            if line.startswith("ids["): ids[int(line[4:line.index("]")])] = line.split(":", 1)[1].split()
        assert sorted(ids) == list(range(len(c))), "missing ids lines"
        for s in sorted(ids): out.write(" ".join(ids[s]) + "\n")
        print(f"{k + len(ids)}/{len(P)}", file=sys.stderr, flush=True)
