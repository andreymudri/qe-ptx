#!/usr/bin/env python3
"""Print prompt ids and greedy ids of reference case argv[1] (default 0) for tests/test_ref.c and tests/test_engine."""
import json, os, sys
ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
r = json.load(open(os.path.join(ROOT, "results", "ref_tokens.json")))[int(sys.argv[1]) if len(sys.argv) > 1 else 0]
print(len(r["ids"]), *r["ids"]); print(len(r["greedy_ids"]), *r["greedy_ids"])
