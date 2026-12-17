#!/usr/bin/env bash
# tok/s and tok/J of qe under locked SM clocks and power limits -> results/power.json.
# Needs root for nvidia-smi -lgc / -pl (sudo -n). The original power limit and unlocked clocks are restored on exit.
set -euo pipefail
cd "$(dirname "$0")/.."
make -s qe
PL0=$(nvidia-smi --query-gpu=power.limit --format=csv,noheader,nounits | head -1)
restore() { sudo -n nvidia-smi -rgc >/dev/null; sudo -n nvidia-smi -pl "$PL0" >/dev/null; }
trap restore EXIT
nice -n 19 python3 -I - "$PL0" <<'PY'
import json, statistics, subprocess, sys, threading, time
pl0 = sys.argv[1]
class Power:
    def __init__(s):
        s.p = subprocess.Popen(["nvidia-smi", "--query-gpu=power.draw,clocks.sm", "--format=csv,noheader,nounits", "-lms", "100"],
                               stdout=subprocess.PIPE, text=True); s.v = []
        threading.Thread(target=s.rd, daemon=True).start()
    def rd(s):
        for l in s.p.stdout:
            try: w, c = [float(x) for x in l.split(",")]; s.v.append((time.time(), w, c))
            except ValueError: pass
    def win(s, a, b):
        x = [v for v in s.v if a <= v[0] <= b]
        return statistics.mean(v[1] for v in x), statistics.median(v[2] for v in x)
def smi(*a): subprocess.run(["sudo", "-n", "nvidia-smi", *a], check=True, capture_output=True)
runs = {"single": (["./qe", "-p", "Explain, step by step, how a CPU cache hierarchy works.", "-n", "256", "--bench", "--json"], "decode_s", "decode_tok_s"),
        "batch32": (["./qe", "--batch", "32", "-n", "128", "--bench", "--json", "-p", "Explain how a CPU cache works.",
                     "-p", "Write a haiku about autumn.", "-p", "What is 17*23?"], "total_s", "aggregate_tok_s")}
settings = [("stock", None, None)] + [(f"sm<={m}", m, None) for m in (1650, 1500, 1350, 1200, 1000)] + [(f"pl={p}W", None, p) for p in (150, 125)]
pw = Power(); time.sleep(1); res = []
for name, mhz, pl in settings:
    smi("-rgc"); smi("-pl", pl0)
    if mhz: smi("-lgc", f"300,{mhz}")
    if pl: smi("-pl", str(pl))
    row = {"setting": name}
    for k, (args, dk, rk) in runs.items():
        out = subprocess.run(args, capture_output=True, text=True, check=True).stdout; t1 = time.time()
        j = json.loads(out.strip().splitlines()[-1]); w, c = pw.win(t1 - j[dk] + 0.2, t1 - 0.05)
        row[k] = {"tok_s": j[rk], "power_w": w, "tok_per_j": j[rk] / w, "sm_mhz": c}
    res.append(row); print(name, {k: {kk: round(vv, 3) for kk, vv in v.items()} for k, v in row.items() if k != "setting"}, file=sys.stderr)
pw.p.terminate()
json.dump({"date": time.strftime("%Y-%m-%dT%H:%M:%S"), "restored_power_limit_w": pl0, "sweep": res}, open("results/power.json", "w"), indent=1)
PY
