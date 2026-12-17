#!/usr/bin/env bash
# T1: measure hardware ceilings + idle/busy board power -> results/hw.json
set -euo pipefail
cd "$(dirname "$0")/.."
MODEL=/var/lib/ollama/blobs/sha256-d3d1f4bba1791055f8906f95aa63fc80d03ddde9ae2ef8a78f46654892a8720b
mkdir -p build results
gcc -O2 -I/opt/cuda/include bench/probe.c -o build/probe -lcuda
for p in bench/probe_bw.ptx bench/probe_mma.ptx; do ptxas -arch=sm_75 "$p" -o /dev/null; done
sample() { nvidia-smi --query-gpu=power.draw,clocks.sm,clocks.mem,utilization.gpu --format=csv,noheader,nounits -lms 100 > "$1" & echo $!; }
# idle power, 10 s
pid=$(sample build/power_idle.csv); sleep 10; kill $pid
# busy: probe holds 15 s of streaming reads after its measurements
pid=$(sample build/power_busy.csv)
nice -n 19 build/probe bench "$MODEL" 15 > build/probe.json
kill $pid
# busy int8 tensor cores: 15 s sustained imma, sampled separately
pid=$(sample build/power_imma.csv)
nice -n 19 build/probe bench "" 0 15 > build/probe_imma.json
kill $pid
python3 -I - build/probe.json build/power_idle.csv build/power_busy.csv "$(uptime)" "$(nvidia-smi --query-gpu=power.limit,driver_version --format=csv,noheader)" <<'PY'
import json, sys, statistics as st
probe = json.load(open(sys.argv[1]))
def rows(p): return [[float(x) for x in l.split(',')] for l in open(p) if l.strip()]
idle = rows(sys.argv[2]); busy = rows(sys.argv[3])
# busy window = samples with >=90% utilization
hot = [r for r in busy if r[3] >= 90] or busy
probe.update({
  "idle_power_w_min": min(r[0] for r in idle), "idle_power_w_median": st.median(r[0] for r in idle),
  "busy_bw_power_w_median": st.median(r[0] for r in hot), "busy_samples": len(hot),
  "busy_sm_clock_mhz_median": st.median(r[1] for r in hot),
  "uptime": sys.argv[4], "power_limit_driver": sys.argv[5],
})
imma = [r for r in rows("build/power_imma.csv")[-120:] if r[3] >= 90]  # last 12 s = inside the 15 s hold
probe.update({"imma_hold_tops": json.load(open("build/probe_imma.json"))["imma_hold_tops"],
  "busy_imma_power_w_median": st.median(r[0] for r in imma), "busy_imma_samples": len(imma),
  "busy_imma_sm_clock_mhz_median": st.median(r[1] for r in imma)})
import datetime; probe["date"] = datetime.datetime.now().isoformat(timespec="seconds")
json.dump(probe, open("results/hw.json", "w"), indent=1); print(json.dumps(probe, indent=1))
PY
