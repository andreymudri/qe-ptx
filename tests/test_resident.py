#!/usr/bin/env python3
"""qe --serve / --attach: an attached client must produce the same ids as a normal load (single-stream and --batch),
must not upload (load time far below a normal load), and without a server --attach must fall back to a normal load.
The server's handle file must be gone after SIGTERM. A normal load cannot run while the server holds the weights
(8 GB card), so the references are taken first."""
import os, signal, subprocess, sys, time
ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
QE = os.path.join(ROOT, "qe")
HANDLE = os.path.join(os.environ.get("XDG_RUNTIME_DIR") or "/tmp", "qe-resident")
P = "Write a long story about a lighthouse keeper."
fails = 0
def run(*a):
    r = subprocess.run([QE, "-p", P, "-n", "48", "--bench", "--ids", *a], capture_output=True, text=True, cwd=ROOT)
    ids = [l for l in r.stdout.splitlines() if l.startswith("ids")]   # "ids:" or "ids[s]:" (--batch)
    load = next((float(w) for l in (r.stdout + r.stderr).splitlines() if "[qe]" in l
                 for k, w in zip(l.split(), l.split()[1:]) if k == "load"), None)
    return r, ids, load
def check(name, ok):
    global fails
    print(f"{name}: {'ok' if ok else 'FAIL'}"); fails += not ok
if os.path.exists(HANDLE):
    sys.exit(f"{HANDLE} exists: a server is running; stop it first")
_, ref1, _ = run()
_, ref8, _ = run("--batch", "8")
r, ids, _ = run("--attach")
check("--attach without a server falls back to a normal load", ids == ref1 and "no server running" in r.stderr)
srv = subprocess.Popen([QE, "--serve"], stderr=subprocess.PIPE, text=True, cwd=ROOT)
try:
    t0 = time.time()
    while not os.path.exists(HANDLE) and time.time() - t0 < 30 and srv.poll() is None:
        time.sleep(0.1)
    check("server publishes its handle", os.path.exists(HANDLE))
    r, ids, load = run("--attach")
    check(f"--attach single-stream ids == normal load (load {load} s)", ids == ref1 and "loading the weights" not in r.stderr)
    check("--attach does not upload (load < 0.25 s)", load is not None and load < 0.25)
    r, ids, _ = run("--attach", "--batch", "8")
    check("--attach --batch 8 ids == normal load", ids == ref8 and len(ids) == 8)
finally:
    srv.send_signal(signal.SIGTERM)
    srv.wait(timeout=30)
check("handle removed after SIGTERM", not os.path.exists(HANDLE))
print("resident test:", "PASS" if not fails else "FAIL")
sys.exit(fails != 0)
