"""Run the orchestrator step again and again, unattended, so that a Kaggle session that ends is
collected and replaced within minutes instead of at the author's next visit.

Started 2026-12-07 on the author's "complete this asap" (LOG D68). It only repeats the command
`python -I kaggle\\orchestrate.py`, which keeps to at most 4 of the account's 5 CPU sessions.

Stop it:  create the file kaggle\\STOP_LOOP (the loop ends within half a minute), or end the process.
It ends by itself when no kernel is running and no question is waiting.

Usage (from the code folder, started detached):  python -I kaggle\\orchestrate_loop.py [--every-min 20]
"""
import argparse
import datetime as dt
import os
import re
import subprocess
import sys
import time
from pathlib import Path

KDIR = Path(__file__).resolve().parent
STOP = KDIR / "STOP_LOOP"
PIDFILE = KDIR / "orchestrate_loop.pid"
SHOW = re.compile(r"^orchestrator step|^running|^ended|merge:|^started|not started|WARNING|^summary|another orchestrator")


def alive(pid):
    out = subprocess.run(["tasklist", "/FI", f"PID eq {pid}", "/NH"], capture_output=True, text=True).stdout
    return str(pid) in out and "python" in out.lower()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--every-min", type=float, default=20.0)
    a = ap.parse_args()
    if PIDFILE.exists():
        old = PIDFILE.read_text(encoding="utf-8").strip()
        if old.isdigit() and int(old) != os.getpid() and alive(int(old)):
            sys.exit(f"the loop is already running (process {old}); nothing started")
    PIDFILE.write_text(str(os.getpid()), encoding="utf-8")
    env = dict(os.environ, PYTHONIOENCODING="utf-8")
    print(f"{dt.datetime.now():%Y-%m-%d %H:%M} loop started, one step every {a.every_min:g} minutes", flush=True)
    try:
        while not STOP.exists():
            try:
                r = subprocess.run([sys.executable, "-I", str(KDIR / "orchestrate.py")], capture_output=True, text=True,
                                   encoding="utf-8", errors="replace", cwd=str(KDIR.parent), env=env, timeout=3600)
                lines = [line for line in (r.stdout or "").splitlines() if SHOW.search(line)]
                print("\n".join(lines), flush=True)
                if r.returncode:
                    print(f"STEP FAILED with code {r.returncode}: {(r.stderr or '').strip()[-400:]}", flush=True)
                elif any(re.match(r"summary: 0 kernels running, 0 questions inside running kernels, 0 waiting", line) for line in lines):
                    print(f"{dt.datetime.now():%Y-%m-%d %H:%M} nothing is running and nothing is waiting: loop ends", flush=True)
                    return
            except subprocess.TimeoutExpired:
                print(f"{dt.datetime.now():%Y-%m-%d %H:%M} a step took more than an hour and was stopped", flush=True)
            end = time.time() + a.every_min * 60
            while time.time() < end and not STOP.exists():
                time.sleep(20)
        print(f"{dt.datetime.now():%Y-%m-%d %H:%M} STOP_LOOP found: loop ends", flush=True)
    finally:
        PIDFILE.unlink(missing_ok=True)


if __name__ == "__main__":
    main()
