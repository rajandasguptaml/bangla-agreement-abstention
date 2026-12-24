"""Continue every unfinished run in run_manifest.json. Safe to start at any time,
any number of times: each run skips the questions already answered.

  python -I scripts/resume_runs.py --list            show progress, make no calls
  python -I scripts/resume_runs.py                   continue all runnable runs
  python -I scripts/resume_runs.py --stage pilot     only one stage (stage3 | pilot | full)
  python -I scripts/resume_runs.py --local-only      skip API runs

Rules enforced here:
  - an API run starts only if its manifest entry has "approved": true AND its key variable is set
  - only one copy of this script runs at a time (lock file with the process id)
  - the PC is asked not to idle-sleep while runs are in progress (released on exit)
  - the local Ollama server is started if it is not running
"""
import argparse
import ctypes
import datetime as dt
import io
import json
import os
import subprocess
import sys
import time
from pathlib import Path

import requests

sys.stdout = io.TextIOWrapper(sys.stdout.buffer, encoding="utf-8", line_buffering=True)
ROOT = Path(__file__).resolve().parents[1]
MANIFEST = ROOT / "run_manifest.json"
LOCK = ROOT / "runs" / "_resume.lock"          # local runs
LOCK_API = ROOT / "runs" / "_resume_api.lock"  # API runs
STATUS = ROOT / "runs" / "_status.json"
OLLAMA = "http://127.0.0.1:11434"


def read_jsonl(p):
    return [json.loads(l) for l in Path(p).read_text(encoding="utf-8").splitlines() if l.strip()]


def progress(run, sets):
    ids = [r["id"] for r in read_jsonl(ROOT / run["items"])]
    if run.get("set"):
        keep = set(sets[run["set"]])
        ids = [i for i in ids if i in keep]
    out = ROOT / run["out"]
    done, failed = set(), set()
    if out.exists():
        for rec in read_jsonl(out):
            (failed if rec.get("error") else done).add(rec["id"])
    done &= set(ids)
    return {"items": len(ids), "done": len(done), "remaining": len(ids) - len(done),
            "failed_calls_pending_retry": len((failed - done) & set(ids))}


def blocked_reason(run):
    if run.get("external"):  # made on another machine (kaggle/models_kaggle.py); never run from here
        return f"runs on {run['external']}, not on this laptop"
    if run["provider"] == "ollama":
        return None
    if not run.get("approved"):
        return "not approved by the author yet"
    if not os.environ.get(run.get("key_env", "")):
        return f"environment variable {run.get('key_env')} is not set"
    return None


def pid_alive(pid):
    h = ctypes.windll.kernel32.OpenProcess(0x1000, False, int(pid))
    if not h:
        return False
    code = ctypes.c_ulong()
    ctypes.windll.kernel32.GetExitCodeProcess(h, ctypes.byref(code))
    ctypes.windll.kernel32.CloseHandle(h)
    return code.value == 259


def ensure_ollama():
    try:
        requests.get(OLLAMA + "/api/version", timeout=3)
        return
    except requests.RequestException:
        pass
    exe = Path(os.environ.get("LOCALAPPDATA", "")) / "Programs" / "Ollama" / "ollama.exe"
    print("starting the Ollama server ...")
    subprocess.Popen([str(exe), "serve"], stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL,
                     creationflags=0x00000008 | 0x08000000)  # detached, no window
    for _ in range(30):
        time.sleep(1)
        try:
            requests.get(OLLAMA + "/api/version", timeout=3)
            return
        except requests.RequestException:
            continue
    sys.exit("the Ollama server did not start")


def write_status(table):
    STATUS.write_text(json.dumps({"updated": dt.datetime.now().isoformat(timespec="seconds"), "runs": table}, indent=1),
                      encoding="utf-8")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--list", action="store_true")
    ap.add_argument("--stage", nargs="+", choices=["stage3", "pilot", "full"])
    ap.add_argument("--local-only", action="store_true")
    ap.add_argument("--api-only", action="store_true",
                    help="skip local runs; may run at the same time as a --local-only copy")
    ap.add_argument("--only", default=None,
                    help="with --api-only: one model tag, e.g. gpt-oss-120b. Each model has its own quota at "
                         "the provider, so one copy per model may run side by side")
    ap.add_argument("--skip", nargs="+", default=[],
                    help="leave out runs whose name contains one of these texts, e.g. paired_bn:idk_bn_v1:llama "
                         "(used while another machine is doing that run)")
    a = ap.parse_args()
    if a.local_only and a.api_only:
        sys.exit("choose one of --local-only and --api-only")
    if a.only and not a.api_only:
        sys.exit("--only needs --api-only")

    man = json.loads(MANIFEST.read_text(encoding="utf-8"))
    sets = json.loads((ROOT / man["sets_file"]).read_text(encoding="utf-8"))
    runs = [r for r in man["runs"] if (not a.stage or r["stage"] in a.stage)
            and not (a.local_only and r["provider"] != "ollama")
            and not (a.api_only and r["provider"] == "ollama")
            and not (a.only and r["name"].split(":")[-1] != a.only)
            and not any(s in r["name"] for s in a.skip)]
    if a.stage:  # stages run in the order given on the command line
        runs.sort(key=lambda r: a.stage.index(r["stage"]))

    table = []
    for r in runs:
        p = progress(r, sets)
        table.append({"name": r["name"], **p, "blocked": blocked_reason(r)})
    if a.list:
        print(f"{'run':62} {'done':>11}  status")
        for t in table:
            st = "complete" if t["remaining"] == 0 else (f"BLOCKED: {t['blocked']}" if t["blocked"] else "ready")
            print(f"{t['name']:62} {t['done']:>5}/{t['items']:<5}  {st}")
        # a pilot and its full run share one output file, so count distinct (file, question) pairs
        need = {"ollama": set(), "api": set(), "external": set()}
        for r in runs:
            ids = [x["id"] for x in read_jsonl(ROOT / r["items"])]
            keep = set(sets[r["set"]])
            out = ROOT / r["out"]
            done = {x["id"] for x in read_jsonl(out) if not x.get("error")} if out.exists() else set()
            kind = "external" if r.get("external") else ("ollama" if r["provider"] == "ollama" else "api")
            need[kind] |= {(r["out"], i) for i in ids if i in keep and i not in done}
        print(f"\ndistinct calls remaining: local {len(need['ollama'])} | API {len(need['api'])} | "
              f"on Kaggle (open models) {len(need['external'])}")
        return

    (ROOT / "runs").mkdir(exist_ok=True)
    # One lock for local runs and one for API runs: a local copy and an API copy may run side by
    # side (they never write the same file); two copies of the same kind may not.
    # API copies: one for all models (_resume_api.lock) or one per model (_resume_api__<tag>.lock).
    api_lock = LOCK_API.with_name(f"_resume_api__{a.only}.lock") if a.only else LOCK_API
    locks = [l for l, on in ((LOCK, not a.api_only), (api_lock, not a.local_only)) if on]
    conflicts = list(locks)
    if not a.local_only:  # an all-models copy conflicts with every per-model copy, and the reverse
        conflicts += [LOCK_API] if a.only else list(LOCK_API.parent.glob("_resume_api__*.lock"))
    for l in conflicts:
        if l.exists():
            old = l.read_text().strip()
            if old.isdigit() and pid_alive(old):
                sys.exit(f"another resume_runs.py is already running these runs (pid {old}, {l.name}); "
                         "not starting a second one")
    for l in locks:
        l.write_text(str(os.getpid()))
    ctypes.windll.kernel32.SetThreadExecutionState(0x80000001)  # no idle sleep while running
    try:
        for attempt in (1, 2):  # second pass retries calls that failed in the first
            for r in runs:
                p = progress(r, sets)
                why = blocked_reason(r)
                if p["remaining"] == 0:
                    continue
                if why:
                    print(f"SKIP {r['name']}: {why}")
                    continue
                if r["provider"] == "ollama":
                    ensure_ollama()
                d = man["defaults"]
                cmd = [sys.executable, "-I", str(ROOT / "scripts" / "run_model.py"),
                       "--provider", r["provider"], "--model", r["model"], "--items", str(ROOT / r["items"]),
                       "--sets", str(ROOT / man["sets_file"]), "--set", r["set"],
                       "--prompt", str(ROOT / r["prompt"]), "--language", r["language"], "--out", str(ROOT / r["out"]),
                       "--max-tokens", str(r["max_tokens"]), "--temperature", str(d["temperature"]),
                       "--seed", str(d["seed"]), "--num-ctx", str(d["num_ctx"])]
                if r.get("num_gpu") is not None:
                    cmd += ["--num-gpu", str(r["num_gpu"])]
                if r["provider"] != "ollama":
                    cmd += ["--base-url", r["base_url"], "--key-env", r["key_env"]]
                print(f"\n=== {r['name']} (pass {attempt}): {p['remaining']} calls ===")
                subprocess.run(cmd)
                if not a.api_only:  # the API-only copy leaves the status file to the other copy
                    write_status([{"name": x["name"], **progress(x, sets), "blocked": blocked_reason(x)} for x in runs])
        left = [(x["name"], progress(x, sets)["remaining"]) for x in runs]
        print("\nfinished this pass. Unfinished:", [(n, k) for n, k in left if k] or "nothing")
    finally:
        ctypes.windll.kernel32.SetThreadExecutionState(0x80000000)
        for l in locks:
            l.unlink(missing_ok=True)


if __name__ == "__main__":
    main()
