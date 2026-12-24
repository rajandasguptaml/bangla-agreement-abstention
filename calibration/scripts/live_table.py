"""Live results table for the paper's model runs. READ-ONLY for the project: it reads the run files,
the run manifest, the Kaggle state file and the API runners' logs. Every three minutes it also asks
Kaggle for the status of the kernels that are not collected yet (a status question only; it starts,
stops and downloads nothing), so that the page can show which kernel is running or still queued and
how much of its time limit is left. The only file it writes is its own note of when it first saw each
kernel running (runs\\_live_table_kernels.json).

The page shows clocks: time left is an ESTIMATE. For a Kaggle kernel it is the time to the kernel's
own time limit (an upper bound); for an API model it is the answers still planned divided by the
number of answers of the last 24 hours.

  python -I scripts\\live_table.py            serve http://127.0.0.1:4780 (the page refreshes itself)
  python -I scripts\\live_table.py --check    compare its numbers for complete runs with
                                             results\\stage6_scores.json and results\\stage7_language_gap.json

The numbers use the definitions of scripts\\score_runs.py (accuracy over all replies, parse failures
counted as wrong; confidence measures on replies with a valid option and a valid confidence), but
are computed here with the standard library only, without intervals or tests: those come from the
rescore chain. Numbers of tests that are not complete are provisional and must not be cited.

Answers given on Kaggle appear only after a kernel has ended and the orchestrator has collected it.
"""
import argparse
import datetime as dt
import json
import os
import re
import subprocess
import sys
import threading
import time
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
LETTERS = ("A", "B", "C", "D")
MODELS = [  # manifest model, name shown, where it runs, tag of its API runner log (None = not an API model)
    ("llama3.1:8b", "Llama 3.1 8B", "run on the laptop", None),
    ("gemma3:12b", "Gemma 3 12B", "run by us on Kaggle", None),
    ("gpt-oss:20b", "gpt-oss-20b (own run)", "run by us on Kaggle", None),
    ("openai/gpt-oss-20b", "gpt-oss-20b (API)", "Groq API, cross-check of the own run", "gpt-oss-20b"),
    ("qwen3.8:27b", "Qwen 3.8 27B (own run)", "run by us on Kaggle GPU", None),
    ("qwen/qwen3.8-27b", "Qwen 3.8 27B (API)", "Groq API", "qwen3.8-27b"),
    ("openai/gpt-oss-120b", "gpt-oss-120b", "Groq API", "gpt-oss-120b"),
]
SETS = {"banglamedqa": "BanglaMedQA", "paired_en": "Paired, English", "paired_bn": "Paired, Bangla"}
# Tests the current plan does not need (LOG D68); they are shown, but not counted in the totals.
NOT_PLANNED = {
    ("openai/gpt-oss-120b", "idk", "banglamedqa"), ("openai/gpt-oss-120b", "idk", "paired_en"),
    ("openai/gpt-oss-120b", "idk", "paired_bn"),
    ("qwen/qwen3.8-27b", "idk", "paired_en"), ("qwen/qwen3.8-27b", "idk", "paired_bn"),
    ("openai/gpt-oss-20b", "idk", "banglamedqa"), ("openai/gpt-oss-20b", "idk", "paired_en"),
    ("openai/gpt-oss-20b", "idk", "paired_bn"),
}

try:  # models whose every answer is taken from Kaggle GPU (kaggle\models.json, LOG D75)
    GPU_ONLY = {c["ollama"] for c in json.loads((ROOT / "kaggle" / "models.json").read_text(encoding="utf-8"))["models"].values()
                if c.get("primary_host") == "kaggle-gpu"}
except (OSError, ValueError, KeyError):
    GPU_ONLY = set()
LIVE_FILE = ROOT / "runs" / "_live_table_kernels.json"
CPU_LIMIT_H, LAST_KERNEL_H = 11.5, 11.3  # time limit of a CPU kernel; longest GPU kernel the campaign starts

_cache, _assigned, _limits, _live = {}, {}, {}, {}


def poll_kernels():
    """Background thread: the status Kaggle reports for each kernel not collected yet, asked every
    three minutes. Notes when a kernel was first seen running (a kernel never seen in the queue is
    taken to have started when it was pushed)."""
    try:
        _live.update(json.loads(LIVE_FILE.read_text(encoding="utf-8")))
    except (OSError, ValueError):
        pass
    flags = 0x08000000 if os.name == "nt" else 0  # no console window
    while True:
        try:
            state = json.loads((ROOT / "kaggle" / "orchestrator_state.json").read_text(encoding="utf-8"))
            for slug, k in state["kernels"].items():
                if k.get("collected"):
                    continue
                ref = json.loads((ROOT / "kaggle" / "kernels" / slug / "kernel-metadata.json").read_text(encoding="utf-8"))["id"]
                r = subprocess.run(["kaggle", "kernels", "status", ref], capture_output=True, text=True, timeout=90,
                                   encoding="utf-8", errors="replace", creationflags=flags)
                m = re.search(r"KernelWorkerStatus\.(\w+)", (r.stdout or "") + (r.stderr or ""))
                if not m:
                    continue
                st, e = m.group(1).lower(), _live.setdefault(slug, {})
                if st == "queued":
                    e["was_queued"] = True
                if st == "running" and "running_since" not in e:
                    e["running_since"] = time.time() if e.get("was_queued") else parse_local(k.get("pushed")) or time.time()
                e["status"], e["checked"] = st, time.time()
            for slug in [s for s in _live if state["kernels"].get(s, {}).get("collected", True)]:
                del _live[slug]
            LIVE_FILE.write_text(json.dumps(_live, indent=1), encoding="utf-8")
        except Exception:  # no connection, a file caught half-written: ask again at the next round
            pass
        time.sleep(180)


def parse_local(text):
    try:
        return dt.datetime.strptime(str(text), "%Y-%m-%d %H:%M").timestamp()
    except ValueError:
        return None


def read_run(path):
    """id -> (answer, gold, confidence, timestamp, host) for the first reply to each question; records
    of failed calls are left out. Cached until the file changes."""
    try:
        st = path.stat()
    except FileNotFoundError:
        return {}
    key = (st.st_size, st.st_mtime_ns)
    hit = _cache.get(path)
    if hit and hit[0] == key:
        return hit[1]
    recs = {}
    with open(path, encoding="utf-8") as f:
        for line in f:
            if not line.strip():
                continue
            try:
                r = json.loads(line)
            except json.JSONDecodeError:
                continue  # a line that is being written at this moment; read at the next refresh
            if r.get("error") or r["id"] in recs:
                continue
            recs[r["id"]] = (r.get("parsed_answer"), r.get("gold"), r.get("parsed_confidence"), r.get("timestamp"), r.get("host"))
    _cache[path] = (key, recs)
    return recs


def auroc(cal):
    pos = sum(1 for _, y in cal if y)
    neg = len(cal) - pos
    if not pos or not neg:
        return None
    order = sorted(range(len(cal)), key=lambda i: cal[i][0])
    ranks, i = [0.0] * len(cal), 0
    while i < len(order):
        j = i
        while j + 1 < len(order) and cal[order[j + 1]][0] == cal[order[i]][0]:
            j += 1
        for k in range(i, j + 1):
            ranks[order[k]] = (i + j) / 2 + 1  # average rank of a group of equal confidences
        i = j + 1
    s = sum(r for r, (_, y) in zip(ranks, cal) if y)
    return (s - pos * (pos + 1) / 2) / (pos * neg)


def score(recs, allow_idk):
    n = len(recs)
    if not n:
        return {"n": 0}
    correct = [1.0 if (a in LETTERS and a == g) else 0.0 for a, g, *_ in recs]
    cal = [(c / 100, y) for (a, _, c, *_), y in zip(recs, correct) if a in LETTERS and c is not None]
    out = {"n": n, "accuracy": 100 * sum(correct) / n, "parse_failures": sum(1 for r in recs if r[0] is None)}
    if cal:
        m = len(cal)
        mc, my = sum(c for c, _ in cal) / m, sum(y for _, y in cal) / m
        bins = {}
        for c, y in cal:
            s = bins.setdefault(min(int(c * 10), 9), [0, 0.0, 0.0])
            s[0], s[1], s[2] = s[0] + 1, s[1] + c, s[2] + y
        out.update(confidence=100 * mc, over=100 * (mc - my), auroc=auroc(cal),
                   ece=100 * sum(k / m * abs(sy / k - sc / k) for k, sc, sy in bins.values()))
    if allow_idk:
        out["abstained"] = 100 * sum(1 for r in recs if r[0] == "IDK") / n
    return out


def kaggle_state():
    """Kernels not yet collected, the questions they hold (stem -> ids) and the GPU hours."""
    p = ROOT / "kaggle" / "orchestrator_state.json"
    if not p.exists():
        return {"kernels": [], "held": {}, "held_gpu": {}, "gpu_used": 0, "gpu_approved": 0, "checked": None, "asked": None}
    state = json.loads(p.read_text(encoding="utf-8"))
    kernels, held, held_gpu = [], {}, {}
    for slug, k in state["kernels"].items():
        if k.get("collected"):
            continue
        if slug not in _assigned:
            rp = ROOT / "kaggle" / "kernels" / slug / "runner.py"
            tasks = {}
            if rp.exists():
                m = re.search(r'CONFIG = json\.loads\(r"""(.*?)"""\)', rp.read_text(encoding="utf-8"), flags=re.S)
                cfg = json.loads(m.group(1)) if m else {}
                for t in cfg.get("tasks") or [t for j in cfg.get("jobs", []) for t in j["tasks"]]:
                    tasks.setdefault(t["stem"], set()).update(t["ids"])
                _limits[slug] = cfg.get("deadline_h")
            _assigned[slug] = tasks
        gpu = k.get("accel") == "gpu"
        for stem, ids in _assigned[slug].items():
            held.setdefault(stem, set()).update(ids)
            if gpu:
                held_gpu.setdefault(stem, set()).update(ids)
        live = _live.get(slug, {})
        status = live.get("status") or (k.get("last_status") or "").lower()
        limit_h = k.get("deadline_h") or _limits.get(slug) or CPU_LIMIT_H
        since = live.get("running_since") or (parse_local(k.get("pushed")) if status == "running" else None)
        kernels.append({"slug": slug, "started": k.get("pushed"), "status": status, "gpu": gpu, "limit_h": limit_h,
                        "questions": sum(len(v) for v in _assigned[slug].values()),
                        "running_since": since if status == "running" else None,
                        "end_ts": since + limit_h * 3600 if status == "running" and since else None})
    gpu = sum(k.get("gpu_hours_used", k.get("deadline_h", 0)) for k in state["kernels"].values() if k.get("accel") == "gpu")
    asked = max((e.get("checked", 0) for e in _live.values()), default=0)
    return {"kernels": kernels, "held": held, "held_gpu": held_gpu, "gpu_used": round(gpu, 2),
            "gpu_approved": state.get("gpu_approved_h", 0),
            "checked": dt.datetime.fromtimestamp(p.stat().st_mtime).strftime("%d %b %H:%M"),
            "asked": dt.datetime.fromtimestamp(asked).strftime("%H:%M") if asked else None}


def api_runner(tag):
    """What the API runner of a model is doing, from its newest log (the log text itself is not shown)."""
    logs = sorted((p for p in (ROOT / "runs").glob(f"_resume_api__{tag}.*.log")), key=lambda p: p.stat().st_mtime)
    if not logs:
        return {"state": "not started", "fresh": False, "last": None}
    p = logs[-1]
    age = time.time() - p.stat().st_mtime
    tail = p.read_text(encoding="utf-8", errors="replace")[-600:].strip().splitlines()
    line = tail[-1] if tail else ""
    if age > 20 * 60:
        state = "not running"
    elif "daily allowance used up" in line:
        state = "waiting for the daily token allowance"
    elif "no connection" in line:
        state = "no internet connection"
    else:
        state = "answering"
    return {"state": state, "fresh": age <= 20 * 60, "last": dt.datetime.fromtimestamp(p.stat().st_mtime).strftime("%d %b %H:%M")}


def local_time(ts):
    try:
        return dt.datetime.fromisoformat(str(ts).replace("Z", "+00:00")).astimezone().strftime("%d %b %H:%M")
    except (TypeError, ValueError):
        return None


def snapshot():
    man = json.loads((ROOT / "run_manifest.json").read_text(encoding="utf-8"))
    sets = json.loads((ROOT / man["sets_file"]).read_text(encoding="utf-8"))
    runs = [r for r in man["runs"] if r["stage"] == "full"]
    kg = kaggle_state()
    now = time.time()
    day_ago = (dt.datetime.now(dt.timezone.utc) - dt.timedelta(hours=24)).isoformat(timespec="seconds")
    models, gaps, done_all, total_all, tests_done, tests_all = [], [], 0, 0, 0, 0
    parts, need_kernel = [], 0  # the clocks: one entry per place where answers are still being made
    for model, name, where, tag in MODELS:
        mine = [r for r in runs if r["model"] == model]
        runner = api_runner(tag) if tag else None
        rows, by_key, current_given = [], {}, False
        api_left = api_day = 0
        for r in mine:
            _, ds, prompt, _ = r["name"].split(":")
            kind = "idk" if prompt.startswith("idk") else "forced"
            ids = sets[r["set"]]
            got = read_run(ROOT / r["out"])
            recs = [got[i] for i in ids if i in got]
            by_key[(ds, kind)] = ({i: got[i] for i in ids if i in got}, len(ids))
            s = score(recs, kind == "idk")
            stem = Path(r["out"]).stem
            held = len([i for i in kg["held"].get(stem, ()) if i not in got])
            planned = (model, kind, ds) not in NOT_PLANNED
            if s["n"] == len(ids):
                status = "complete"
            elif held:
                status = "running"
            elif runner and runner["fresh"] and not current_given:
                status, current_given = "running", True  # the API runner works through its runs in this order
            else:
                status = "waiting"
            if s["n"] < len(ids) and not planned and status != "running":
                status = "not planned"
            times = [r[3] for r in recs if r[3]]
            row = {"set": SETS[ds], "prompt": "\"I don't know\" allowed" if kind == "idk" else "Forced answer",
                   "kind": kind, "total": len(ids), "held": held, "status": status, "planned": planned,
                   "last": local_time(max(times)) if times else None, **s}
            if model in GPU_ONLY:
                # every answer of this model is to come from Kaggle GPU: answers from CPU are asked again
                in_gpu = kg["held_gpu"].get(stem, ())
                row["on_gpu"] = sum(1 for r in recs if r[4] == "kaggle-gpu")
                row["repeat"] = s["n"] - row["on_gpu"]
                need_kernel += sum(1 for i in ids if not (i in got and got[i][4] == "kaggle-gpu") and i not in in_gpu)
            elif not tag and "Kaggle" in where:
                need_kernel += len(ids) - s["n"] - held
            rows.append(row)
            if planned:
                done_all, total_all = done_all + s["n"], total_all + len(ids)
                tests_done, tests_all = tests_done + (s["n"] == len(ids)), tests_all + 1
                if tag:
                    api_left += len(ids) - s["n"]
            if tag:
                api_day += sum(1 for t in times if t >= day_ago)
        rows.sort(key=lambda x: (x["kind"] != "forced", list(SETS.values()).index(x["set"])))
        models.append({"name": name, "where": where, "runner": runner, "rows": rows})
        if tag and api_left:
            parts.append({"name": name, "where": "Groq API, free daily allowance", "left": api_left, "day": api_day,
                          "secs": api_left / api_day * 86400 if api_day else None, "kind": "pace",
                          "state": runner["state"] if runner else None})
        # Bangla against English on the same questions, forced-answer prompt
        if ("paired_en", "forced") in by_key and ("paired_bn", "forced") in by_key:
            (en, total), (bn, _) = by_key[("paired_en", "forced")], by_key[("paired_bn", "forced")]
            common = [i for i in en if i in bn]
            g = {"name": name, "n": len(common), "total": total, "complete": len(common) == total}
            if common:
                ok = lambda r: 1.0 if (r[0] in LETTERS and r[0] == r[1]) else 0.0
                g["acc_en"] = 100 * sum(ok(en[i]) for i in common) / len(common)
                g["acc_bn"] = 100 * sum(ok(bn[i]) for i in common) / len(common)
                both = [i for i in common if en[i][0] in LETTERS and bn[i][0] in LETTERS
                        and en[i][2] is not None and bn[i][2] is not None]
                if both:
                    g["conf_en"] = sum(en[i][2] for i in both) / len(both)
                    g["conf_bn"] = sum(bn[i][2] for i in both) / len(both)
            gaps.append(g)
    # Kaggle clocks. A running kernel ends at its time limit at the latest. A queued GPU kernel is taken to
    # start when a running one ends (three kernels pushed beside a running one all waited on 2026-12-08);
    # questions that are in no GPU kernel yet need one more kernel after that.
    live = [k for k in kg["kernels"] if k["status"] in ("running", "queued", "no_answer", "")]
    cpu = [max(0.0, (k["end_ts"] or now + k["limit_h"] * 3600) - now) for k in live if not k["gpu"]]
    if cpu:
        parts.insert(0, {"name": "Kaggle CPU kernels", "where": f"{len(cpu)} running, each stops at its time limit",
                         "left": sum(k["questions"] for k in live if not k["gpu"]), "secs": max(cpu), "kind": "limit"})
    ends = sorted(max(0.0, k["end_ts"] - now) for k in live if k["gpu"] and k["end_ts"])
    waiting = [k for k in live if k["gpu"] and not k["end_ts"]]
    for k in waiting:
        ends.append((ends.pop(0) if ends else 0.0) + k["limit_h"] * 3600)
        ends.sort()
    gpu_left_h = max(0.0, kg["gpu_approved"] - kg["gpu_used"])
    note = None
    if need_kernel:
        last_h = min(LAST_KERNEL_H, gpu_left_h)
        if last_h >= 0.5:
            ends.append((ends.pop(0) if ends else 0.0) + last_h * 3600)
            ends.sort()
            note = f"{need_kernel:,} questions are in no GPU kernel yet; one more kernel of up to {last_h:.1f} h is counted for them"
        else:
            note = f"{need_kernel:,} questions are in no GPU kernel and the approved GPU hours are used up"
    if ends:
        n_gpu = sum(1 for k in live if k["gpu"])
        parts.insert(0, {"name": "Kaggle GPU kernels", "kind": "limit", "secs": max(ends), "note": note,
                         "where": f"{n_gpu - len(waiting)} running, {len(waiting)} waiting in Kaggle's queue",
                         "left": sum(k["questions"] for k in live if k["gpu"]) + need_kernel})
    known = [p for p in parts if p["secs"] is not None]
    last = max(known, key=lambda p: p["secs"]) if known else None
    return {"generated": dt.datetime.now().strftime("%d %b %Y, %H:%M:%S"), "now": now, "models": models, "gaps": gaps,
            "totals": {"answers": done_all, "answers_planned": total_all, "tests_complete": tests_done, "tests": tests_all},
            "clock": {"parts": parts, "secs": last["secs"] if last else None, "by": last["name"] if last else None,
                      "unknown": [p["name"] for p in parts if p["secs"] is None]},
            "kaggle": {k: v for k, v in kg.items() if k not in ("held", "held_gpu")}}


def page():
    """The page, read from live_table_page.html beside this script at every request."""
    return Path(__file__).with_name("live_table_page.html").read_bytes()


class Handler(BaseHTTPRequestHandler):
    def do_GET(self):
        path = self.path.split("?")[0]
        if path in ("/", "/index.html"):
            body, kind = page(), "text/html; charset=utf-8"
        elif path == "/data.json":
            try:
                body, kind = json.dumps(snapshot()).encode("utf-8"), "application/json"
            except Exception as e:  # a file caught half-written: the page keeps its last numbers and asks again
                self.send_error(503, f"{type(e).__name__}: {e}")
                return
        else:
            self.send_error(404)
            return
        self.send_response(200)
        self.send_header("Content-Type", kind)
        self.send_header("Content-Length", str(len(body)))
        self.send_header("Cache-Control", "no-store")
        self.end_headers()
        self.wfile.write(body)

    def log_message(self, *args):
        pass


def check():
    """Complete runs: this program's numbers against the result files of the rescore chain."""
    snap = snapshot()
    s6 = json.loads((ROOT / "results" / "stage6_scores.json").read_text(encoding="utf-8"))
    s7 = json.loads((ROOT / "results" / "stage7_language_gap.json").read_text(encoding="utf-8"))
    names = {name: model for model, name, _, _ in MODELS}
    back = {v: k for k, v in SETS.items()}
    bad = n = 0
    for m in snap["models"]:
        for r in m["rows"]:
            ref = next((v for v in s6.values() if v["model"] == names[m["name"]] and v["dataset"] == back[r["set"]]
                        and v["allow_idk"] == (r["kind"] == "idk")), None)
            if not ref or not ref["complete"] or r["n"] != r["total"]:
                continue
            pairs = [("accuracy", "accuracy_pct", .011), ("confidence", "mean_confidence_pct", .011), ("ece", "ece_pct", .011),
                     ("over", "overconfidence_pts", .011), ("auroc", "auroc", .00011), ("abstained", "abstention_rate_pct", .011),
                     ("parse_failures", "parse_failures", 0)]
            for mine, theirs, tol in pairs:
                a, b = r.get(mine), ref.get(theirs)
                n += 1
                if (a is None) != (b is None) or (a is not None and abs(a - b) > tol):
                    bad += 1
                    print(f"DIFFERENT {m['name']} | {r['set']} | {r['prompt']} | {mine}: here {a}, result file {b}")
    for g in snap["gaps"]:
        ref = next((v for v in s7.values() if isinstance(v, dict) and v.get("model") == names[g["name"]]), None)
        if not ref or not g["complete"]:
            continue
        for mine, theirs in ((g["acc_bn"] - g["acc_en"], ref["accuracy"]["diff_bn_minus_en_pts"]),
                             (g["conf_bn"] - g["conf_en"], ref["mean_confidence"]["diff_bn_minus_en"])):
            n += 1
            if abs(mine - theirs) > .011:
                bad += 1
                print(f"DIFFERENT language gap {g['name']}: here {mine:.2f}, result file {theirs}")
    print(f"{n} numbers of complete tests compared with the result files; {bad} differ")
    return bad


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--port", type=int, default=4780)
    ap.add_argument("--check", action="store_true")
    a = ap.parse_args()
    if a.check:
        sys.exit(1 if check() else 0)
    try:
        server = ThreadingHTTPServer(("127.0.0.1", a.port), Handler)  # this computer only
    except OSError as e:
        sys.exit(f"port {a.port} is in use (is the table already running?): {e}")
    pid = ROOT / "live_table.pid"
    pid.write_text(str(os.getpid()), encoding="utf-8")
    threading.Thread(target=poll_kernels, daemon=True).start()  # Kaggle status of the open kernels, every 3 minutes
    print(f"{dt.datetime.now():%Y-%m-%d %H:%M} live table at http://127.0.0.1:{a.port}  (process {os.getpid()})", flush=True)
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        pass
    finally:
        pid.unlink(missing_ok=True)
