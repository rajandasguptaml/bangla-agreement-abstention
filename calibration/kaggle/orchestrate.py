"""One step of the Kaggle campaign: collect finished kernels, merge their answers, start new ones.

Safe to run at any time and as often as wanted; each run does only what is possible right now.

  1. Ask Kaggle for the status of every kernel this project started (state file below).
  2. Download the output of kernels that have ended and merge the answers into runs/.
  3. Work out which questions are still unanswered and not held by a running kernel.
  4. While CPU sessions are free, build and push a kernel for the highest-priority work, sized to
     finish in about --budget-h hours (Kaggle stops a session at 12 hours).

Priority of CPU work (each model's runs in the order given):
  Llama 3.1 8B token-probability leftovers, then the forced-answer runs of Gemma 3 12B and
  gpt-oss-20b, then their abstention runs on BanglaMedQA, then their abstention runs on the
  paired sets. Qwen 3.8 27B is too slow on Kaggle's CPU and waits
  for GPU hours (start it by hand with models_kaggle.py when the weekly GPU quota is back),
  unless --include-qwen is given.

GPU (since 2026-12-08, LOG D72): the author allowed a fixed number of Kaggle GPU hours. A GPU kernel
is started only when --gpu-kernels N is given, takes the same queue in the same order, is sized from
the seconds per question measured on GPU (kaggle/gpu_check.py must have run first), and is refused
when the hours already used plus its time limit would pass the approved hours kept in the state file
(--gpu-approved-h sets them). A GPU kernel that has ended is charged its real run time, read from its
log; a running one is charged its full time limit. GPU kernels do not count as CPU sessions.

State: kaggle/orchestrator_state.json (which kernels were started, which are collected).
Usage (from the code folder):  python -I kaggle\\orchestrate.py [--dry-run] [--max-sessions 4] [--budget-h 10]
                                 [--gpu-kernels N --gpu-budget-h H] [--register-gpu SLUG:LIMIT_H ...]
"""
import argparse
import datetime as dt
import json
import re
import statistics
import subprocess
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import models_kaggle as MK  # noqa: E402
from build_kaggle import CODE, DATASET_SLUG, KDIR, OLLAMA_VERSION, OWNER, build_dataset, read_jsonl  # noqa: E402

STATE = KDIR / "orchestrator_state.json"
SETS = json.loads((CODE / "data/processed/analysis_sets.json").read_text(encoding="utf-8"))
LLAMA_DIGEST = "46e0c10c039e"
# Seconds per question on a Kaggle CPU session, measured 2026-11-30 and 2026-12-01 (LOG F18, F27);
# replaced by the median of this run's own Kaggle CPU records once there are at least 10.
DEFAULT_SECS = {
    ("llama-tokprob", "paired_en"): 50, ("llama-tokprob", "banglamedqa"): 110, ("llama-tokprob", "paired_bn"): 175,
    ("gemma3-12b", "banglamedqa"): 50, ("gemma3-12b", "paired_en"): 78, ("gemma3-12b", "paired_bn"): 86,
    ("gpt-oss-20b-local", "banglamedqa"): 64, ("gpt-oss-20b-local", "paired_en"): 118, ("gpt-oss-20b-local", "paired_bn"): 175,
    ("qwen3.8-27b-local", "banglamedqa"): 165, ("qwen3.8-27b-local", "paired_en"): 170, ("qwen3.8-27b-local", "paired_bn"): 290,
}


def work_units(include_qwen):
    """Ordered list of work units: one per (model, run)."""
    units = []
    llama_args = ["--max-tokens", "64", "--num-ctx", "4096", "--logprobs", "--timeout", "2400"]
    for ds, items, prompt, lang, set_name in [
            ("paired_en", "items_paired_en.jsonl", "conf_en_v1.json", "en", "paired_bn_en"),
            ("banglamedqa", "items_banglamedqa.jsonl", "conf_bn_v1.json", "bn", "banglamedqa_main"),
            ("paired_bn", "items_paired_bn.jsonl", "conf_bn_v1.json", "bn", "paired_bn_en")]:
        units.append({"group": "llama-tokprob", "model": "llama3.1:8b", "expect_digest": LLAMA_DIGEST, "dataset": ds,
                      "stem": f"tokprob__{ds}__{prompt[:-5]}__llama3.1-8b", "items": items, "prompt": prompt,
                      "language": lang, "set": set_name, "args": llama_args})
    # Since 2026-12-07 (LOG D68): the abstention runs on BanglaMedQA go before the abstention runs on
    # the paired sets, so that everything the paper cannot do without is finished first.
    order = [("gemma3-12b", "conf_", ""), ("gpt-oss-20b-local", "conf_", ""),
             ("gemma3-12b", "idk_", "banglamedqa"), ("gpt-oss-20b-local", "idk_", "banglamedqa"),
             ("gemma3-12b", "idk_", "paired"), ("gpt-oss-20b-local", "idk_", "paired")]
    if include_qwen:
        order += [("qwen3.8-27b-local", "conf_", ""), ("qwen3.8-27b-local", "idk_", "")]
    for tag, kind, only in order:
        cfg = MK.REG[tag]
        for ds, items, prompt, lang, set_name, _ in MK.CONDITIONS:
            if prompt.startswith(kind) and ds.startswith(only):
                units.append({"group": tag, "model": cfg["ollama"], "expect_digest": None, "dataset": ds,
                              "stem": MK.stem_of(ds, prompt, tag), "items": items, "prompt": prompt, "language": lang,
                              "set": set_name, "args": MK.task_args(cfg, 2400)})
    return units


def kaggle(*args):
    r = subprocess.run(["kaggle", *args], capture_output=True, text=True, encoding="utf-8", errors="replace")
    return (r.stdout or "") + (r.stderr or "")


_MINE = None


def my_kernels():
    """Slugs of the kernels Kaggle lists for this account (asked once per step)."""
    global _MINE
    if _MINE is None:
        out = kaggle("kernels", "list", "--mine", "--page-size", "100", "--csv")
        _MINE = set(re.findall(rf"{OWNER}/([a-z0-9\-]+)", out))
    return _MINE


def status_of(slug):
    """RUNNING, QUEUED, COMPLETE, ERROR, ... ; UNKNOWN = the kernel no longer exists (deleted);
    NO_ANSWER = Kaggle gave no status although the kernel is still listed (treated as running)."""
    out = kaggle("kernels", "status", f"{OWNER}/{slug}")
    m = re.search(r"KernelWorkerStatus\.(\w+)", out)
    if m:
        return m.group(1)
    mine = my_kernels()
    # a deleted kernel answers "Cannot access kernel ... denied"; trust that only if it is also not listed
    return "UNKNOWN" if mine and slug not in mine else "NO_ANSWER"


def assigned(slug):
    """stem -> ids a kernel was given, read from its generated runner.py."""
    p = KDIR / "kernels" / slug / "runner.py"
    if not p.exists():
        return {}
    m = re.search(r'CONFIG = json\.loads\(r"""(.*?)"""\)', p.read_text(encoding="utf-8"), flags=re.S)
    cfg = json.loads(m.group(1))
    tasks = cfg["tasks"] if "tasks" in cfg else [t for j in cfg["jobs"] for t in j["tasks"]]
    out = {}
    for t in tasks:  # a run can appear twice in one kernel (new questions first, repeats on GPU later)
        out.setdefault(t["stem"], set()).update(t["ids"])
    return out


def ok_records(stem):
    p = CODE / "runs" / f"{stem}.jsonl"
    return [r for r in read_jsonl(p) if not r.get("error")] if p.exists() else []


GPU_START_H = 0.3  # installing Ollama and downloading one model, plus a margin, per GPU kernel
GPU_NEXT_MODEL_H = 0.1  # downloading and loading each further model in the same kernel
# Models whose every answer is taken from Kaggle GPU (models.json: primary_host; LOG D75). They get no CPU
# kernels any more, and answers they already have from Kaggle CPU are asked again on GPU.
GPU_PRIMARY = {t for t, c in MK.REG.items() if c.get("primary_host") == "kaggle-gpu"}


def gpu_output_ids(stem):
    """Ids with a good Kaggle GPU answer among the downloaded kernel outputs."""
    out = KDIR / "outputs"
    return {r["id"] for p in (out.rglob(f"{stem}.kagglegpu.jsonl") if out.exists() else [])
            for r in read_jsonl(p) if not r.get("error")}


def set_gpu_secs(units, assume=None):
    """u["gpu_secs"]: mean seconds per question on Kaggle GPU, from the GPU answers downloaded so far
    (kaggle/outputs/**/<stem>.kagglegpu.jsonl). A run without its own measurement takes the slowest
    measured run of the same model and question set, then of the same model; None = nothing measured."""
    out = KDIR / "outputs"
    by_stem, by_gd, by_g = {}, {}, {}
    for u in units:
        lat = []
        for p in (out.rglob(f"{u['stem']}.kagglegpu.jsonl") if out.exists() else []):
            # without the first reply of a file: it can include loading the model (about 2 minutes on
            # 2026-12-08), which GPU_START_H already covers
            lat += [r["latency_s"] for r in read_jsonl(p) if not r.get("error")][1:]
        if len(lat) >= 5:
            m = statistics.fmean(lat) * 1.1
            by_stem[u["stem"]] = m
            by_gd.setdefault((u["group"], u["dataset"]), []).append(m)
            by_g.setdefault(u["group"], []).append(m)
    for u in units:
        u["gpu_secs"] = (by_stem.get(u["stem"]) or max(by_gd.get((u["group"], u["dataset"]), [0]))
                         or max(by_g.get(u["group"], [0])) or (assume or {}).get(u["group"]))
        u["gpu_assumed"] = u["group"] not in by_g and bool(u["gpu_secs"])


def gpu_hours(state):
    """Hours charged to the approved GPU hours: real run time of ended kernels, time limit of the others."""
    return sum(k.get("gpu_hours_used", k.get("deadline_h", 0)) for k in state["kernels"].values() if k.get("accel") == "gpu")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--dry-run", action="store_true", help="report and plan only; push nothing")
    ap.add_argument("--max-sessions", type=int, default=4)  # one of the account's 5 CPU sessions is left for other work
    ap.add_argument("--budget-h", type=float, default=10.0)
    ap.add_argument("--include-qwen", action="store_true")
    ap.add_argument("--register", nargs="+", default=[], help="add kernels started by hand to the state file")
    ap.add_argument("--register-gpu", nargs="+", default=[], metavar="SLUG:LIMIT_H",
                    help="add GPU kernels started by hand, with their time limit in hours")
    ap.add_argument("--gpu-kernels", type=int, default=0, help="start up to this many GPU kernels in this step")
    ap.add_argument("--gpu-budget-h", type=float, default=6.0, help="hours of questions given to one GPU kernel")
    ap.add_argument("--gpu-approved-h", type=float, help="GPU hours the author has allowed (kept in the state file)")
    ap.add_argument("--gpu-groups", nargs="+", help="only these models on GPU, e.g. gemma3-12b gpt-oss-20b-local")
    ap.add_argument("--gpu-assume-secs", nargs="+", default=[], metavar="MODEL=SECONDS",
                    help="seconds per question to plan with for a model that has no GPU answers yet")
    ap.add_argument("--gpu-no-redo", action="store_true",
                    help="GPU kernels of this step take new questions only, no repeats of CPU answers")
    a = ap.parse_args()
    state = json.loads(STATE.read_text(encoding="utf-8")) if STATE.exists() else {"kernels": {}, "counter": 0}
    if a.include_qwen:  # stays on for later steps
        state["include_qwen"] = True
    a.include_qwen = bool(state.get("include_qwen"))
    for slug in a.register:
        state["kernels"].setdefault(slug, {"pushed": "by hand", "collected": False})
    now = dt.datetime.now().strftime("%Y-%m-%d %H:%M")
    for item in a.register_gpu:
        slug, limit = item.rsplit(":", 1)
        state["kernels"].setdefault(slug, {"pushed": now, "collected": False, "accel": "gpu", "deadline_h": float(limit)})
    if a.gpu_approved_h is not None:
        state["gpu_approved_h"] = a.gpu_approved_h
    print(f"orchestrator step {now}")

    # 1-2. status, collect
    running, collected_now, pending = [], [], []
    for slug, k in state["kernels"].items():
        if k.get("collected"):
            continue
        st = status_of(slug)
        k["last_status"] = st
        if st in ("RUNNING", "QUEUED", "NO_ANSWER"):
            running.append(slug)
            continue
        if st != "UNKNOWN" and not a.dry_run:
            dest = KDIR / "outputs" / slug
            dest.mkdir(parents=True, exist_ok=True)
            kaggle("kernels", "output", f"{OWNER}/{slug}", "-p", str(dest))
            k["files"] = sorted(p.name for p in dest.glob("*.jsonl"))
            if not k["files"] and k.get("download_tries", 0) < 3:
                # Nothing arrived (connection lost during the download?). Keep the kernel's questions
                # reserved and try again at the next step, so its answers are not thrown away.
                k["download_tries"] = k.get("download_tries", 0) + 1
                pending.append(slug)
                print(f"  WARNING {slug} ({st}): no answer files downloaded (try {k['download_tries']} of 3); "
                      "trying again at the next step")
                continue
        if not a.dry_run:
            k["collected"], k["ended_seen"] = True, now
            if k.get("accel") == "gpu":
                # charge the real run time: the runner's last line is "total <seconds> s"
                logs = "".join(p.read_text(encoding="utf-8", errors="replace") for p in (KDIR / "outputs" / slug).glob("*.log"))
                m = re.findall(r"total (\d+) s", logs)
                if m:
                    k["gpu_hours_used"] = round(int(m[-1]) / 3600 + 0.05, 2)
                elif st == "UNKNOWN":
                    # deleted before it was collected: done by hand only for a kernel that never left
                    # Kaggle's queue (LOG D74, D75), so no GPU time is charged
                    k["gpu_hours_used"] = 0
        collected_now.append(f"{slug} ({st})")
    print("running:", ", ".join(running) or "none")
    print("ended since last step:", ", ".join(collected_now) or "none")
    if collected_now and not a.dry_run:
        for script, extra in (("merge_kaggle.py", []), ("models_kaggle.py", ["merge"])):
            r = subprocess.run([sys.executable, "-I", str(KDIR / script), *extra], capture_output=True, text=True,
                               encoding="utf-8", errors="replace")
            for line in (r.stdout or "").splitlines():
                if re.search(r"appended|to append [1-9]|recorded|: replaced", line):
                    print("  merge:", line.strip()[:200])
            if r.returncode:
                print(f"  WARNING {script} ended with code {r.returncode}: {(r.stderr or '').strip()[-300:]}")

    # 3. what is left
    held, held_gpu = {}, {}
    for slug in running + pending:
        for stem, ids in assigned(slug).items():
            held.setdefault(stem, set()).update(ids)
            if state["kernels"][slug].get("accel") == "gpu":
                held_gpu.setdefault(stem, set()).update(ids)
    units = work_units(a.include_qwen)
    dataset_dir = KDIR / "dataset"
    if not (dataset_dir / "items_banglamedqa.jsonl").exists():
        build_dataset()
    todo_total = 0
    for u in units:
        recs = ok_records(u["stem"])
        done = {r["id"] for r in recs}
        order = [r["id"] for r in read_jsonl(dataset_dir / u["items"])]
        u["total"], u["done"] = len(order), len(done & set(order))
        u["held"] = len((held.get(u["stem"], set()) - done) & set(order))
        u["free_ids"] = [i for i in order if i not in done and i not in held.get(u["stem"], set())]
        u["redo_ids"], u["cpu_ok"] = [], u["group"] not in GPU_PRIMARY
        if not u["cpu_ok"]:
            # every answer of this model is to come from GPU: questions answered on CPU, or inside a
            # running CPU kernel, are asked again on GPU, after the questions nobody has answered
            on_gpu = {r["id"] for r in recs if r.get("host") == "kaggle-gpu"} | gpu_output_ids(u["stem"])
            u["on_gpu"] = len(on_gpu & set(order))
            new = set(u["free_ids"])
            u["redo_ids"] = [i for i in order if i not in new and i not in on_gpu and i not in held_gpu.get(u["stem"], set())]
        lat = [r["latency_s"] for r in recs if r.get("host") == "kaggle-cpu"]
        # the mean, not the median: a few long replies decide how much fits in a session (three kernels
        # sized by the median delivered about three quarters of their questions on 2026-12-07)
        u["secs"] = statistics.fmean(lat) * 1.05 if len(lat) >= 10 else DEFAULT_SECS[(u["group"], u["dataset"])]
        todo_total += len(u["free_ids"])
    set_gpu_secs(units, {k: float(v) for k, v in (x.split("=") for x in a.gpu_assume_secs)})
    for u in units:
        gpu = f", GPU ~{u['gpu_secs']:.0f} s{' assumed' if u['gpu_assumed'] else ''}" if u["gpu_secs"] else ""
        redo = "" if u["cpu_ok"] else f"  on GPU {u['on_gpu']:>4}, to repeat on GPU {len(u['redo_ids']):>4}"
        print(f"  {u['stem']:52} done {u['done']:>4}/{u['total']:<4} in running kernels {u['held']:>4} "
              f"unassigned {len(u['free_ids']):>4}  (~{u['secs']:.0f} s each{gpu}){redo}")

    # 4a. GPU kernels, only when asked for and only inside the hours the author allowed
    started = []
    approved = state.get("gpu_approved_h", 0)
    for _ in range(a.gpu_kernels):
        keys = ["free_ids"] if a.gpu_no_redo else ["free_ids", "redo_ids"]
        cand = [u for u in units if any(u[k] for k in keys) and u["gpu_secs"] and u["group"] in MK.REG
                and (not a.gpu_groups or u["group"] in a.gpu_groups)]
        snapshot = {u["stem"]: (list(u["free_ids"]), list(u["redo_ids"])) for u in units}
        if not cand:
            print("GPU: nothing to start (no unassigned questions with a measured GPU speed)")
            break
        # models in the order given with --gpu-groups, else in the order of the work list; a kernel whose
        # first model leaves hours unused goes on with the next model, so that no session runs half empty
        groups = [g for g in (a.gpu_groups or dict.fromkeys(u["group"] for u in cand)) if any(u["group"] == g for u in cand)]
        group = groups[0]
        left_h = approved - gpu_hours(state)
        budget_h = min(a.gpu_budget_h, left_h - GPU_START_H)
        if budget_h < 0.25:
            print(f"GPU: not started, {left_h:.2f} of the {approved:g} approved hours are left")
            break
        budget, jobs = budget_h * 3600, []
        for g in groups:
            us = [u for u in cand if u["group"] == g]
            extra = GPU_NEXT_MODEL_H * 3600 if jobs else 0
            if budget - extra < min(u["gpu_secs"] for u in us) * 5:
                continue
            budget -= extra
            g_tasks = []
            for key in keys:  # all new questions of the model first, then the repeats of CPU answers
                for u in us:
                    if not u[key] or budget < u["gpu_secs"] * 5:
                        continue
                    n = min(len(u[key]), int(budget // u["gpu_secs"]))
                    part, u[key] = u[key][:n], u[key][n:]
                    budget -= n * u["gpu_secs"]
                    g_tasks.append({"stem": u["stem"], "items": u["items"], "prompt": u["prompt"],
                                    "language": u["language"], "ids": part, "args": MK.task_args(MK.REG[g], 900)})
            if g_tasks:
                jobs.append({"tag": g, "model": MK.REG[g]["ollama"], "tasks": g_tasks})
        tasks = [t for j in jobs for t in j["tasks"]]
        calls = sum(len(t["ids"]) for t in tasks)
        hours = (budget_h * 3600 - budget) / 3600
        deadline_h = round(hours + GPU_START_H, 2)
        state["counter"] += 1
        slug = f"bmc-gpu-{state['counter']:03d}-{re.sub(r'[^a-z0-9]+', '-', group.lower()).strip('-')}"[:50].strip("-")
        plan = ", ".join(f"{t['stem'].split('__')[1]}/{t['prompt'][:-8]} {len(t['ids'])}" for t in tasks)
        if a.dry_run:
            print(f"would start {slug} on GPU: {calls} calls, about {hours:.1f} h, time limit {deadline_h} h: {plan}")
            state["kernels"][slug] = {"accel": "gpu", "deadline_h": deadline_h, "collected": True}  # counted in this dry run only
            continue
        kd = KDIR / "kernels" / slug
        kd.mkdir(parents=True, exist_ok=True)
        config = {"accel": "gpu", "tag": "kagglegpu", "host": "kaggle-gpu", "ollama_version": OLLAMA_VERSION,
                  "deadline_h": deadline_h, "jobs": jobs, "remove_models_after_use": len(jobs) > 1}
        (kd / "runner.py").write_text(MK.RUNNER.replace("__CONFIG__", json.dumps(config)), encoding="utf-8", newline="\n")
        (kd / "kernel-metadata.json").write_text(json.dumps({
            "id": f"{OWNER}/{slug}", "title": slug.replace("-", " "), "code_file": "runner.py", "language": "python",
            "kernel_type": "script", "is_private": True, "enable_gpu": True, "enable_internet": True,
            "dataset_sources": [f"{OWNER}/{DATASET_SLUG}"], "competition_sources": [], "kernel_sources": []}, indent=2),
            encoding="utf-8")
        out = kaggle("kernels", "push", "-p", str(kd), "--accelerator", "NvidiaTeslaT4")
        if "successfully pushed" not in out:
            state["counter"] -= 1
            for u in units:  # give the questions back
                u["free_ids"], u["redo_ids"] = snapshot[u["stem"]]
            print(f"GPU not started ({slug}): {out.strip().splitlines()[-1][:160] if out.strip() else 'no answer from Kaggle'}")
            break
        state["kernels"][slug] = {"pushed": now, "collected": False, "calls": calls, "planned_hours": round(hours, 1),
                                  "accel": "gpu", "deadline_h": deadline_h}
        started.append(slug)
        print(f"started {slug} on GPU: {calls} calls, about {hours:.1f} h, time limit {deadline_h} h: {plan}")
    if approved or any(k.get("accel") == "gpu" for k in state["kernels"].values()):
        print(f"GPU hours: {gpu_hours(state):.2f} used or reserved of {approved:g} approved")

    # 4b. CPU kernels (GPU kernels do not take a CPU session)
    free = a.max_sessions - sum(1 for s in running if state["kernels"][s].get("accel") != "gpu")
    while free > 0 and any(u["free_ids"] for u in units if u["cpu_ok"]):
        group = next(u["group"] for u in units if u["free_ids"] and u["cpu_ok"])
        budget, tasks = a.budget_h * 3600, []
        for u in units:
            if u["group"] != group or not u["free_ids"] or budget < u["secs"] * 5:
                continue
            n = min(len(u["free_ids"]), int(budget // u["secs"]))
            part, u["free_ids"] = u["free_ids"][:n], u["free_ids"][n:]
            budget -= n * u["secs"]
            tasks.append({"stem": u["stem"], "items": u["items"], "prompt": u["prompt"], "language": u["language"],
                          "ids": part, "args": u["args"]})
        first = next(u for u in units if u["group"] == group)
        state["counter"] += 1
        slug = f"bmc-auto-{state['counter']:03d}-{re.sub(r'[^a-z0-9]+', '-', group.lower()).strip('-')}"[:50].strip("-")
        calls = sum(len(t["ids"]) for t in tasks)
        hours = (a.budget_h * 3600 - budget) / 3600
        if a.dry_run:
            print(f"would start {slug}: {calls} calls, about {hours:.1f} h: " + ", ".join(f"{t['stem'].split('__')[1]}/{t['prompt'][:-8]} {len(t['ids'])}" for t in tasks))
            free -= 1
            continue
        kd = KDIR / "kernels" / slug
        kd.mkdir(parents=True, exist_ok=True)
        job = {"tag": group, "model": first["model"], "tasks": tasks}
        if first["expect_digest"]:
            job["expect_digest"] = first["expect_digest"]
        config = {"accel": "cpu", "tag": "kagglecpu", "host": "kaggle-cpu", "ollama_version": OLLAMA_VERSION,
                  "deadline_h": 11.5, "jobs": [job], "remove_models_after_use": False}
        (kd / "runner.py").write_text(MK.RUNNER.replace("__CONFIG__", json.dumps(config)), encoding="utf-8", newline="\n")
        (kd / "kernel-metadata.json").write_text(json.dumps({
            "id": f"{OWNER}/{slug}", "title": slug.replace("-", " "), "code_file": "runner.py", "language": "python",
            "kernel_type": "script", "is_private": True, "enable_gpu": False, "enable_internet": True,
            "dataset_sources": [f"{OWNER}/{DATASET_SLUG}"], "competition_sources": [], "kernel_sources": []}, indent=2),
            encoding="utf-8")
        out = kaggle("kernels", "push", "-p", str(kd))
        if "successfully pushed" not in out:
            state["counter"] -= 1
            for t in tasks:  # give the questions back
                next(u for u in units if u["stem"] == t["stem"])["free_ids"][:0] = t["ids"]
            print(f"not started ({slug}): {out.strip().splitlines()[-1][:160] if out.strip() else 'no answer from Kaggle'}")
            break
        state["kernels"][slug] = {"pushed": now, "collected": False, "calls": calls, "planned_hours": round(hours, 1)}
        started.append(slug)
        print(f"started {slug}: {calls} calls, about {hours:.1f} h")
        free -= 1
    if not a.dry_run:
        STATE.write_text(json.dumps(state, indent=1), encoding="utf-8")
    left = sum(len(u["free_ids"]) for u in units)
    in_kernels = sum(u["held"] for u in units) + sum(state["kernels"][s].get("calls", 0) for s in started)
    print(f"summary: {len(running) + len(started)} kernels running, {in_kernels} questions inside running kernels, "
          f"{left} waiting for a free session, {sum(u['done'] for u in units)} of {sum(u['total'] for u in units)} done")


LOCK = KDIR / "orchestrator.lock"


if __name__ == "__main__":
    # One step at a time: the unattended loop (orchestrate_loop.py) and a step run by hand must not
    # push kernels at the same moment. A lock older than 45 minutes is taken as left over from a crash.
    dry = "--dry-run" in sys.argv
    if not dry:
        if LOCK.exists() and dt.datetime.now().timestamp() - LOCK.stat().st_mtime < 45 * 60:
            print(f"another orchestrator step is running ({LOCK.read_text(encoding='utf-8').strip()}); nothing done")
            sys.exit(0)
        LOCK.write_text(f"started {dt.datetime.now():%Y-%m-%d %H:%M:%S}", encoding="utf-8")
    try:
        main()
    finally:
        if not dry:
            LOCK.unlink(missing_ok=True)
