"""Compute used by the study, from the run files and the Kaggle orchestrator state (no estimates).

Writes results/compute_cost.json:
  runs       per run family (main, tokprob, stage3, check, smoke, mt) x model x provider x host:
             answered calls, failed calls, prompt and completion tokens, summed latency (hours)
  kaggle     GPU hours charged (real run time of ended GPU kernels, as orchestrate.gpu_hours counts them),
             number of CPU and GPU kernels
  api        calls and tokens sent to the Groq API, by model
The mt family (machine-translated English experiment, LOG D107) is still running and is reported separately.
Money cost is not in the files: the Groq account tier and any charge must come from the account itself.
"""
import collections
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]


def main():
    rows = collections.defaultdict(lambda: collections.Counter())
    for f in sorted((ROOT / "runs").glob("*.jsonl")):
        family = f.name.split("__")[0].split("_")[0]  # main, tokprob, stage3, check, smoke, mt
        for line in f.read_text(encoding="utf-8").splitlines():
            if not line.strip():
                continue
            r = json.loads(line)
            host = r.get("host") or ("groq-api" if r.get("provider") == "openai" else
                                    "no-host-field (num_gpu 0, early laptop CPU runs)" if r.get("num_gpu") == 0 else "unknown")
            key = (family, r.get("model", "?"), r.get("provider", "?"), host)
            c = rows[key]
            if r.get("error"):
                c["failed_calls"] += 1
                continue
            c["calls"] += 1
            c["prompt_tokens"] += int(r.get("prompt_tokens") or 0)
            c["completion_tokens"] += int(r.get("completion_tokens") or 0)
            c["latency_s"] += float(r.get("latency_s") or 0)
            c["files_" + f.name] = 1
    runs = []
    for (family, model, provider, host), c in sorted(rows.items()):
        runs.append({"family": family, "model": model, "provider": provider, "host": host,
                     "calls": c["calls"], "failed_calls": c["failed_calls"],
                     "prompt_tokens": c["prompt_tokens"], "completion_tokens": c["completion_tokens"],
                     "latency_h": round(c["latency_s"] / 3600, 2),
                     "files": sorted(k[6:] for k in c if k.startswith("files_"))})

    st = json.loads((ROOT / "kaggle/orchestrator_state.json").read_text(encoding="utf-8"))
    ks = st["kernels"].values()
    gpu = [k for k in ks if k.get("accel") == "gpu"]
    kaggle = {"gpu_kernels": len(gpu), "cpu_kernels": sum(1 for k in ks if k.get("accel") != "gpu"),
              "gpu_hours_charged": round(sum(k.get("gpu_hours_used", k.get("deadline_h", 0)) for k in gpu), 2),
              "gpu_kernels_without_measured_time": sum(1 for k in gpu if "gpu_hours_used" not in k),
              "gpu_hours_approved": st.get("gpu_approved_h")}

    api = collections.defaultdict(collections.Counter)
    for r in runs:
        if r["provider"] == "openai" and r["family"] != "mt":
            for k in ("calls", "failed_calls", "prompt_tokens", "completion_tokens"):
                api[r["model"]][k] += r[k]
    out = {"runs": runs, "kaggle": kaggle, "api_excluding_mt": {m: dict(c) for m, c in api.items()},
           "note": "Counts from runs/*.jsonl and kaggle/orchestrator_state.json. Money cost is not recorded in "
                   "these files; take the Groq tier and any charge from the account."}
    (ROOT / "results/compute_cost.json").write_text(json.dumps(out, indent=1), encoding="utf-8")

    tot = collections.Counter()
    for r in runs:
        if r["family"] != "mt":
            for k in ("calls", "failed_calls", "prompt_tokens", "completion_tokens"):
                tot[k] += r[k]
    print("all runs except mt:", dict(tot))
    print("API (Groq):", {m: dict(c) for m, c in api.items()})
    print("Kaggle:", kaggle)
    by_host = collections.Counter()
    for r in runs:
        if r["family"] != "mt":
            by_host[r["host"]] += r["calls"]
    print("answered calls by host:", dict(by_host))


if __name__ == "__main__":
    main()
