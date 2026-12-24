"""Stage 3: score zero-shot runs on BanglaMedQA and compare with the base paper.

Accuracy is reported on two sets:
  main (684)                  scorable, deduplicated
  scorable_with_repeats (982) every scorable raw row; a repeated row takes the
                              answer given to the first occurrence of the same
                              question+options (same text, same key, temperature 0)
Unparsed or failed answers count as wrong and are reported, never dropped.

Usage: python -I scripts/score_stage3.py <project_dir> <run.jsonl> [<run.jsonl> ...]
"""
import io
import json
import sys
from collections import Counter
from pathlib import Path

import numpy as np

sys.stdout = io.TextIOWrapper(sys.stdout.buffer, encoding="utf-8")
root = Path(sys.argv[1])
proc = root / "data" / "processed"
read = lambda p: [json.loads(l) for l in Path(p).read_text(encoding="utf-8").splitlines() if l.strip()]

# base paper, Table 1, zero-shot accuracy on BanglaMedQA (arXiv 2511.04560v1)
BASE = {"llama3.1:8b": ("llama-3.1-8b-instant", 42.15), "llama-3.1-8b-instant": ("llama-3.1-8b-instant", 42.15),
        "llama-3.3-70b-versatile": ("llama-3.3-70b-versatile", 73.04),
        "openai/gpt-oss-20b": ("openai/gpt-oss-20b", 82.60), "openai/gpt-oss-120b": ("openai/gpt-oss-120b", 82.49)}

items = {r["id"]: r for r in read(proc / "banglamedqa.jsonl")}
sets = json.loads((proc / "analysis_sets.json").read_text(encoding="utf-8"))
rng = np.random.default_rng(20261123)


def ci(correct, n_boot=10000):
    c = np.asarray(correct, dtype=float)
    means = c[rng.integers(0, len(c), size=(n_boot, len(c)))].mean(axis=1)
    return [round(float(x) * 100, 2) for x in np.quantile(means, [0.025, 0.975])]


out = {}
for path in sys.argv[2:]:
    last = {}
    for rec in read(path):  # later records (retries) replace earlier failed ones
        if rec["id"] not in last or last[rec["id"]].get("error"):
            last[rec["id"]] = rec
    model = next(iter(last.values()))["model"]
    res = {"run_file": str(Path(path).relative_to(root)).replace("\\", "/"),
           "prompt_version": next(iter(last.values()))["prompt_version"]}
    for name, key in [("main", "banglamedqa_main"), ("scorable_with_repeats", "banglamedqa_scorable_with_repeats")]:
        ids = sets[key]
        recs = [last.get(items[i]["dup_group_first_id"]) for i in ids]
        missing = sum(r is None for r in recs)
        correct = [bool(r) and r["parsed_answer"] == items[i]["gold"] for r, i in zip(recs, ids)]
        status = Counter((r["parse_status"] if r else "not_run") for r in recs)
        res[name] = {
            "n": len(ids), "not_run": missing, "correct": int(sum(correct)),
            "accuracy_pct": round(100 * sum(correct) / len(ids), 2), "ci95_pct": ci(correct),
            "parse_status": dict(status),
            "parse_failures": int(sum(v for k, v in status.items() if not k.startswith("ok"))),
            "predicted_distribution": dict(Counter(str(r["parsed_answer"]) if r else "not_run" for r in recs)),
        }
    if model in BASE:
        name, acc = BASE[model]
        res["base_paper"] = {"model": name, "zero_shot_accuracy_pct": acc,
                             "gap_main_pts": round(res["main"]["accuracy_pct"] - acc, 2),
                             "gap_with_repeats_pts": round(res["scorable_with_repeats"]["accuracy_pct"] - acc, 2)}
    out[f"{model} | {Path(path).stem}"] = res  # one entry per run file, so repeat runs do not overwrite each other

(root / "results").mkdir(exist_ok=True)
dest = root / "results" / "stage3_reproduction.json"
prev = json.loads(dest.read_text(encoding="utf-8")) if dest.exists() else {}
prev.update(out)
dest.write_text(json.dumps(prev, ensure_ascii=False, indent=2), encoding="utf-8")
print(json.dumps(out, ensure_ascii=False, indent=2))
