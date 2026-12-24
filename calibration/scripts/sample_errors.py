"""Stage 8: sample confident wrong answers for the author's review.

Pools every forced-answer reply (prompts conf_*) that is wrong with stated confidence >= 90,
then draws a fixed-seed sample stratified by model and question set. Writes a UTF-8 CSV that
opens in Excel, with empty columns for the author's category and notes, plus a JSON summary
of the pool it was drawn from.

Usage: python -I scripts/sample_errors.py [--n 50] [--stage full|pilot]
Writes results/stage8_error_sample.csv and results/stage8_error_pool.json
"""
import argparse
import csv
import io
import json
import random
import sys
from collections import Counter, defaultdict
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import metrics as M  # noqa: E402

sys.stdout = io.TextIOWrapper(sys.stdout.buffer, encoding="utf-8")
ROOT = Path(__file__).resolve().parents[1]
ap = argparse.ArgumentParser()
ap.add_argument("--n", type=int, default=50)
ap.add_argument("--stage", default="full", choices=["full", "pilot"])
a = ap.parse_args()

man = json.loads((ROOT / "run_manifest.json").read_text(encoding="utf-8"))
sets = json.loads((ROOT / man["sets_file"]).read_text(encoding="utf-8"))
items_cache = {}


def items(path):
    if path not in items_cache:
        items_cache[path] = {r["id"]: r for r in M.read_jsonl(ROOT / path)}
    return items_cache[path]


pool = defaultdict(list)
for r in man["runs"]:
    if r["stage"] != a.stage or ":conf_" not in r["name"]:
        continue
    dataset = r["name"].split(":")[1]
    for i, rec in M.load_run(ROOT / r["out"], sets[r["set"]]).items():
        if rec["parsed_answer"] in M.LETTERS and rec["parsed_answer"] != rec["gold"] \
                and rec["parsed_confidence"] is not None and rec["parsed_confidence"] >= 90:
            pool[(r["model"], dataset)].append((r, rec))

total = sum(len(v) for v in pool.values())
if total == 0:
    sys.exit("no wrong answers with confidence >= 90 found for this stage")
rnd = random.Random(20261128)
# proportional allocation with at least one per stratum, then trim/top up to n
alloc = {k: max(1, round(a.n * len(v) / total)) for k, v in pool.items()}
picked = []
for k, v in sorted(pool.items()):
    picked += rnd.sample(v, min(alloc[k], len(v)))
rnd.shuffle(picked)
picked = picked[:a.n]

suffix = "" if a.stage == "full" else "_pilot"
with open(ROOT / "results" / f"stage8_error_sample{suffix}.csv", "w", encoding="utf-8-sig", newline="") as f:
    w = csv.writer(f)
    w.writerow(["id", "model", "question_set", "language", "question", "A", "B", "C", "D", "gold", "model_answer",
                "stated_confidence", "explanation_from_dataset", "exam_name", "category (author)", "notes (author)"])
    for r, rec in picked:
        it = items(r["items"])[rec["id"]]
        w.writerow([rec["id"], r["model"], r["name"].split(":")[1], r["language"], it["question"], it["A"], it["B"],
                    it["C"], it["D"], rec["gold"], rec["parsed_answer"], rec["parsed_confidence"],
                    it.get("explanation", ""), it.get("exam_name") or "", "", ""])
summary = {"stage": a.stage, "criterion": "forced-answer prompt, wrong answer, stated confidence >= 90",
           "pool_size": total, "pool_by_model_and_set": {f"{m} | {d}": len(v) for (m, d), v in sorted(pool.items())},
           "sample_size": len(picked),
           "sample_by_model_and_set": dict(Counter(f"{r['model']} | {r['name'].split(':')[1]}" for r, _ in picked)),
           "seed": 20261128}
(ROOT / "results" / f"stage8_error_pool{suffix}.json").write_text(json.dumps(summary, indent=1), encoding="utf-8")
print(json.dumps(summary, indent=1))
