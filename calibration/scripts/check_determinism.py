"""Compare repeated temperature-0 runs of the same questions and write agreement
counts to results/stage3_determinism_check.json.

Usage: python -I scripts/check_determinism.py <project_dir>
"""
import io
import itertools
import json
import sys
from pathlib import Path

sys.stdout = io.TextIOWrapper(sys.stdout.buffer, encoding="utf-8")
root = Path(sys.argv[1])
runs = root / "runs"
FILES = {
    "original_0.40.16_auto_gpu": "stage3_zeroshot_bn__llama3.1-8b.jsonl",
    "rerun1_0.40.17_auto": "check_version_rerun__llama3.1-8b.jsonl",
    "rerun2_0.40.17_auto_cpu100": "check_version_rerun2__llama3.1-8b.jsonl",
    "cpu_a_0.40.17_num_gpu0": "check_cpu_rerun_a__llama3.1-8b.jsonl",
    "cpu_b_0.40.17_num_gpu0": "check_cpu_rerun_b__llama3.1-8b.jsonl",
}
load = lambda f: {r["id"]: r for r in (json.loads(l) for l in (runs / f).read_text(encoding="utf-8").splitlines() if l.strip())
                  if not r.get("error")}
data = {k: load(f) for k, f in FILES.items()}
ids = json.loads((runs / "check_version_ids.json").read_text())["version_check"]

out = {"model": "llama3.1:8b", "prompt_version": "zeroshot_bn_v1", "temperature": 0, "seed": 0, "n_questions": len(ids),
       "files": FILES, "pairwise_identical_answers": {}, "questions_with_any_disagreement": {}}
for a, b in itertools.combinations(FILES, 2):
    out["pairwise_identical_answers"][f"{a} vs {b}"] = sum(data[a][i]["parsed_answer"] == data[b][i]["parsed_answer"] for i in ids)
for i in ids:
    answers = {k: data[k][i]["parsed_answer"] for k in FILES}
    if len(set(answers.values())) > 1:
        out["questions_with_any_disagreement"][i] = {"gold": data["original_0.40.16_auto_gpu"][i]["gold"], **answers}
out["n_questions_stable_across_all_five_runs"] = len(ids) - len(out["questions_with_any_disagreement"])
(root / "results" / "stage3_determinism_check.json").write_text(json.dumps(out, indent=2), encoding="utf-8")
print(json.dumps(out, indent=2))
