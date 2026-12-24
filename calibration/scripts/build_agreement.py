"""Agreement between our own quantized build of a model (run with Ollama on Kaggle) and the provider's build of the
same model (Groq API), on the questions both answered (LOG F43, 2026-12-14).

Compares, per question, the parsed answer and the stated confidence, and gives each source's accuracy on the common
questions. Forced-answer and abstention runs are both compared where both files exist; the summary macros in
make_numbers.py use the forced-answer runs only. Writes code/results/build_agreement.json.
Run from the code folder: python -I scripts\\build_agreement.py
"""
import json
from pathlib import Path

CODE = Path(__file__).resolve().parents[1]
PAIRS = {"qwen3.8-27b-local": "qwen3.8-27b", "gpt-oss-20b-local": "gpt-oss-20b"}
RUNS = ["banglamedqa__conf_bn_v1", "paired_en__conf_en_v1", "paired_bn__conf_bn_v1",
        "banglamedqa__idk_bn_v1", "paired_en__idk_en_v1", "paired_bn__idk_bn_v1"]


def first_good(path):
    best = {}
    if not path.exists():
        return best
    for line in path.read_text(encoding="utf-8").splitlines():
        if not line.strip():
            continue
        r = json.loads(line)
        if r.get("error"):
            continue
        best.setdefault(r["id"], r)
    return best


def main():
    res = {}
    for own, api in PAIRS.items():
        for run in RUNS:
            a = first_good(CODE / "runs" / f"main__{run}__{own}.jsonl")
            b = first_good(CODE / "runs" / f"main__{run}__{api}.jsonl")
            common = sorted(set(a) & set(b))
            if len(common) < 50:
                continue
            same_a = [i for i in common if a[i]["parsed_answer"] == b[i]["parsed_answer"]]
            same_c = [i for i in common if a[i]["parsed_confidence"] == b[i]["parsed_confidence"]]
            acc_own = sum(1 for i in common if a[i]["parsed_answer"] == a[i]["gold"]) / len(common) * 100
            acc_api = sum(1 for i in common if b[i]["parsed_answer"] == b[i]["gold"]) / len(common) * 100
            res[f"own vs api | main__{run}__{own} | {api}"] = {
                "questions_on_both": len(common), "same_answer": len(same_a), "same_confidence": len(same_c),
                "accuracy_own_pct": round(acc_own, 2), "accuracy_api_pct": round(acc_api, 2),
                "own_complete": len(a), "api_complete": len(b),
                "different_answer_ids": [i for i in common if i not in set(same_a)]}
    (CODE / "results" / "build_agreement.json").write_text(json.dumps(res, indent=2), encoding="utf-8")
    for k, v in res.items():
        print(k, "->", {x: y for x, y in v.items() if x != "different_answer_ids"})


if __name__ == "__main__":
    main()
