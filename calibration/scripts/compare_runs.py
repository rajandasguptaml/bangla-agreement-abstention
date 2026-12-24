"""Agreement between two runs of the same model, prompt and questions.

Usage: python -I scripts/compare_runs.py <run_a.jsonl> <run_b.jsonl> <out.json>
"""
import io
import json
import sys
from collections import Counter
from pathlib import Path

sys.stdout = io.TextIOWrapper(sys.stdout.buffer, encoding="utf-8")


def load(p):
    last = {}
    for l in Path(p).read_text(encoding="utf-8").splitlines():
        if l.strip():
            r = json.loads(l)
            if not r.get("error"):
                last[r["id"]] = r
    return last


a, b = load(sys.argv[1]), load(sys.argv[2])
ids = sorted(set(a) & set(b))
same = [i for i in ids if a[i]["parsed_answer"] == b[i]["parsed_answer"]]
diff = [i for i in ids if i not in set(same)]
ca = sum(a[i]["parsed_answer"] == a[i]["gold"] for i in ids)
cb = sum(b[i]["parsed_answer"] == b[i]["gold"] for i in ids)
out = {
    "run_a": Path(sys.argv[1]).name, "run_b": Path(sys.argv[2]).name,
    "n_common": len(ids), "only_in_a": len(set(a) - set(b)), "only_in_b": len(set(b) - set(a)),
    "same_answer": len(same), "agreement_pct": round(100 * len(same) / len(ids), 2),
    "correct_a": ca, "correct_b": cb,
    "accuracy_a_pct": round(100 * ca / len(ids), 2), "accuracy_b_pct": round(100 * cb / len(ids), 2),
    "among_disagreements": dict(Counter(
        "a_correct" if a[i]["parsed_answer"] == a[i]["gold"] else
        "b_correct" if b[i]["parsed_answer"] == b[i]["gold"] else "both_wrong" for i in diff)),
    "config_a": {k: a[ids[0]].get(k) for k in ("runtime", "num_gpu")},
    "config_b": {k: b[ids[0]].get(k) for k in ("runtime", "num_gpu")},
}
Path(sys.argv[3]).write_text(json.dumps(out, indent=2), encoding="utf-8")
print(json.dumps(out, indent=2))
