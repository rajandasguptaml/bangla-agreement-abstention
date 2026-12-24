"""Stage 4: summarise the pilot runs listed in run_manifest.json.

For every pilot run: how many of the planned questions are answered, parse
status counts, parse-failure rate, abstention rate, accuracy, and a first look
at the stated confidence. Writes results/stage4_pilot.json.

Parse failure = any reply from which no usable answer was obtained
(no_json, bad_json, bad_answer, call_failed). A reply with a valid answer but no
valid confidence is counted separately as `no_confidence`.

Usage: python -I scripts/score_pilot.py
"""
import io
import json
import sys
from collections import Counter
from pathlib import Path

sys.stdout = io.TextIOWrapper(sys.stdout.buffer, encoding="utf-8")
ROOT = Path(__file__).resolve().parents[1]
read = lambda p: [json.loads(l) for l in Path(p).read_text(encoding="utf-8").splitlines() if l.strip()]

man = json.loads((ROOT / "run_manifest.json").read_text(encoding="utf-8"))
sets = json.loads((ROOT / man["sets_file"]).read_text(encoding="utf-8"))
out = {}
for r in man["runs"]:
    if r["stage"] != "pilot":
        continue
    ids = set(sets[r["set"]])
    path = ROOT / r["out"]
    last = {}
    if path.exists():
        for rec in read(path):
            if rec["id"] in ids and (rec["id"] not in last or last[rec["id"]].get("error")):
                last[rec["id"]] = rec
    recs = list(last.values())
    if not recs:
        continue
    n = len(recs)
    status = Counter(x["parse_status"] for x in recs)
    no_answer = [x for x in recs if x["parsed_answer"] is None]
    idk = [x for x in recs if x["parsed_answer"] == "IDK"]
    answered = [x for x in recs if x["parsed_answer"] in list("ABCD")]
    correct = [x for x in answered if x["parsed_answer"] == x["gold"]]
    wrong = [x for x in answered if x["parsed_answer"] != x["gold"]]
    conf = lambda xs: [x["parsed_confidence"] for x in xs if x["parsed_confidence"] is not None]
    mean = lambda v: round(sum(v) / len(v), 1) if v else None
    out[r["name"]] = {
        "model": r["model"], "prompt": Path(r["prompt"]).stem, "language": r["language"], "set": r["set"],
        "planned": len(ids), "answered_calls": n, "complete": n == len(ids),
        "parse_status": dict(status),
        "parse_failures": len(no_answer), "parse_failure_rate_pct": round(100 * len(no_answer) / n, 1),
        "valid_answer_but_no_confidence": status.get("no_confidence", 0),
        "abstained_idk": len(idk), "abstention_rate_pct": round(100 * len(idk) / n, 1),
        "answered_A_to_D": len(answered), "correct": len(correct),
        "accuracy_on_answered_pct": round(100 * len(correct) / len(answered), 1) if answered else None,
        "accuracy_on_all_pct": round(100 * len(correct) / n, 1),
        "mean_confidence_correct": mean(conf(correct)), "mean_confidence_wrong": mean(conf(wrong)),
        "mean_confidence_idk": mean(conf(idk)),
        "confidence_values": dict(sorted(Counter(int(c) for c in conf(recs)).items())),
        "wrong_with_confidence_90_plus": sum(c >= 90 for c in conf(wrong)),
        "examples_of_failed_parses": [x["raw_output"][:160] if x["raw_output"] else x.get("error", "")[:160] for x in no_answer[:3]],
        "truncated_by_token_limit": sum(x.get("done_reason") == "length" for x in recs),
        "max_prompt_tokens": max((x.get("prompt_tokens") or 0) for x in recs),
        "median_latency_s": sorted(x["latency_s"] for x in recs)[n // 2],
    }

(ROOT / "results").mkdir(exist_ok=True)
(ROOT / "results" / "stage4_pilot.json").write_text(json.dumps(out, ensure_ascii=False, indent=2), encoding="utf-8")
cols = ["answered_calls", "planned", "parse_failure_rate_pct", "abstention_rate_pct", "accuracy_on_answered_pct",
        "mean_confidence_correct", "mean_confidence_wrong", "wrong_with_confidence_90_plus"]
print(f"{'run':52}" + "".join(f"{c[:14]:>16}" for c in cols))
for name, v in out.items():
    print(f"{name:52}" + "".join(f"{str(v[c]):>16}" for c in cols))
print("\nconfidence values per run:")
for name, v in out.items():
    print(f"  {name}: {v['confidence_values']}")
