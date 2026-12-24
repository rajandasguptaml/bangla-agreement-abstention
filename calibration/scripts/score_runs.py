"""Stage 6: score every run of a stage in run_manifest.json.

Per model, dataset, language and prompt:
  accuracy                  parse failures and abstentions count as not correct
  ECE (10 bins), Brier, AUROC, overconfidence (mean confidence - accuracy), AURC
                            computed on replies that have BOTH a valid A-D answer and a valid
                            confidence; the number of such replies is reported as n_calibration
  accuracy at coverage      100/90/80/70/60/50% most confident replies
  abstention                rate of IDK, accuracy on answered, and (when the forced-answer run of
                            the same model exists) how often the forced answer to an abstained
                            question was wrong
  95% intervals             percentile bootstrap over questions

Runs that are incomplete are scored on what exists and flagged `complete: false`.

Usage: python -I scripts/score_runs.py [--stage full|pilot] [--boot 2000]
Writes results/stage6_scores[_pilot].json and .csv
"""
import argparse
import csv
import io
import json
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
import metrics as M  # noqa: E402

sys.stdout = io.TextIOWrapper(sys.stdout.buffer, encoding="utf-8")
ROOT = Path(__file__).resolve().parents[1]
ap = argparse.ArgumentParser()
ap.add_argument("--stage", default="full", choices=["full", "pilot"])
ap.add_argument("--boot", type=int, default=2000)
a = ap.parse_args()

man = json.loads((ROOT / "run_manifest.json").read_text(encoding="utf-8"))
sets = json.loads((ROOT / man["sets_file"]).read_text(encoding="utf-8"))
runs = [r for r in man["runs"] if r["stage"] == a.stage]
pct = lambda x: None if x is None or (isinstance(x, float) and np.isnan(x)) else round(100 * x, 2)
rnd = lambda x: None if x is None or (isinstance(x, float) and np.isnan(x)) else round(x, 4)


def arrays(recs):
    """Vectors over all planned questions that have a record."""
    ans = [r["parsed_answer"] for r in recs]
    correct = np.array([x in M.LETTERS and x == r["gold"] for x, r in zip(ans, recs)], float)
    answered = np.array([x in M.LETTERS for x in ans], bool)
    idk = np.array([x == "IDK" for x in ans], bool)
    conf = np.array([np.nan if r["parsed_confidence"] is None else r["parsed_confidence"] / 100 for r in recs], float)
    return correct, answered, idk, conf


out, flat = {}, []
loaded = {}
for r in runs:
    ids = sets[r["set"]]
    loaded[r["name"]] = M.load_run(ROOT / r["out"], ids)

for r in runs:
    ids = sets[r["set"]]
    by_id = loaded[r["name"]]
    recs = [by_id[i] for i in ids if i in by_id]
    if not recs:
        continue
    n = len(recs)
    correct, answered, idk, conf = arrays(recs)
    cal = answered & ~np.isnan(conf)  # valid answer and valid confidence
    cc, cy = conf[cal], correct[cal]
    dataset, prompt = r["name"].split(":")[1], Path(r["prompt"]).stem
    res = {
        "model": r["model"], "dataset": dataset, "language": r["language"], "prompt": prompt,
        "allow_idk": prompt.startswith("idk"),
        "n_planned": len(ids), "n": n, "complete": n == len(ids),
        "parse_failures": int(sum(x["parsed_answer"] is None for x in recs)),
        "valid_answer_no_confidence": int((answered & np.isnan(conf)).sum()),
        "accuracy_pct": pct(correct.mean()),
        "accuracy_ci95_pct": [pct(v) for v in M.bootstrap_ci(lambda c: c.mean(), [correct], a.boot)],
        "n_calibration": int(cal.sum()),
        "mean_confidence_pct": pct(cc.mean()) if cal.any() else None,
        "accuracy_on_calibration_set_pct": pct(cy.mean()) if cal.any() else None,
        "overconfidence_pts": pct(cc.mean() - cy.mean()) if cal.any() else None,
        "overconfidence_ci95_pts": [pct(v) for v in M.bootstrap_ci(lambda c, y: c.mean() - y.mean(), [cc, cy], a.boot)],
        "ece_pct": pct(M.ece(cc, cy)), "ece_ci95_pct": [pct(v) for v in M.bootstrap_ci(M.ece, [cc, cy], a.boot)],
        "brier": rnd(M.brier(cc, cy)), "brier_ci95": [rnd(v) for v in M.bootstrap_ci(M.brier, [cc, cy], a.boot)],
        "auroc": rnd(M.auroc(cc, cy)), "auroc_ci95": [rnd(v) for v in M.bootstrap_ci(M.auroc, [cc, cy], a.boot)],
        "aurc": rnd(M.aurc(cc, cy)),
        "accuracy_at_coverage_pct": {f"{int(c * 100)}": pct(M.selective_accuracy(cc, cy, c)) for c in M.COVERAGES},
        "accuracy_coverage_curve": [[round(c / 20, 2), pct(M.selective_accuracy(cc, cy, c / 20))] for c in range(2, 21)],
        "wrong_with_confidence_90_plus": int(((cy == 0) & (cc >= 0.9)).sum()),
        "share_of_wrong_answers_with_confidence_90_plus_pct": pct(((cy == 0) & (cc >= 0.9)).sum() / max((cy == 0).sum(), 1)),
        "confidence_value_counts": {str(int(round(v * 100))): int(k) for v, k in zip(*np.unique(cc, return_counts=True))},
        "reliability_bins": M.reliability_bins(cc, cy),
    }
    if res["allow_idk"]:
        res["abstention_rate_pct"] = pct(idk.mean())
        res["abstention_rate_ci95_pct"] = [pct(v) for v in M.bootstrap_ci(lambda x: x.mean(), [idk.astype(float)], a.boot)]
        res["coverage_pct"] = pct(answered.mean())
        res["accuracy_on_answered_pct"] = pct(correct[answered].mean()) if answered.any() else None
        res["accuracy_on_answered_ci95_pct"] = [pct(v) for v in M.bootstrap_ci(
            lambda c, m: c[m.astype(bool)].mean() if m.any() else np.nan, [correct, answered.astype(float)], a.boot)]
        # compare with the forced-answer run of the same model, dataset and language
        twin = r["name"].replace(":idk_", ":conf_")
        if twin in loaded:
            f = loaded[twin]
            common = [x["id"] for x in recs if x["id"] in f]
            fc = {i: f[i]["parsed_answer"] in M.LETTERS and f[i]["parsed_answer"] == f[i]["gold"] for i in common}
            ab = [x["id"] for x in recs if x["parsed_answer"] == "IDK" and x["id"] in f]
            res["vs_forced_run"] = {
                "n_common": len(common),
                "forced_accuracy_pct": pct(np.mean([fc[i] for i in common])) if common else None,
                "abstained_and_forced_answer_was_wrong": int(sum(not fc[i] for i in ab)),
                "abstained_and_forced_answer_was_right": int(sum(fc[i] for i in ab)),
            }
            if common:
                # question-by-question comparison of the two prompts (same model, same questions)
                me = {x["id"]: x for x in recs}
                ic = np.array([me[i]["parsed_answer"] in M.LETTERS and me[i]["parsed_answer"] == me[i]["gold"]
                               for i in common], float)
                fcv = np.array([fc[i] for i in common], float)
                f_only, i_only = int(((fcv == 1) & (ic == 0)).sum()), int(((fcv == 0) & (ic == 1)).sum())
                # confidence is compared only where both replies have a valid option and a confidence
                both_conf = [i for i in common
                             if me[i]["parsed_confidence"] is not None and f[i]["parsed_confidence"] is not None
                             and me[i]["parsed_answer"] in M.LETTERS and f[i]["parsed_answer"] in M.LETTERS]
                ci_ = np.array([me[i]["parsed_confidence"] for i in both_conf], float)
                cf_ = np.array([f[i]["parsed_confidence"] for i in both_conf], float)
                res["vs_forced_run"] |= {
                    "same_parsed_answer": int(sum(me[i]["parsed_answer"] == f[i]["parsed_answer"] for i in common)),
                    "both_correct": int(((fcv == 1) & (ic == 1)).sum()),
                    "correct_forced_only": f_only,
                    "correct_idk_only": i_only,
                    "both_wrong": int(((fcv == 0) & (ic == 0)).sum()),
                    "accuracy_diff_idk_minus_forced_pts": pct(ic.mean() - fcv.mean()),
                    "accuracy_diff_ci95_pts": [pct(v) for v in M.bootstrap_ci(lambda x, y: x.mean() - y.mean(), [ic, fcv], a.boot)],
                    "mcnemar_exact_p": rnd(M.mcnemar_exact(f_only, i_only)),
                    "n_both_confidences": len(both_conf),
                    "confidence_lower_under_idk": int((ci_ < cf_).sum()),
                    "confidence_higher_under_idk": int((ci_ > cf_).sum()),
                    "confidence_equal": int((ci_ == cf_).sum()),
                    "mean_confidence_diff_idk_minus_forced_pts": round(float((ci_ - cf_).mean()), 2) if both_conf else None,
                    "mean_confidence_diff_ci95_pts": [round(float(v), 2) for v in M.bootstrap_ci(
                        lambda x, y: (x - y).mean(), [ci_, cf_], a.boot)] if both_conf else None,
                }
    out[r["name"]] = res
    flat.append({k: v for k, v in res.items() if not isinstance(v, (dict, list))}
                | {f"acc_at_cov_{k}": v for k, v in res["accuracy_at_coverage_pct"].items()}
                | {"accuracy_ci_low": res["accuracy_ci95_pct"][0], "accuracy_ci_high": res["accuracy_ci95_pct"][1],
                   "ece_ci_low": res["ece_ci95_pct"][0], "ece_ci_high": res["ece_ci95_pct"][1]})

suffix = "" if a.stage == "full" else "_pilot"
(ROOT / "results").mkdir(exist_ok=True)
(ROOT / "results" / f"stage6_scores{suffix}.json").write_text(json.dumps(out, indent=1), encoding="utf-8")
keys = sorted({k for row in flat for k in row}, key=lambda k: (k not in ("model", "dataset", "language", "prompt"), k))
with open(ROOT / "results" / f"stage6_scores{suffix}.csv", "w", encoding="utf-8", newline="") as f:
    w = csv.DictWriter(f, fieldnames=keys)
    w.writeheader()
    w.writerows(flat)
hdr = ["n", "accuracy_pct", "mean_confidence_pct", "ece_pct", "brier", "auroc", "abstention_rate_pct"]
print(f"{'run':52}" + "".join(f"{h[:12]:>14}" for h in hdr))
for name, v in out.items():
    print(f"{name:52}" + "".join(f"{str(v.get(h)):>14}" for h in hdr))
