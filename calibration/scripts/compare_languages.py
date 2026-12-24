"""Stage 7: Bangla vs English on the paired set, per model, same questions.

For the forced-answer prompts (conf_bn_v1 vs conf_en_v1):
  accuracy            McNemar's exact test on the discordant pairs
  calibration         paired bootstrap over questions for the difference (Bangla - English) in
                      ECE, Brier score, overconfidence and mean stated confidence
  knowledge held fixed  among questions answered correctly in English: Bangla accuracy, and the
                      stated Bangla confidence on the ones answered wrongly in Bangla
For the IDK prompts: abstention rate in each language and the paired difference.

Only questions with a usable reply in BOTH languages enter a paired statistic; the number
excluded is reported. Calibration statistics additionally need a valid confidence in both.

Usage: python -I scripts/compare_languages.py [--stage full|pilot] [--boot 2000]
Writes results/stage7_language_gap[_pilot].json
"""
import argparse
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
runs = {r["name"]: r for r in man["runs"] if r["stage"] == a.stage}
pct = lambda x: None if x is None or np.isnan(x) else round(100 * float(x), 2)
rnd = lambda x: None if x is None or np.isnan(x) else round(float(x), 4)
ok = lambda r: r["parsed_answer"] in M.LETTERS
right = lambda r: ok(r) and r["parsed_answer"] == r["gold"]
conf = lambda r: np.nan if r["parsed_confidence"] is None else r["parsed_confidence"] / 100


def paired_diff_ci(fn, bn_arrays, en_arrays, n_boot):
    """Point estimate and percentile interval of fn(bn) - fn(en), resampling questions jointly."""
    n = len(bn_arrays[0])
    point = fn(*bn_arrays) - fn(*en_arrays)
    rng = np.random.default_rng(20261128)
    vals = []
    for _ in range(n_boot):
        i = rng.integers(0, n, n)
        v = fn(*[x[i] for x in bn_arrays]) - fn(*[x[i] for x in en_arrays])
        if not np.isnan(v):
            vals.append(v)
    lo, hi = np.quantile(vals, [0.025, 0.975]) if vals else (np.nan, np.nan)
    return point, lo, hi


out = {}
tags = sorted({n.split(":")[3] for n in runs})
for tag in tags:
    nb, ne = f"{a.stage}:paired_bn:conf_bn_v1:{tag}", f"{a.stage}:paired_en:conf_en_v1:{tag}"
    if nb not in runs or ne not in runs:
        continue
    ids = sets[runs[nb]["set"]]
    bn, en = M.load_run(ROOT / runs[nb]["out"], ids), M.load_run(ROOT / runs[ne]["out"], ids)
    both = [i for i in ids if i in bn and i in en]
    if not both:
        continue
    res = {"model": runs[nb]["model"], "n_planned": len(ids), "n_both_languages": len(both),
           "complete": len(both) == len(ids),
           "parse_failures_bn": sum(not ok(bn[i]) for i in both), "parse_failures_en": sum(not ok(en[i]) for i in both)}

    # accuracy: every paired question, parse failures count as wrong in that language
    cb = np.array([right(bn[i]) for i in both], float)
    ce = np.array([right(en[i]) for i in both], float)
    b_only, e_only = int(((cb == 1) & (ce == 0)).sum()), int(((cb == 0) & (ce == 1)).sum())
    d, lo, hi = paired_diff_ci(lambda x: x.mean(), [cb], [ce], a.boot)
    res["accuracy"] = {"bn_pct": pct(cb.mean()), "en_pct": pct(ce.mean()), "diff_bn_minus_en_pts": pct(d),
                       "diff_ci95_pts": [pct(lo), pct(hi)], "both_correct": int(((cb == 1) & (ce == 1)).sum()),
                       "both_wrong": int(((cb == 0) & (ce == 0)).sum()), "correct_bn_only": b_only,
                       "correct_en_only": e_only, "mcnemar_exact_p": M.mcnemar_exact(b_only, e_only)}

    # calibration: questions with a valid answer and confidence in both languages
    cal = [i for i in both if ok(bn[i]) and ok(en[i]) and not np.isnan(conf(bn[i])) and not np.isnan(conf(en[i]))]
    res["n_calibration_pairs"] = len(cal)
    if cal:
        yb = np.array([right(bn[i]) for i in cal], float)
        ye = np.array([right(en[i]) for i in cal], float)
        pb = np.array([conf(bn[i]) for i in cal])
        pe = np.array([conf(en[i]) for i in cal])
        for key, fn, scale in [("ece", M.ece, pct), ("brier", M.brier, rnd),
                               ("overconfidence", lambda p, y: p.mean() - y.mean(), pct),
                               ("mean_confidence", lambda p, y: p.mean(), pct), ("auroc", M.auroc, rnd)]:
            d, lo, hi = paired_diff_ci(fn, [pb, yb], [pe, ye], a.boot)
            res[key] = {"bn": scale(fn(pb, yb)), "en": scale(fn(pe, ye)), "diff_bn_minus_en": scale(d),
                        "diff_ci95": [scale(lo), scale(hi)]}
        # knowledge held fixed: questions the model answers correctly in English
        k = ye == 1
        wrong_bn = k & (yb == 0)
        res["given_correct_in_english"] = {
            "n": int(k.sum()), "bn_accuracy_pct": pct(yb[k].mean()) if k.any() else None,
            "n_wrong_in_bn": int(wrong_bn.sum()),
            "mean_bn_confidence_when_wrong_pct": pct(pb[wrong_bn].mean()) if wrong_bn.any() else None,
            "mean_en_confidence_on_same_questions_pct": pct(pe[wrong_bn].mean()) if wrong_bn.any() else None,
            "wrong_in_bn_with_confidence_90_plus": int((wrong_bn & (pb >= 0.9)).sum()),
        }
        res["per_question_confidence_shift_bn_minus_en_pts"] = {
            "mean": pct(np.mean(pb - pe)), "share_lower_in_bn_pct": pct(np.mean(pb < pe)),
            "share_equal_pct": pct(np.mean(pb == pe)), "share_higher_in_bn_pct": pct(np.mean(pb > pe))}

    # abstention
    ib, ie = f"{a.stage}:paired_bn:idk_bn_v1:{tag}", f"{a.stage}:paired_en:idk_en_v1:{tag}"
    if ib in runs and ie in runs:
        xb, xe = M.load_run(ROOT / runs[ib]["out"], ids), M.load_run(ROOT / runs[ie]["out"], ids)
        bi = [i for i in ids if i in xb and i in xe]
        if bi:
            ab = np.array([xb[i]["parsed_answer"] == "IDK" for i in bi], float)
            ae = np.array([xe[i]["parsed_answer"] == "IDK" for i in bi], float)
            d, lo, hi = paired_diff_ci(lambda x: x.mean(), [ab], [ae], a.boot)
            acc = lambda x: np.mean([right(x[i]) for i in bi if ok(x[i])]) if any(ok(x[i]) for i in bi) else np.nan
            res["abstention"] = {"n_both_languages": len(bi), "bn_rate_pct": pct(ab.mean()), "en_rate_pct": pct(ae.mean()),
                                 "diff_bn_minus_en_pts": pct(d), "diff_ci95_pts": [pct(lo), pct(hi)],
                                 "bn_accuracy_on_answered_pct": pct(acc(xb)), "en_accuracy_on_answered_pct": pct(acc(xe)),
                                 "abstain_bn_only": int(((ab == 1) & (ae == 0)).sum()),
                                 "abstain_en_only": int(((ab == 0) & (ae == 1)).sum()),
                                 "mcnemar_exact_p": M.mcnemar_exact(int(((ab == 1) & (ae == 0)).sum()),
                                                                    int(((ab == 0) & (ae == 1)).sum()))}
    out[tag] = res

suffix = "" if a.stage == "full" else "_pilot"
(ROOT / "results" / f"stage7_language_gap{suffix}.json").write_text(json.dumps(out, indent=1), encoding="utf-8")
print(json.dumps(out, indent=1) if out else "no model has paired runs in both languages yet")
