"""Stage 6b: post hoc recalibration of stated confidence. No new model calls.

Question: can the gap between stated confidence and accuracy be removed after the fact by
relearning what each stated value means, and does a correction learnt in one language carry
over to the other?

For every COMPLETE forced-answer run of the full stage (replies with a valid option and a valid
confidence, as in stage 6):

  within the run     10-fold cross-validation over questions. A map from stated confidence to
                     observed accuracy is fitted on nine folds and applied to the tenth, so every
                     recalibrated value is an out-of-fold prediction.
                       isotonic   monotone map (isotonic regression); the main method
                       by_value   one value per distinct stated confidence (accuracy of the
                                  training replies with that value; unseen value -> training accuracy)
                       constant   every reply gets the training accuracy (a model whose
                                  confidence carried no information would do no worse than this)

  across languages   paired questions only, same folds of questions in both languages: the
                     isotonic map is fitted on the source-language replies to the training
                     questions and applied to the target-language replies to the held-out
                     questions (en_to_bn, bn_to_en). native_bn_to_translated_bn fits on all
                     BanglaMedQA replies and applies to the translated Bangla replies.

Intervals are 95% percentile bootstrap intervals over questions, computed on the out-of-fold
predictions (the map is not refitted inside the bootstrap).

Usage: python -I scripts/recalibrate.py [--boot 2000]
Writes results/stage6b_recalibration.json
"""
import argparse
import io
import json
import sys
from pathlib import Path

import numpy as np
from sklearn.isotonic import IsotonicRegression

sys.path.insert(0, str(Path(__file__).resolve().parent))
import metrics as M  # noqa: E402

sys.stdout = io.TextIOWrapper(sys.stdout.buffer, encoding="utf-8")
ROOT = Path(__file__).resolve().parents[1]
ap = argparse.ArgumentParser()
ap.add_argument("--boot", type=int, default=2000)
ap.add_argument("--folds", type=int, default=10)
a = ap.parse_args()
SEED = 20261128

man = json.loads((ROOT / "run_manifest.json").read_text(encoding="utf-8"))
sets = json.loads((ROOT / man["sets_file"]).read_text(encoding="utf-8"))
runs = {r["name"]: r for r in man["runs"] if r["stage"] == "full" and ":conf_" in r["name"]}
pct = lambda x: None if x is None or np.isnan(x) else round(100 * float(x), 2)
rnd = lambda x: None if x is None or np.isnan(x) else round(float(x), 4)


def load(name):
    """ids, stated confidence (0-1), correct (0/1) for replies with a valid option and confidence;
    None if the run is not complete."""
    r = runs[name]
    ids = sets[r["set"]]
    by = M.load_run(ROOT / r["out"], ids)
    if len(by) < len(ids) or any(by[i].get("error") for i in ids):
        return None
    keep = [i for i in ids if by[i]["parsed_answer"] in M.LETTERS and by[i]["parsed_confidence"] is not None]
    p = np.array([by[i]["parsed_confidence"] / 100 for i in keep], float)
    y = np.array([by[i]["parsed_answer"] == by[i]["gold"] for i in keep], float)
    return keep, p, y


def fold_of(ids):
    """Fold number per question id; the same id always falls in the same fold."""
    order = sorted(set(ids))
    rng = np.random.default_rng(SEED)
    perm = rng.permutation(len(order))
    return {order[j]: int(k % a.folds) for k, j in enumerate(perm)}


def iso_fit(p, y):
    return IsotonicRegression(y_min=0.0, y_max=1.0, out_of_bounds="clip").fit(p, y)


def summary(q, y, with_ci=True):
    d = {"mean_confidence_pct": pct(q.mean()), "ece_pct": pct(M.ece(q, y)), "brier": rnd(M.brier(q, y)),
         "auroc": rnd(M.auroc(q, y)), "accuracy_at_coverage_50_pct": pct(M.selective_accuracy(q, y, 0.5)),
         "distinct_values": int(len(np.unique(np.round(q, 4))))}
    if with_ci:
        d["ece_ci95_pct"] = [pct(v) for v in M.bootstrap_ci(M.ece, [q, y], a.boot)]
        d["brier_ci95"] = [rnd(v) for v in M.bootstrap_ci(M.brier, [q, y], a.boot)]
    return d


out = {"settings": {"folds": a.folds, "seed": SEED, "bootstrap": a.boot}, "runs": {}, "transfer": {}}
data = {}
for name in runs:
    got = load(name)
    if got is None:
        continue
    ids, p, y = got
    data[name] = got
    f = fold_of(ids)
    fold = np.array([f[i] for i in ids])
    q_iso, q_val, q_const = np.zeros_like(p), np.zeros_like(p), np.zeros_like(p)
    for k in range(a.folds):
        tr, te = fold != k, fold == k
        q_iso[te] = iso_fit(p[tr], y[tr]).predict(p[te])
        table = {v: y[tr][p[tr] == v].mean() for v in np.unique(p[tr])}
        q_val[te] = [table.get(v, y[tr].mean()) for v in p[te]]
        q_const[te] = y[tr].mean()
    _, model, dataset = name.split(":")[0], runs[name]["model"], name.split(":")[1]
    out["runs"][name] = {
        "model": model, "dataset": dataset, "n_calibration": int(len(p)), "accuracy_pct": pct(y.mean()),
        "stated": summary(p, y), "isotonic_cv": summary(q_iso, y), "by_value_cv": summary(q_val, y),
        "constant_cv": {"brier": rnd(M.brier(q_const, y)), "ece_pct": pct(M.ece(q_const, y))},
        "ece_reduction_isotonic_pts": pct(M.ece(p, y) - M.ece(q_iso, y)),
        "brier_isotonic_minus_constant": rnd(M.brier(q_iso, y) - M.brier(q_const, y)),
    }

for tag in sorted({n.split(":")[-1] for n in data}):
    nb, ne, nq = f"full:paired_bn:conf_bn_v1:{tag}", f"full:paired_en:conf_en_v1:{tag}", f"full:banglamedqa:conf_bn_v1:{tag}"
    res = {}
    if nb in data and ne in data:
        f = fold_of(list(data[nb][0]) + list(data[ne][0]))
        for key, src, dst in (("en_to_bn", ne, nb), ("bn_to_en", nb, ne)):
            (si, sp, sy), (di, dp, dy) = data[src], data[dst]
            sf, df = np.array([f[i] for i in si]), np.array([f[i] for i in di])
            q = np.zeros_like(dp)
            for k in range(a.folds):
                q[df == k] = iso_fit(sp[sf != k], sy[sf != k]).predict(dp[df == k])
            res[key] = {"n_target": int(len(dp)), "target_accuracy_pct": pct(dy.mean()),
                        "target_stated": summary(dp, dy, with_ci=False), "target_after_transfer": summary(q, dy),
                        "target_recalibrated_in_own_language_ece_pct": out["runs"][dst]["isotonic_cv"]["ece_pct"]}
    if nq in data and nb in data:
        (_, sp, sy), (_, dp, dy) = data[nq], data[nb]
        q = iso_fit(sp, sy).predict(dp)
        res["native_bn_to_translated_bn"] = {
            "n_target": int(len(dp)), "target_accuracy_pct": pct(dy.mean()),
            "target_stated": summary(dp, dy, with_ci=False), "target_after_transfer": summary(q, dy),
            "target_recalibrated_in_own_language_ece_pct": out["runs"][nb]["isotonic_cv"]["ece_pct"]}
    if res:
        out["transfer"][tag] = {"model": runs[nb if nb in runs else nq]["model"], **res}

(ROOT / "results" / "stage6b_recalibration.json").write_text(json.dumps(out, indent=1), encoding="utf-8")
print(f"{'run':46} {'n':>5} {'acc':>6} | stated: conf {'ECE':>6} Brier AUROC | isotonic: conf {'ECE':>6} Brier AUROC | const Brier")
for name, r in out["runs"].items():
    s, i = r["stated"], r["isotonic_cv"]
    print(f"{name:46} {r['n_calibration']:>5} {r['accuracy_pct']:>6} | {s['mean_confidence_pct']:>6} {s['ece_pct']:>6} "
          f"{s['brier']:.3f} {s['auroc']:.3f} | {i['mean_confidence_pct']:>6} {i['ece_pct']:>6} {i['brier']:.3f} "
          f"{i['auroc']:.3f} | {r['constant_cv']['brier']:.3f}")
for tag, t in out["transfer"].items():
    for key, v in t.items():
        if isinstance(v, dict):
            print(f"transfer {tag} {key}: ECE stated {v['target_stated']['ece_pct']} -> after transfer "
                  f"{v['target_after_transfer']['ece_pct']} {v['target_after_transfer']['ece_ci95_pct']} "
                  f"(own-language recalibration {v['target_recalibrated_in_own_language_ece_pct']}); "
                  f"mean conf after {v['target_after_transfer']['mean_confidence_pct']}, accuracy {v['target_accuracy_pct']}")
