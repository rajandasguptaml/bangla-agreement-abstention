"""Paper 5 analysis: selection quality, certified abstention rules, Bangla abstention cost.

Reads data/answers.csv (code/export_answers.py). Writes results/selection.json,
results/certified_primary.json, results/certified_splits.json, results/abstention_cost.json.
Settings are fixed in docs/superpowers/specs/2026-12-21-agreement-abstention-design.md (and the
deviation in DECISIONS.md, D2: plurality ties broken by a fixed model order, not by calibration labels).

Usage: python -I code/analyze.py [--splits 1000]
"""
import argparse
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.metrics import roc_auc_score

sys.path.insert(0, str(Path(__file__).resolve().parent))  # run with python -I
import agreement as A  # noqa: E402
import guarantee as G  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
MODELS = ["openai/gpt-oss-120b", "qwen3.8:27b", "gpt-oss:20b", "gemma3:12b", "llama3.1:8b"]  # = tie-break order (size)
SHORT = {"openai/gpt-oss-120b": "OssL", "qwen3.8:27b": "Qwen", "gpt-oss:20b": "OssS", "gemma3:12b": "Gemma",
         "llama3.1:8b": "Llama"}
DELTA = 0.10
ALPHAS = [0.05, 0.10, 0.15, 0.20]
CONF_LEVELS = [50, 60, 70, 80, 90, 95, 100]
TOK_LEVELS = [0.5, 0.6, 0.7, 0.8, 0.9, 0.95, 0.99]
PRIMARY_SEED, SPLIT_SEED, N_CAL = 20261221, 20261222, 500


def build_selectors(w, models=MODELS):
    """name -> dict(kind, setting, answer, and answered (fixed) or score + levels (threshold))."""
    gold = w["gold"].to_numpy(object)
    sel = {}
    for m in models:
        answered, answer = A.same_model(w, m)
        sel[f"S1_{SHORT.get(m, m)}"] = {"kind": "fixed", "setting": "translation", "answered": answered,
                                        "answer": answer}
    for name, langs, setting in (("S2", ["bn"], "bangla_only"), ("S3", ["en"], "english"),
                                 ("S4", ["bn", "en"], "translation")):
        score, answer = A.plurality(w, models, langs, rank=models)
        sel[name] = {"kind": "threshold", "setting": setting, "score": score.astype(float), "answer": answer,
                     "levels": list(range(1, len(models) * len(langs) + 1))}
    for m in models:
        ans = w[f"ans_{m}_bn"].to_numpy(object)
        conf = w[f"conf_{m}_bn"].to_numpy(float)
        sel[f"C_{SHORT.get(m, m)}"] = {"kind": "threshold", "setting": "bangla_only",
                                       "score": np.where(np.isnan(conf), -1.0, conf), "answer": ans,
                                       "levels": CONF_LEVELS}
        # English counterpart, for the matched cost (DECISIONS.md, D4)
        ans_en = w[f"ans_{m}_en"].to_numpy(object)
        conf_en = w[f"conf_{m}_en"].to_numpy(float)
        sel[f"CE_{SHORT.get(m, m)}"] = {"kind": "threshold", "setting": "english",
                                        "score": np.where(np.isnan(conf_en), -1.0, conf_en), "answer": ans_en,
                                        "levels": CONF_LEVELS}
        tok = w[f"tok_{m}_bn"].to_numpy(float)
        if np.isfinite(tok).sum() > 0.9 * len(tok):  # token probabilities recorded for this model
            sel[f"T_{SHORT.get(m, m)}"] = {"kind": "threshold", "setting": "bangla_only_tokprob",
                                           "score": np.where(np.isnan(tok), -1.0, tok), "answer": ans,
                                           "levels": TOK_LEVELS}
    for s in sel.values():
        s["errors"] = ~A.correct(s["answer"], gold)
    return sel


def answered_mask(s, level=None):
    return s["answered"] if s["kind"] == "fixed" else s["score"] >= level


def certify(s, cal, test, alpha, delta=DELTA, skip_small=True):
    """Certify on the calibration indices, evaluate on the test indices."""
    if s["kind"] == "fixed":
        r = G.fixed_rule(s["errors"][cal], s["answered"][cal], delta)
        ok, level = r["bound"] <= alpha, None
    else:
        r = G.fixed_sequence(s["levels"], s["score"][cal], s["errors"][cal], alpha, delta, skip_small)
        ok, level = r["level"] is not None, r["level"]
    out = {"certified": bool(ok), "level": level, "cal_m": r["m"], "cal_k": r["k"], "cal_bound": r["bound"],
           "test_coverage": 0.0, "test_error": None, "all_error": None}
    if ok:
        mask = answered_mask(s, level)
        mt = mask[test]
        out["test_coverage"] = float(mt.mean())
        out["test_error"] = float(s["errors"][test][mt].mean()) if mt.any() else None
        out["all_error"] = float(s["errors"][mask].mean()) if mask.any() else None
    return out


def split(n, rng):
    perm = rng.permutation(n)
    return np.sort(perm[:N_CAL]), np.sort(perm[N_CAL:])


def auroc(score, ok):
    ok = np.asarray(ok, int)
    return None if ok.min() == ok.max() else float(roc_auc_score(ok, score))


def acc_at_coverage(score, ok, cov):
    """Accuracy of the top `cov` share by score, ties at the cut resolved in expectation."""
    score, ok = np.asarray(score, float), np.asarray(ok, float)
    k = cov * len(score)
    order = np.sort(np.unique(score))[::-1]
    taken, correct = 0.0, 0.0
    for v in order:
        m = score == v
        n = m.sum()
        if taken + n <= k:
            taken, correct = taken + n, correct + ok[m].sum()
        else:
            frac = (k - taken) / n
            taken, correct = k, correct + frac * ok[m].sum()
            break
    return float(correct / taken) if taken else None


def selection_quality(w, sel):
    gold = w["gold"].to_numpy(object)
    out = {}
    for m in MODELS:
        s = sel[f"S1_{SHORT[m]}"]
        bn = w[f"ans_{m}_bn"].to_numpy(object)
        ok = A.correct(bn, gold)
        conf = np.nan_to_num(w[f"conf_{m}_bn"].to_numpy(float), nan=-1.0)
        cov = float(s["answered"].mean())
        row = {"coverage": cov, "accuracy_when_agree": float(ok[s["answered"]].mean()),
               "accuracy_when_disagree_bangla": float(ok[~s["answered"]].mean()),
               "bangla_accuracy": float(ok.mean()), "confidence_accuracy_same_coverage": acc_at_coverage(conf, ok, cov),
               "auroc_agreement": auroc(s["answered"].astype(float), ok), "auroc_confidence": auroc(conf, ok)}
        tk = f"T_{SHORT[m]}"
        if tk in sel:
            row["tokprob_accuracy_same_coverage"] = acc_at_coverage(sel[tk]["score"], ok, cov)
            row["auroc_tokprob"] = auroc(sel[tk]["score"], ok)
        out[f"S1_{SHORT[m]}"] = row
    for name in ("S2", "S3", "S4"):
        s = sel[name]
        ok = ~s["errors"]
        out[name] = {"plurality_accuracy": float(ok.mean()), "auroc_score": auroc(s["score"], ok),
                     "by_level": {str(lv): {"coverage": float((s["score"] >= lv).mean()),
                                            "accuracy": float(ok[s["score"] >= lv].mean()) if (s["score"] >= lv).any() else None}
                                  for lv in s["levels"]}}
    return out


def cost_from(table):
    """table: selector -> alpha -> coverage. Bangla abstention cost per alpha.

    cost / recovered: as pre-specified (English reference = S3 only).
    matched_cost: best English selector (S3 and English confidence CE_*) minus best Bangla-only selector
    (S2 and Bangla confidence C_*), so both sides choose from the same kinds of rule (D4).
    matched_by_rule: English minus Bangla coverage for each rule kind separately (plurality, each model's confidence)."""
    res = {}
    for a in map(str, ALPHAS):
        bn_only = {k: v[a] for k, v in table.items() if k == "S2" or k.startswith("C_")}
        en_only = {k: v[a] for k, v in table.items() if k == "S3" or k.startswith("CE_")}
        trans = {k: v[a] for k, v in table.items() if k == "S4" or k.startswith("S1_")}
        best_bn = max(bn_only, key=bn_only.get)
        best_en = max(en_only, key=en_only.get)
        best_tr = max(trans, key=trans.get)
        by_rule = {"plurality": table["S3"][a] - table["S2"][a]}
        by_rule.update({k[2:]: table["CE_" + k[2:]][a] - v[a] for k, v in table.items() if k.startswith("C_")})
        res[a] = {"english_S3": table["S3"][a], "best_bangla_only": best_bn, "best_bangla_only_coverage": bn_only[best_bn],
                  "best_translation": best_tr, "best_translation_coverage": trans[best_tr],
                  "cost": table["S3"][a] - bn_only[best_bn], "recovered": trans[best_tr] - bn_only[best_bn],
                  "best_english": best_en, "best_english_coverage": en_only[best_en],
                  "matched_cost": en_only[best_en] - bn_only[best_bn], "matched_by_rule": by_rule}
    return res


def main(n_splits):
    df = pd.read_csv(ROOT / "data" / "answers.csv", keep_default_na=False, dtype={"answer": str})
    w = A.wide(df)
    n = len(w)
    sel = build_selectors(w)
    res = ROOT / "results"
    res.mkdir(exist_ok=True)
    meta = {"n_questions": n, "delta": DELTA, "alphas": ALPHAS, "n_calibration": N_CAL, "models": MODELS}

    (res / "selection.json").write_text(json.dumps({**meta, "selectors": selection_quality(w, sel)}, indent=1))

    cal, test = split(n, np.random.default_rng(PRIMARY_SEED))
    prim = {name: {str(a): certify(s, cal, test, a) for a in ALPHAS} for name, s in sel.items()}
    for name, s in sel.items():
        prim[name]["setting"] = s["setting"]
    strict = {name: {str(a): certify(s, cal, test, a, skip_small=False) for a in ALPHAS}
              for name, s in sel.items() if s["kind"] == "threshold"}
    (res / "certified_primary_strict_sequence.json").write_text(json.dumps(
        {**meta, "seed": PRIMARY_SEED, "note": "sensitivity: fixed sequence without skipping levels too small to certify (D3)",
         "selectors": strict}, indent=1))
    (res / "certified_primary.json").write_text(json.dumps({**meta, "seed": PRIMARY_SEED, "selectors": prim}, indent=1))

    rng = np.random.default_rng(SPLIT_SEED)
    cov = {name: {str(a): [] for a in ALPHAS} for name in sel}
    err = {name: {str(a): [] for a in ALPHAS} for name in sel}
    viol = {name: {str(a): 0 for a in ALPHAS} for name in sel}
    cert = {name: {str(a): 0 for a in ALPHAS} for name in sel}
    costs = []
    for _ in range(n_splits):
        cal, test = split(n, rng)
        tab = {}
        for name, s in sel.items():
            tab[name] = {}
            for a in ALPHAS:
                r = certify(s, cal, test, a)
                k = str(a)
                tab[name][k] = r["test_coverage"]
                cov[name][k].append(r["test_coverage"])
                if r["certified"]:
                    cert[name][k] += 1
                    if r["test_error"] is not None:
                        err[name][k].append(r["test_error"])
                    if r["all_error"] is not None and r["all_error"] > a:
                        viol[name][k] += 1
        costs.append(cost_from(tab))
    summ = {name: {k: {"median_test_coverage": float(np.median(cov[name][k])),
                       "median_test_error_when_certified": float(np.median(err[name][k])) if err[name][k] else None,
                       "share_certified": cert[name][k] / n_splits,
                       "share_all_data_error_above_alpha": viol[name][k] / n_splits}
                   for k in map(str, ALPHAS)} | {"setting": sel[name]["setting"]} for name in sel}
    (res / "certified_splits.json").write_text(json.dumps({**meta, "seed": SPLIT_SEED, "n_splits": n_splits,
                                                           "selectors": summ}, indent=1))

    prim_cov = {name: {str(a): prim[name][str(a)]["test_coverage"] for a in ALPHAS} for name in sel}
    cost = {"primary_split": cost_from(prim_cov),
            "splits_median": {a: {"cost": float(np.median([c[a]["cost"] for c in costs])),
                                  "matched_cost": float(np.median([c[a]["matched_cost"] for c in costs])),
                                  "best_english_coverage": float(np.median([c[a]["best_english_coverage"] for c in costs])),
                                  "matched_by_rule": {r: float(np.median([c[a]["matched_by_rule"][r] for c in costs]))
                                                      for r in costs[0][a]["matched_by_rule"]},
                                  "recovered": float(np.median([c[a]["recovered"] for c in costs])),
                                  "english_S3": float(np.median([c[a]["english_S3"] for c in costs])),
                                  "best_bangla_only_coverage": float(np.median([c[a]["best_bangla_only_coverage"] for c in costs])),
                                  "best_translation_coverage": float(np.median([c[a]["best_translation_coverage"] for c in costs]))}
                              for a in map(str, ALPHAS)}}
    (res / "abstention_cost.json").write_text(json.dumps({**meta, **cost}, indent=1))
    print("wrote", ", ".join(p.name for p in sorted(res.glob("*.json"))))


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--splits", type=int, default=1000)
    main(ap.parse_args().splits)
