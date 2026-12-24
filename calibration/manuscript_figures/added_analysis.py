"""Added analyses for the npj Digital Medicine manuscript (figures 1, 4, 5, 6, 7 and the added
supplementary items). Nothing here changes a stored result of either study.

Reads (read only)
  D:/bangla-agreement-abstention/data/answers.csv            one row per question, model and language
  D:/bangla-agreement-abstention/results/*.json              stored results, used as a check
  D:/bangla-med-calibration/code/run_manifest.json, runs/    forced-answer replies (pilot sensitivity only)
  D:/bangla-med-calibration/code/data/processed/analysis_sets.json
  D:/bangla-med-calibration/code/results/stage1_audit.json, stage2_pairing.json, stage6_scores.json
Imports (read only) analyze.py, agreement.py, guarantee.py of the agreement study and metrics.py of
the calibration study, so every rule, bound and score is computed by the code that produced the paper.

Writes added_results.json and added_splits.json next to this script.

What it adds
  1. The 1,000 calibration/test splits of the paper (same generator and seed), now keeping every
     split: quartiles of test coverage, observed test error, and the same splits under the
     pre-specified fixed sequence without the skip of small levels.
  2. Bootstrap intervals (questions resampled) for the AUROC of agreement, stated confidence and
     token probability, and for the paired difference agreement minus confidence, with a two-sided
     bootstrap P value and Holm adjustment over the five models.
  3. Accuracy against coverage for each signal, the outcome of each question in the two languages,
     what confident wrong Bangla answers were in English, agree-and-wrong rates, the distribution of
     stated confidence.
  4. Sensitivity to the questions used in the prompt pilot (100 BanglaMedQA, 50 paired).

The script stops with an error if it does not reproduce the stored medians, AUROCs or scores.
Usage: python -I added_analysis.py
"""
import functools
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import rankdata

HERE = Path(__file__).resolve().parent
AGR = Path("D:/bangla-agreement-abstention")
CAL = Path("D:/bangla-med-calibration/code")
sys.path.insert(0, str(AGR / "code"))
sys.path.insert(0, str(CAL / "scripts"))
import agreement as A  # noqa: E402
import analyze as Z  # noqa: E402
import guarantee as G  # noqa: E402
import metrics as M  # noqa: E402

# same bound, cached: the 1,000 splits ask for the same (k, m, delta) many times
G.cp_upper = functools.lru_cache(maxsize=None)(G.cp_upper)

N_SPLITS = 1000
N_BOOT = 10000
BOOT_SEED = 20261224
ALPHAS = [str(a) for a in Z.ALPHAS]
TABLE_RULES = ["S2", "C_OssL", "T_Qwen", "S1_OssL", "S4", "S3", "CE_OssL"]
MAIN_RUNS = {  # forced-answer runs used in the main text (model -> manifest tag)
    "openai/gpt-oss-120b": "gpt-oss-120b", "gpt-oss:20b": "gpt-oss-20b-local", "qwen3.8:27b": "qwen3.8-27b-local",
    "gemma3:12b": "gemma3-12b", "llama3.1:8b": "llama3.1-8b"}


def q(v, probs=(0.05, 0.25, 0.5, 0.75, 0.95)):
    v = np.asarray(v, float)
    return [float(x) for x in np.quantile(v, probs)] if len(v) else [None] * len(probs)


def fast_auroc(score, ok):
    ok = np.asarray(ok, bool)
    n_pos, n_neg = int(ok.sum()), int((~ok).sum())
    if n_pos == 0 or n_neg == 0:
        return np.nan
    r = rankdata(score)
    return float((r[ok].sum() - n_pos * (n_pos + 1) / 2) / (n_pos * n_neg))


# ------------------------------------------------------------------ 1. splits
def run_splits(sel, n, n_splits=N_SPLITS, strict_too=True):
    """Same splits as analyze.main: one generator, seed SPLIT_SEED, one permutation per split."""
    rng = np.random.default_rng(Z.SPLIT_SEED)
    splits = [Z.split(n, rng) for _ in range(n_splits)]
    procs = {"reported": True, "strict": False} if strict_too else {"reported": True}
    out = {p: {name: {a: {"cov": [], "err": [], "cert": [], "viol": []} for a in ALPHAS} for name in sel}
           for p in procs}
    tabs = {p: [] for p in procs}
    for cal, test in splits:
        for p, skip in procs.items():
            tab = {}
            for name, s in sel.items():
                tab[name] = {}
                for a in Z.ALPHAS:
                    r = Z.certify(s, cal, test, a, skip_small=skip)
                    d = out[p][name][str(a)]
                    d["cov"].append(r["test_coverage"])
                    d["err"].append(r["test_error"] if r["certified"] else None)
                    d["cert"].append(bool(r["certified"]))
                    d["viol"].append(bool(r["certified"] and r["all_error"] is not None and r["all_error"] > a))
                    tab[name][str(a)] = r["test_coverage"]
            tabs[p].append(Z.cost_from(tab))
    return out, tabs


def summarise(raw, tabs):
    res = {}
    for p in raw:
        res[p] = {}
        for name, by_a in raw[p].items():
            res[p][name] = {}
            for a, d in by_a.items():
                err = [e for e in d["err"] if e is not None]
                cov = np.asarray(d["cov"], float)
                res[p][name][a] = {
                    "coverage_q05_q25_median_q75_q95": q(cov),
                    "share_certified": float(np.mean(d["cert"])),
                    "test_error_q05_q25_median_q75_q95": q(err),
                    "share_of_certified_splits_with_test_error_above_alpha":
                        float(np.mean([e > float(a) for e in err])) if err else None,
                    "share_all_data_error_above_alpha": float(np.mean(d["viol"])),
                    "n_certified_with_answers": len(err)}
    cost = {}
    for p, t in tabs.items():
        cost[p] = {}
        for a in ALPHAS:
            cost[p][a] = {
                "matched_cost_q25_median_q75": q([c[a]["matched_cost"] for c in t], (0.25, 0.5, 0.75)),
                "prespecified_cost_q25_median_q75": q([c[a]["cost"] for c in t], (0.25, 0.5, 0.75)),
                "recovered_q25_median_q75": q([c[a]["recovered"] for c in t], (0.25, 0.5, 0.75)),
                "best_bangla_only_coverage_median": float(np.median([c[a]["best_bangla_only_coverage"] for c in t])),
                "best_english_coverage_median": float(np.median([c[a]["best_english_coverage"] for c in t])),
                "best_translation_coverage_median": float(np.median([c[a]["best_translation_coverage"] for c in t])),
                "matched_by_rule_median": {r: float(np.median([c[a]["matched_by_rule"][r] for c in t]))
                                           for r in t[0][a]["matched_by_rule"]}}
    return res, cost


def check_against_stored(res, cost):
    stored = json.loads((AGR / "results" / "certified_splits.json").read_text())["selectors"]
    worst = 0.0
    for name, by_a in res["reported"].items():
        for a, d in by_a.items():
            s = stored[name][a]
            worst = max(worst, abs(d["coverage_q05_q25_median_q75_q95"][2] - s["median_test_coverage"]),
                        abs(d["share_certified"] - s["share_certified"]),
                        abs(d["share_all_data_error_above_alpha"] - s["share_all_data_error_above_alpha"]))
    sc = json.loads((AGR / "results" / "abstention_cost.json").read_text())["splits_median"]
    for a in ALPHAS:
        worst = max(worst, abs(cost["reported"][a]["matched_cost_q25_median_q75"][1] - sc[a]["matched_cost"]),
                    abs(cost["reported"][a]["prespecified_cost_q25_median_q75"][1] - sc[a]["cost"]),
                    abs(cost["reported"][a]["recovered_q25_median_q75"][1] - sc[a]["recovered"]))
    if worst > 1e-9:
        raise SystemExit(f"split run does not reproduce the stored results (largest difference {worst})")
    return worst


# ------------------------------------------------------------------ 2. AUROC intervals
def auroc_intervals(w, sel):
    gold = w["gold"].to_numpy(object)
    stored = json.loads((AGR / "results" / "selection.json").read_text())["selectors"]
    rng = np.random.default_rng(BOOT_SEED)
    idx = rng.integers(0, len(w), (N_BOOT, len(w)))
    out, pvals = {}, {}
    for m in Z.MODELS:
        k = Z.SHORT[m]
        ok = A.correct(w[f"ans_{m}_bn"].to_numpy(object), gold)
        sig = {"agreement": sel[f"S1_{k}"]["answered"].astype(float),
               "confidence": np.nan_to_num(w[f"conf_{m}_bn"].to_numpy(float), nan=-1.0)}
        if f"T_{k}" in sel:
            sig["tokprob"] = sel[f"T_{k}"]["score"]
        point = {s: fast_auroc(v, ok) for s, v in sig.items()}
        for s, key in (("agreement", "auroc_agreement"), ("confidence", "auroc_confidence"), ("tokprob", "auroc_tokprob")):
            if s in point and abs(point[s] - stored[f"S1_{k}"][key]) > 1e-9:
                raise SystemExit(f"AUROC of {s} for {m} does not match selection.json")
        boot = {s: np.array([fast_auroc(v[i], ok[i]) for i in idx]) for s, v in sig.items()}
        row = {s: {"auroc": point[s], "ci95": q(boot[s][~np.isnan(boot[s])], (0.025, 0.975))} for s in sig}
        for other in ("confidence", "tokprob"):
            if other not in sig:
                continue
            d = boot["agreement"] - boot[other]
            d = d[~np.isnan(d)]
            p = 2 * min(float(np.mean(d <= 0)), float(np.mean(d >= 0)))
            p = min(1.0, max(p, 1.0 / (len(d) + 1)))  # a bootstrap of B draws cannot show less than 1/(B+1)
            row[f"agreement_minus_{other}"] = {"difference": point["agreement"] - point[other],
                                               "ci95": q(d, (0.025, 0.975)), "p_bootstrap": p,
                                               "p_is_floor": bool(p <= 1.0 / (len(d) + 1) + 1e-15)}
        pvals[k] = row["agreement_minus_confidence"]["p_bootstrap"]
        out[k] = row
    # Holm over the five agreement-against-confidence comparisons (one per model)
    order = sorted(pvals, key=pvals.get)
    adj, running = {}, 0.0
    for i, k in enumerate(order):
        running = max(running, min(1.0, (len(order) - i) * pvals[k]))
        adj[k] = running
    for k in out:
        out[k]["agreement_minus_confidence"]["p_holm"] = adj[k]
    return out


# ------------------------------------------------------------------ 3. descriptive items
def curves(w, sel):
    gold = w["gold"].to_numpy(object)
    grid = [round(c / 50, 2) for c in range(1, 51)]
    out = {"coverage_grid": grid, "models": {}, "votes": {}}
    for m in Z.MODELS:
        k = Z.SHORT[m]
        ok = A.correct(w[f"ans_{m}_bn"].to_numpy(object), gold)
        conf = np.nan_to_num(w[f"conf_{m}_bn"].to_numpy(float), nan=-1.0)
        s1 = sel[f"S1_{k}"]["answered"]
        row = {"bangla_accuracy": float(ok.mean()),
               "confidence": [Z.acc_at_coverage(conf, ok, c) for c in grid],
               "agreement_point": [float(s1.mean()), float(ok[s1].mean())],
               "confidence_distinct_values": int(len(np.unique(conf)))}
        if f"T_{k}" in sel:
            row["tokprob"] = [Z.acc_at_coverage(sel[f"T_{k}"]["score"], ok, c) for c in grid]
        out["models"][k] = row
    for name in ("S2", "S3", "S4"):
        s = sel[name]
        ok = ~s["errors"]
        out["votes"][name] = [{"level": lv, "coverage": float((s["score"] >= lv).mean()),
                               "accuracy": float(ok[s["score"] >= lv].mean()) if (s["score"] >= lv).any() else None,
                               "n_answered": int((s["score"] >= lv).sum()),
                               "n_wrong": int((s["errors"] & (s["score"] >= lv)).sum())} for lv in s["levels"]]
    return out


def outcomes(w, sel):
    gold = w["gold"].to_numpy(object)
    out, pooled = {}, {"n": 0, "right_in_english": 0, "same_wrong_option": 0, "different_wrong_option": 0}
    for m in Z.MODELS:
        k = Z.SHORT[m]
        bn, en = w[f"ans_{m}_bn"].to_numpy(object), w[f"ans_{m}_en"].to_numpy(object)
        ok_bn, ok_en = A.correct(bn, gold), A.correct(en, gold)
        conf = w[f"conf_{m}_bn"].to_numpy(float)
        cw = (bn != "") & ~ok_bn & (conf >= 90)  # valid Bangla answer, wrong, stated confidence of 90 or higher
        same = cw & ~ok_en & (en == bn)
        agree = sel[f"S1_{k}"]["answered"]
        row = {"both_right": int((ok_en & ok_bn).sum()), "right_in_english_only": int((ok_en & ~ok_bn).sum()),
               "right_in_bangla_only": int((~ok_en & ok_bn).sum()), "both_wrong": int((~ok_en & ~ok_bn).sum()),
               "confident_wrong": {"n": int(cw.sum()), "right_in_english": int((cw & ok_en).sum()),
                                   "same_wrong_option": int(same.sum()),
                                   "different_wrong_option": int((cw & ~ok_en & ~same).sum())},
               "agree": int(agree.sum()), "agree_and_wrong": int((agree & ~ok_bn).sum()),
               "agree_and_wrong_share_of_all": float((agree & ~ok_bn).mean()),
               "agree_and_wrong_with_confidence_90_plus": int((agree & ~ok_bn & (conf >= 90)).sum()),
               "confidence_counts": {lg: {str(int(v)): int(c) for v, c in zip(*np.unique(
                   w[f"conf_{m}_{lg}"].dropna().to_numpy(float), return_counts=True))} for lg in ("bn", "en")}}
        for key in pooled:
            pooled[key] += row["confident_wrong"][key]
        out[k] = row
    s4 = sel["S4"]
    unanimous = s4["score"] >= 10
    out["all_ten_unanimous"] = {"n": int(unanimous.sum()), "wrong": int((unanimous & s4["errors"]).sum())}
    out["confident_wrong_pooled"] = pooled
    return out


# ------------------------------------------------------------------ 4. prompt-pilot sensitivity
def score_run(recs):
    ans = [r["parsed_answer"] for r in recs]
    correct = np.array([x in M.LETTERS and x == r["gold"] for x, r in zip(ans, recs)], float)
    answered = np.array([x in M.LETTERS for x in ans], bool)
    conf = np.array([np.nan if r["parsed_confidence"] is None else r["parsed_confidence"] / 100 for r in recs], float)
    cal = answered & ~np.isnan(conf)
    return {"n": len(recs), "accuracy_pct": 100 * float(correct.mean()),
            "mean_confidence_pct": 100 * float(conf[cal].mean()), "ece_pct": 100 * M.ece(conf[cal], correct[cal]),
            "auroc": M.auroc(conf[cal], correct[cal])}


def pilot_sensitivity(w):
    sets = json.loads((CAL / "data" / "processed" / "analysis_sets.json").read_text(encoding="utf-8"))
    man = json.loads((CAL / "run_manifest.json").read_text(encoding="utf-8"))
    stored = json.loads((CAL / "results" / "stage6_scores.json").read_text(encoding="utf-8"))
    pilots = {"banglamedqa": set(sets["pilot_banglamedqa_100"]), "paired_bn": set(sets["pilot_paired_50"]),
              "paired_en": set(sets["pilot_paired_50"])}
    out = {"pilot_sizes": {"banglamedqa": len(pilots["banglamedqa"]), "paired": len(pilots["paired_bn"])},
           "calibration": {}}
    worst = {"accuracy_pct": 0.0, "mean_confidence_pct": 0.0, "ece_pct": 0.0, "auroc": 0.0}
    for r in man["runs"]:
        if r["stage"] != "full" or "/conf_" not in r["prompt"]:
            continue
        tag = r["name"].split(":")[-1]
        if tag not in MAIN_RUNS.values():
            continue
        dataset = r["name"].split(":")[1]
        ids = sets[r["set"]]
        by_id = M.load_run(CAL / r["out"], ids)
        full = score_run([by_id[i] for i in ids if i in by_id])
        st = stored[r["name"]]
        if (abs(full["accuracy_pct"] - st["accuracy_pct"]) > 0.006 or abs(full["ece_pct"] - st["ece_pct"]) > 0.006
                or abs(full["auroc"] - st["auroc"]) > 0.00006 or full["n"] != st["n"]):
            raise SystemExit(f"{r['name']}: scores do not match stage6_scores.json")
        rest = score_run([by_id[i] for i in ids if i in by_id and i not in pilots[dataset]])
        out["calibration"][r["name"]] = {"all_questions": full, "without_pilot_questions": rest}
        for key in worst:
            worst[key] = max(worst[key], abs(full[key] - rest[key]))
    out["largest_absolute_change"] = worst
    # agreement analysis and certification without the 50 paired pilot questions
    keep = ~w.index.isin(pilots["paired_bn"])
    w2 = w[keep]
    sel2 = Z.build_selectors(w2)
    gold = w2["gold"].to_numpy(object)
    ag = {}
    for m in Z.MODELS:
        k = Z.SHORT[m]
        ok = A.correct(w2[f"ans_{m}_bn"].to_numpy(object), gold)
        ag[k] = {"auroc_agreement": fast_auroc(sel2[f"S1_{k}"]["answered"].astype(float), ok),
                 "auroc_confidence": fast_auroc(np.nan_to_num(w2[f"conf_{m}_bn"].to_numpy(float), nan=-1.0), ok)}
    raw, tabs = run_splits(sel2, len(w2), strict_too=False)
    res, cost = summarise(raw, tabs)
    out["agreement_without_pilot"] = {"n_questions": int(len(w2)), "n_calibration": Z.N_CAL,
                                      "n_test": int(len(w2) - Z.N_CAL), "auroc": ag,
                                      "certified": {name: {a: {"median_coverage": res["reported"][name][a]["coverage_q05_q25_median_q75_q95"][2],
                                                               "share_certified": res["reported"][name][a]["share_certified"]}
                                                           for a in ALPHAS} for name in TABLE_RULES},
                                      "matched_cost_median": {a: cost["reported"][a]["matched_cost_q25_median_q75"][1] for a in ALPHAS}}
    return out


def main():
    df = pd.read_csv(AGR / "data" / "answers.csv", keep_default_na=False, dtype={"answer": str})
    w = A.wide(df)
    n = len(w)
    sel = Z.build_selectors(w)

    raw, tabs = run_splits(sel, n)
    res, cost = summarise(raw, tabs)
    worst = check_against_stored(res, cost)
    print("splits reproduce the stored medians, certified shares and costs; largest difference", worst)

    desc = outcomes(w, sel)
    print("confident wrong Bangla answers, pooled:", desc["confident_wrong_pooled"])

    audit = json.loads((CAL / "results" / "stage1_audit.json").read_text(encoding="utf-8"))
    pairing = json.loads((CAL / "results" / "stage2_pairing.json").read_text(encoding="utf-8"))
    flow = {"banglamedqa_rows": audit["banglamedqa"]["raw_rows"],
            "banglamedqa_distinct": audit["banglamedqa"]["distinct_items_question_plus_options"],
            "banglamedqa_repeated_rows": audit["banglamedqa"]["flag_counts"]["duplicate_of_earlier_row"],
            "banglamedqa_usable": audit["banglamedqa"]["rows_usable_scorable_and_deduplicated"],
            "translated_rows": pairing["bangla_rows"], "verified_pairs": pairing["verified_pairs"],
            "paired_usable": pairing["verified_pairs_with_usable_bangla_item"],
            "english_pool": sum(pairing["english_pool"].values()),
            "pairs_from_training_split": pairing["verified_by_source_split"]["Train"],
            "pairs_from_test_split": pairing["verified_by_source_split"]["Test"],
            "n_models": len(Z.MODELS), "n_calibration": Z.N_CAL, "n_test": n - Z.N_CAL, "n_splits": N_SPLITS,
            "delta": Z.DELTA, "alphas": Z.ALPHAS}

    results = {
        "meta": {"n_questions": n, "n_splits": N_SPLITS, "split_seed": Z.SPLIT_SEED, "n_calibration": Z.N_CAL,
                 "delta": Z.DELTA, "alphas": Z.ALPHAS, "n_boot": N_BOOT, "boot_seed": BOOT_SEED,
                 "reproduction_largest_difference": worst,
                 "note": "reported = fixed sequence with the skip of levels too small to certify; "
                         "strict = pre-specified fixed sequence without the skip"},
        "skip_values_min_answered": {a: G.min_answered(float(a), Z.DELTA) for a in ALPHAS},
        "flow": flow,
        "splits": res, "cost": cost,
        "auroc": auroc_intervals(w, sel),
        "curves": curves(w, sel),
        "outcomes": desc,
        "pilot_sensitivity": pilot_sensitivity(w),
    }
    (HERE / "added_results.json").write_text(json.dumps(results, indent=1), encoding="utf-8")
    keep = {p: {name: {a: {"cov": raw[p][name][a]["cov"], "err": raw[p][name][a]["err"]} for a in ALPHAS}
                for name in TABLE_RULES} for p in raw}
    (HERE / "added_splits.json").write_text(json.dumps(keep), encoding="utf-8")
    print("wrote added_results.json, added_splits.json")


if __name__ == "__main__":
    main()
