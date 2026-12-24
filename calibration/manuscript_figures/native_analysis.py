"""Two analyses added on 2026-12-24 after the main analysis (neither was pre-specified).

1. Certification of the Bangla-only rules on the 684 BanglaMedQA questions, which were written in
   Bangla and involve no translation: stated confidence of each model, token probability where it
   was recorded, and the vote of the five Bangla answers. Same bound, same delta, same targets and
   the same number of calibration questions (500) as on the paired questions; the remaining 184
   questions are the test set. A second run uses an even split (342 / 342).
2. The English-Bangla accuracy gap on the 1,001 paired questions by third of the pairing
   similarity (cosine similarity of multilingual-e5-small embeddings of the Bangla question and
   its English original), as an automated stand-in for translation closeness.

Reads the calibration study's run files and the agreement study's answers.csv read-only and stops
if the native accuracies differ from the stored scores. Writes native_results.json.
Usage: python -I native_analysis.py
"""
import functools
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import spearmanr

HERE = Path(__file__).resolve().parent
AGR = Path("D:/bangla-agreement-abstention")
CAL = Path("D:/bangla-med-calibration/code")
sys.path.insert(0, str(AGR / "code"))
import agreement as A  # noqa: E402
import analyze as Z  # noqa: E402
import export_answers as X  # noqa: E402
import guarantee as G  # noqa: E402

G.cp_upper = functools.lru_cache(maxsize=None)(G.cp_upper)

N_SPLITS = 1000
NATIVE_SPLIT_SEED = 20261225
BOOT_SEED = 20261226
N_BOOT = 10000
ALPHAS = [str(a) for a in Z.ALPHAS]
DESIGNS = {"cal500": 500, "even": 342}


def q3(v):
    return [float(x) for x in np.quantile(np.asarray(v, float), (0.25, 0.5, 0.75))]


def native_frame():
    man = json.loads((CAL / "run_manifest.json").read_text(encoding="utf-8"))
    sets = json.loads((CAL / man["sets_file"]).read_text(encoding="utf-8"))
    stored = json.loads((CAL / "results" / "stage6_scores.json").read_text(encoding="utf-8"))
    ids = sets["banglamedqa_main"]
    w = pd.DataFrame(index=pd.Index(ids, name="id"))
    info = {}
    for m in Z.MODELS:
        runs = [r for r in man["runs"] if r["stage"] == "full" and r["model"] == m
                and r["name"].split(":")[1:3] == ["banglamedqa", "conf_bn_v1"]]
        if len(runs) != 1:
            raise SystemExit(f"{m}: expected one native forced-answer run, found {len(runs)}")
        r = runs[0]
        recs = X.first_valid(CAL / r["out"], ids)
        if len(recs) != len(ids):
            raise SystemExit(f"incomplete run {r['out']}: {len(recs)} of {len(ids)}")
        second = {}
        if m in X.SECOND_RUN:
            f = CAL / "runs" / X.SECOND_RUN[m].format(ds="banglamedqa", prompt="conf_bn_v1")
            second = X.first_valid(f, ids) if f.exists() else {}
        ans, conf, tok, gold = [], [], [], []
        for i in ids:
            x = recs[i]
            a = x.get("parsed_answer") if x.get("parsed_answer") in X.LETTERS else ""
            c = x.get("parsed_confidence") if a else None
            src = x
            if m in X.SECOND_RUN:
                y = second.get(i)
                src = y if (y is not None and y.get("parsed_answer") == a) else {}
            tp = X.token_probability(src) if a and src else None
            ans.append(a)
            conf.append(np.nan if c is None else float(c))
            tok.append(np.nan if tp is None else float(tp))
            gold.append(x["gold"])
        w[f"ans_{m}_bn"], w[f"conf_{m}_bn"], w[f"tok_{m}_bn"] = ans, conf, tok
        if "gold" in w and list(w["gold"]) != gold:
            raise SystemExit("gold answers differ between runs")
        w["gold"] = gold
        acc = 100 * float(A.correct(np.array(ans, object), np.array(gold, object)).mean())
        st = stored[r["name"]]
        if abs(acc - st["accuracy_pct"]) > 0.006 or st["n"] != len(ids):
            raise SystemExit(f"{r['name']}: accuracy {acc:.3f} differs from stored {st['accuracy_pct']}")
        info[Z.SHORT[m]] = {"run": r["name"], "accuracy_pct": acc,
                            "answers_with_confidence": int(np.isfinite(conf).sum()),
                            "answers_with_token_probability": int(np.isfinite(tok).sum())}
    return w, info


def native_selectors(w):
    gold = w["gold"].to_numpy(object)
    sel = {}
    score, answer = A.plurality(w, Z.MODELS, ["bn"], rank=Z.MODELS)
    sel["S2"] = {"kind": "threshold", "score": score.astype(float), "answer": answer,
                 "levels": list(range(1, len(Z.MODELS) + 1))}
    for m in Z.MODELS:
        k = Z.SHORT[m]
        ans = w[f"ans_{m}_bn"].to_numpy(object)
        conf = w[f"conf_{m}_bn"].to_numpy(float)
        sel[f"C_{k}"] = {"kind": "threshold", "score": np.where(np.isnan(conf), -1.0, conf), "answer": ans,
                         "levels": Z.CONF_LEVELS}
        tok = w[f"tok_{m}_bn"].to_numpy(float)
        if np.isfinite(tok).sum() > 0.9 * len(tok):
            sel[f"T_{k}"] = {"kind": "threshold", "score": np.where(np.isnan(tok), -1.0, tok), "answer": ans,
                             "levels": Z.TOK_LEVELS}
    for s in sel.values():
        s["errors"] = ~A.correct(s["answer"], gold)
    return sel


def certify_native(sel, n, n_cal):
    rng = np.random.default_rng(NATIVE_SPLIT_SEED)
    out = {p: {name: {a: {"cov": [], "err": [], "cert": []} for a in ALPHAS} for name in sel}
           for p in ("reported", "strict")}
    for _ in range(N_SPLITS):
        perm = rng.permutation(n)
        cal, test = np.sort(perm[:n_cal]), np.sort(perm[n_cal:])
        for p, skip in (("reported", True), ("strict", False)):
            for name, s in sel.items():
                for a in Z.ALPHAS:
                    r = Z.certify(s, cal, test, a, skip_small=skip)
                    d = out[p][name][str(a)]
                    d["cov"].append(r["test_coverage"])
                    d["cert"].append(bool(r["certified"]))
                    d["err"].append(r["test_error"] if r["certified"] and r["test_error"] is not None else None)
    res = {}
    for p in out:
        res[p] = {}
        for name in sel:
            res[p][name] = {}
            for a in ALPHAS:
                d = out[p][name][a]
                err = [e for e in d["err"] if e is not None]
                res[p][name][a] = {"coverage_q25_median_q75": q3(d["cov"]),
                                   "share_certified": float(np.mean(d["cert"])),
                                   "test_error_median": float(np.median(err)) if err else None,
                                   "share_of_certified_splits_with_test_error_above_alpha":
                                       float(np.mean(np.array(err) > float(a))) if err else None}
    return res


def similarity_check():
    w = A.wide(pd.read_csv(AGR / "data" / "answers.csv", dtype=str, keep_default_na=False))
    sim = {}
    with open(CAL / "data" / "processed" / "pairs_mmedbench.jsonl", encoding="utf-8") as f:
        for line in f:
            if line.strip():
                r = json.loads(line)
                sim[r["id"]] = float(r["sim"])
    missing = [i for i in w.index if i not in sim]
    if missing:
        raise SystemExit(f"{len(missing)} paired questions have no similarity value")
    s = np.array([sim[i] for i in w.index])
    order = np.argsort(np.argsort(s, kind="stable"), kind="stable")
    third = np.minimum(3 * order // len(s), 2)  # 0 = lowest similarity
    gold = w["gold"].to_numpy(object)
    en = np.stack([A.correct(w[f"ans_{m}_en"].to_numpy(object), gold) for m in Z.MODELS]).astype(float)
    bn = np.stack([A.correct(w[f"ans_{m}_bn"].to_numpy(object), gold) for m in Z.MODELS]).astype(float)
    agree = np.stack([(w[f"ans_{m}_en"].to_numpy(object) == w[f"ans_{m}_bn"].to_numpy(object))
                      & (w[f"ans_{m}_bn"].to_numpy(object) != "") for m in Z.MODELS]).astype(float)
    out = {"embedding_model": "intfloat/multilingual-e5-small", "n": int(len(s)),
           "similarity_range": [float(s.min()), float(s.max())], "thirds": [], "models": {}}
    for t in range(3):
        mk = third == t
        out["thirds"].append({"n": int(mk.sum()), "similarity_min": float(s[mk].min()),
                              "similarity_max": float(s[mk].max()),
                              "accuracy_en_pct": 100 * float(en[:, mk].mean()),
                              "accuracy_bn_pct": 100 * float(bn[:, mk].mean()),
                              "gap_points": 100 * float((en[:, mk] - bn[:, mk]).mean()),
                              "agreement_pct": 100 * float(agree[:, mk].mean())})
    for j, m in enumerate(Z.MODELS):
        out["models"][Z.SHORT[m]] = {"gap_points_by_third": [100 * float((en[j, third == t] - bn[j, third == t]).mean())
                                                             for t in range(3)]}
    # pooled gap (mean over the five models), lowest minus highest third, question-level bootstrap
    d = (en - bn).mean(axis=0)
    rng = np.random.default_rng(BOOT_SEED)
    lo_idx, hi_idx = np.flatnonzero(third == 0), np.flatnonzero(third == 2)
    obs = 100 * float(d[lo_idx].mean() - d[hi_idx].mean())
    boot = np.empty(N_BOOT)
    for b in range(N_BOOT):
        boot[b] = 100 * (d[rng.choice(lo_idx, len(lo_idx))].mean() - d[rng.choice(hi_idx, len(hi_idx))].mean())
    p = min(1.0, 2 * min((np.sum(boot <= 0) + 1) / (N_BOOT + 1), (np.sum(boot >= 0) + 1) / (N_BOOT + 1)))
    rho = spearmanr(s, d)
    out["pooled_gap_lowest_minus_highest_third"] = {"difference_points": obs,
                                                    "ci95": [float(x) for x in np.quantile(boot, (0.025, 0.975))],
                                                    "p_bootstrap": float(p)}
    out["spearman_similarity_vs_gap"] = {"rho": float(rho.statistic), "p": float(rho.pvalue)}
    return out


def main():
    w, info = native_frame()
    sel = native_selectors(w)
    n = len(w)
    gold = w["gold"].to_numpy(object)
    vote_ok = A.correct(sel["S2"]["answer"], gold)
    res = {"meta": {"n_questions": n, "n_splits": N_SPLITS, "split_seed": NATIVE_SPLIT_SEED, "delta": Z.DELTA,
                    "alphas": Z.ALPHAS, "designs": {k: {"n_calibration": v, "n_test": n - v} for k, v in DESIGNS.items()},
                    "rules": list(sel), "note": "added after the main analysis; not pre-specified"},
           "models": info,
           "vote": {"accuracy_pct": 100 * float(vote_ok.mean()),
                    "unanimous_n": int((sel["S2"]["score"] == 5).sum()),
                    "unanimous_wrong_n": int(((sel["S2"]["score"] == 5) & ~vote_ok).sum())},
           "certified": {k: certify_native(sel, n, v) for k, v in DESIGNS.items()},
           "similarity": similarity_check()}
    (HERE / "native_results.json").write_text(json.dumps(res, indent=1), encoding="utf-8")
    print("native accuracies match stored scores; wrote native_results.json")
    for k in DESIGNS:
        print("==", k, res["meta"]["designs"][k])
        for name in sel:
            row = []
            for a in ALPHAS:
                r, st = res["certified"][k]["reported"][name][a], res["certified"][k]["strict"][name][a]
                row.append(f"{100 * r['coverage_q25_median_q75'][1]:5.1f} ({100 * r['share_certified']:5.1f}%) | strict {100 * st['coverage_q25_median_q75'][1]:5.1f}")
            print(f"  {name:8s}", "  ".join(row))
    print(json.dumps(res["vote"]), json.dumps(res["similarity"]["thirds"], indent=0)[:900])
    print(res["similarity"]["pooled_gap_lowest_minus_highest_third"], res["similarity"]["spearman_similarity_vs_gap"])
    print({k: v["gap_points_by_third"] for k, v in res["similarity"]["models"].items()})


if __name__ == "__main__":
    main()
