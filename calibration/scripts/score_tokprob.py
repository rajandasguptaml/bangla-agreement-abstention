"""Stage 6c: token probability as a second confidence measure.

Each reply holds, for generated tokens, the log-probability and the 10 most likely alternatives
(all tokens, or the last ones for models that write reasoning text first). For a reply with a
valid option letter:

  token probability   the probability mass on the chosen letter at the position where the letter
                      of the final answer was generated, divided by the mass on the four letters
                      A-D at that position (so it is a probability over the four options).

It is compared with the confidence the model STATED IN THE SAME REPLY, on the same questions:
ECE, Brier score, AUROC, accuracy on the most confident half, with bootstrap intervals and
paired bootstrap intervals for the differences (token probability minus stated confidence).
For the paired set it also compares Bangla with English.

Sources
  Llama 3.1 8B   separate second runs of the forced-answer prompts (runs/tokprob__*.jsonl, made by
                 run_tokprob.py and Kaggle CPU); these also give the agreement with the main runs.
  models listed in kaggle/models.json   their main forced-answer run files, which already contain
                 the log-probabilities (no second run).

Runs that are incomplete are scored on what exists and flagged `complete: false`.

Usage: python -I scripts/score_tokprob.py [--boot 2000]      Writes results/stage6c_token_probability.json
(top level = Llama 3.1 8B, as before; "other_models" = one block per model of kaggle/models.json)
"""
import argparse
import io
import json
import math
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
import metrics as M  # noqa: E402

sys.stdout = io.TextIOWrapper(sys.stdout.buffer, encoding="utf-8")
ROOT = Path(__file__).resolve().parents[1]
ap = argparse.ArgumentParser()
ap.add_argument("--boot", type=int, default=2000)
a = ap.parse_args()
sets = json.loads((ROOT / "data/processed/analysis_sets.json").read_text(encoding="utf-8"))
SET_OF = {"banglamedqa": "banglamedqa_main", "paired_bn": "paired_bn_en", "paired_en": "paired_bn_en"}
PROMPT_OF = {"banglamedqa": "conf_bn_v1", "paired_bn": "conf_bn_v1", "paired_en": "conf_en_v1"}
BN = {"ক": "A", "খ": "B", "গ": "C", "ঘ": "D"}
pct = lambda x: None if x is None or np.isnan(x) else round(100 * float(x), 2)
rnd = lambda x: None if x is None or np.isnan(x) else round(float(x), 4)


def letter_of(token):
    t = token.strip().strip('"').strip("'").strip()
    t = BN.get(t, t.upper() if len(t) == 1 else t)
    return t if t in M.LETTERS else None


def token_probability(rec):
    """(probability of the chosen letter among A-D, raw mass on the chosen letter, chosen is the top letter)
    or None if the position of the final answer letter cannot be found. The LAST "answer" key followed
    within four tokens by the chosen letter is used, so reasoning text that mentions an answer earlier
    is never mistaken for the final answer."""
    toks = rec.get("logprobs") or []
    pos = None
    for i, (token, _, _) in enumerate(toks):
        if "answer" in token.lower():
            for j in range(i + 1, min(i + 5, len(toks))):
                if letter_of(toks[j][0]) == rec["parsed_answer"]:
                    pos = j
                    break
    if pos is None:
        return None
    mass = dict.fromkeys(M.LETTERS, 0.0)
    for t, lp in toks[pos][2]:
        if letter_of(t):
            mass[letter_of(t)] += math.exp(lp)
    total = sum(mass.values())
    if total <= 0 or mass[rec["parsed_answer"]] <= 0:
        return None
    return mass[rec["parsed_answer"]] / total, mass[rec["parsed_answer"]], max(mass, key=mass.get) == rec["parsed_answer"]


def summary(p, y):
    return {"mean_pct": pct(p.mean()), "ece_pct": pct(M.ece(p, y)),
            "ece_ci95_pct": [pct(v) for v in M.bootstrap_ci(M.ece, [p, y], a.boot)],
            "brier": rnd(M.brier(p, y)), "auroc": rnd(M.auroc(p, y)),
            "auroc_ci95": [rnd(v) for v in M.bootstrap_ci(M.auroc, [p, y], a.boot)],
            "accuracy_at_coverage_50_pct": pct(M.selective_accuracy(p, y, 0.5)),
            "accuracy_at_coverage_80_pct": pct(M.selective_accuracy(p, y, 0.8)),
            "distinct_values": int(len(np.unique(np.round(p, 4))))}


def diff(fn, t, v, y):
    d = fn(t, y) - fn(v, y)
    lo, hi = M.bootstrap_ci(lambda t_, v_, y_: fn(t_, y_) - fn(v_, y_), [t, v, y], a.boot)
    return d, lo, hi


def score(runs):
    """runs: key -> (file stem with log-probabilities, main run stem to compare answers with or None)."""
    out, data = {}, {}
    for key, (stem, main_stem) in runs.items():
        ids = sets[SET_OF[key]]
        by = {i: r for i, r in M.load_run(ROOT / "runs" / f"{stem}.jsonl", ids).items() if not r.get("error")}
        if not by:
            continue
        rows = {}
        for i in ids:
            r = by.get(i)
            if r is None or r["parsed_answer"] not in M.LETTERS or r["parsed_confidence"] is None:
                continue
            tp = token_probability(r)
            if tp is None:
                continue
            rows[i] = (tp[0], r["parsed_confidence"] / 100, float(r["parsed_answer"] == r["gold"]), tp[1], tp[2])
        keep = list(rows)
        if len(keep) < 2:
            continue
        t = np.array([rows[i][0] for i in keep])
        v = np.array([rows[i][1] for i in keep])
        y = np.array([rows[i][2] for i in keep])
        data[key] = (keep, t, v, y)
        res = {
            "n_planned": len(ids), "n": len(by), "complete": len(by) == len(ids),
            "parse_failures": sum(1 for r in by.values() if r["parsed_answer"] is None),
            "n_with_token_probability": len(keep),
            "accuracy_pct": pct(np.mean([r["parsed_answer"] == r["gold"] for r in by.values()])),
            "accuracy_on_scored_replies_pct": pct(y.mean()),
            "chosen_letter_is_most_probable_pct": pct(np.mean([rows[i][4] for i in keep])),
            "mean_raw_mass_on_the_four_letters_note": "token probability is renormalised over A-D",
            "hosts": {h: sum(1 for r in by.values() if (r.get("host") or "laptop") == h)
                      for h in sorted({r.get("host") or "laptop" for r in by.values()})},
            "token_probability": summary(t, y), "stated_confidence_same_replies": summary(v, y),
        }
        if main_stem:
            main = M.load_run(ROOT / "runs" / f"{main_stem}.jsonl", ids)
            both = [i for i in by if i in main and not main[i].get("error")]
            res["repeat_of_main_run"] = {
                "n_common": len(both),
                "same_answer": sum(1 for i in both if by[i]["parsed_answer"] == main[i]["parsed_answer"]),
                "same_confidence": sum(1 for i in both if by[i]["parsed_confidence"] == main[i]["parsed_confidence"]),
                "same_answer_pct": pct(np.mean([by[i]["parsed_answer"] == main[i]["parsed_answer"] for i in both])) if both else None}
        for name, fn, scale in (("ece_pts", M.ece, pct), ("brier", M.brier, rnd), ("auroc", M.auroc, rnd)):
            d, lo, hi = diff(fn, t, v, y)
            res[f"token_minus_stated_{name}"] = {"diff": scale(d), "ci95": [scale(lo), scale(hi)]}
        res["wrong_answers"] = {
            "n": int((y == 0).sum()),
            "with_stated_confidence_90_plus": int(((y == 0) & (v >= 0.9)).sum()),
            "with_token_probability_90_plus": int(((y == 0) & (t >= 0.9)).sum()),
            "mean_stated_confidence_pct": pct(v[y == 0].mean()) if (y == 0).any() else None,
            "mean_token_probability_pct": pct(t[y == 0].mean()) if (y == 0).any() else None}
        res["correct_answers"] = {
            "n": int((y == 1).sum()),
            "mean_stated_confidence_pct": pct(v[y == 1].mean()) if (y == 1).any() else None,
            "mean_token_probability_pct": pct(t[y == 1].mean()) if (y == 1).any() else None}
        out[key] = res

    if "paired_bn" in data and "paired_en" in data:
        (bi, bt, bv, by_), (ei, et, ev, ey) = data["paired_bn"], data["paired_en"]
        pos_b, pos_e = {i: k for k, i in enumerate(bi)}, {i: k for k, i in enumerate(ei)}
        common = [i for i in bi if i in pos_e]
        if len(common) >= 2:
            ib, ie = np.array([pos_b[i] for i in common], int), np.array([pos_e[i] for i in common], int)
            tb, te, yb, ye = bt[ib], et[ie], by_[ib], ey[ie]
            gap = {"n_both_languages": len(common), "complete": out["paired_bn"]["complete"] and out["paired_en"]["complete"]}
            for name, fn, scale in (("mean_token_probability", lambda p, y: p.mean(), pct), ("ece", M.ece, pct),
                                    ("auroc", M.auroc, rnd)):
                d = fn(tb, yb) - fn(te, ye)
                lo, hi = M.bootstrap_ci(lambda p1, y1, p2, y2: fn(p1, y1) - fn(p2, y2), [tb, yb, te, ye], a.boot)
                gap[name] = {"bn": scale(fn(tb, yb)), "en": scale(fn(te, ye)), "diff_bn_minus_en": scale(d),
                             "diff_ci95": [scale(lo), scale(hi)]}
            k = (ye == 1) & (yb == 0)
            gap["correct_in_english_wrong_in_bangla"] = {
                "n": int(k.sum()), "mean_bn_token_probability_pct": pct(tb[k].mean()) if k.any() else None,
                "mean_en_token_probability_pct": pct(te[k].mean()) if k.any() else None,
                "bn_token_probability_90_plus": int((k & (tb >= 0.9)).sum())}
            out["paired_language_gap"] = gap
    return out


def show(label, out):
    for key, r in out.items():
        if key == "paired_language_gap":
            g = r
            print(f"  {label} gap (n {g['n_both_languages']}, complete {g['complete']}): mean token prob bn {g['mean_token_probability']['bn']} "
                  f"en {g['mean_token_probability']['en']}; AUROC bn {g['auroc']['bn']} en {g['auroc']['en']}")
            continue
        tp, sv = r["token_probability"], r["stated_confidence_same_replies"]
        rep = r.get("repeat_of_main_run")
        print(f"  {label} {key}: n {r['n']}/{r['n_planned']} scored {r['n_with_token_probability']} acc {r['accuracy_on_scored_replies_pct']} | "
              f"token prob: mean {tp['mean_pct']} ECE {tp['ece_pct']} AUROC {tp['auroc']} cov50 {tp['accuracy_at_coverage_50_pct']} | "
              f"stated: mean {sv['mean_pct']} ECE {sv['ece_pct']} AUROC {sv['auroc']} cov50 {sv['accuracy_at_coverage_50_pct']} | "
              f"AUROC diff {r['token_minus_stated_auroc']}"
              + (f" | same answer as main run {rep['same_answer']}/{rep['n_common']}" if rep else ""))


llama = score({k: (f"tokprob__{k}__{PROMPT_OF[k]}__llama3.1-8b", f"main__{k}__{PROMPT_OF[k]}__llama3.1-8b") for k in SET_OF})
result = dict(llama)
result["other_models"] = {}
show("llama3.1-8b", llama)
reg_path = ROOT / "kaggle" / "models.json"
if reg_path.exists():
    for tag, cfg in json.loads(reg_path.read_text(encoding="utf-8"))["models"].items():
        o = score({k: (f"main__{k}__{PROMPT_OF[k]}__{tag}", None) for k in SET_OF})
        if o:
            o["model"] = cfg["ollama"]
            result["other_models"][tag] = o
            show(tag, {k: v for k, v in o.items() if k != "model"})

(ROOT / "results" / "stage6c_token_probability.json").write_text(json.dumps(result, indent=1), encoding="utf-8")
