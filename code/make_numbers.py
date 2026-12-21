"""Turn results/*.json into LaTeX macros (paper/generated/numbers.tex), each with the file and key it came from.

Percentages are written with one decimal; AUROC with three. Only selectors and alphas named here are emitted.
Usage: python -I code/make_numbers.py
"""
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
RES = ROOT / "results"
ALPHA_NAME = {"0.05": "Five", "0.1": "Ten", "0.15": "Fifteen", "0.2": "Twenty"}
SEL_NAME = {"S1_OssL": "AgreeOssL", "S1_Qwen": "AgreeQwen", "S1_OssS": "AgreeOssS", "S1_Gemma": "AgreeGemma",
            "S1_Llama": "AgreeLlama", "S2": "VoteBn", "S3": "VoteEn", "S4": "VoteAll",
            "C_OssL": "ConfOssL", "C_Qwen": "ConfQwen", "C_OssS": "ConfOssS", "C_Gemma": "ConfGemma", "C_Llama": "ConfLlama",
            "CE_OssL": "ConfEnOssL", "CE_Qwen": "ConfEnQwen", "CE_OssS": "ConfEnOssS", "CE_Gemma": "ConfEnGemma",
            "CE_Llama": "ConfEnLlama", "T_Qwen": "TokQwen", "T_OssS": "TokOssS", "T_Gemma": "TokGemma", "T_Llama": "TokLlama"}
macros = []


def add(name, value, src):
    assert name.isalpha(), name
    macros.append((name, value, src))


def pct(x):
    return "--" if x is None else f"{100 * x:.1f}"


def main():
    sel = json.loads((RES / "selection.json").read_text())
    add("NQuestions", str(sel["n_questions"]), "selection.json: n_questions")
    for k, v in sel["selectors"].items():
        if k.startswith("S1_"):
            n = SEL_NAME[k]
            src = f"selection.json: selectors.{k}"
            add(f"{n}Coverage", pct(v["coverage"]), src + ".coverage")
            add(f"{n}AccAgree", pct(v["accuracy_when_agree"]), src + ".accuracy_when_agree")
            add(f"{n}AccDisagree", pct(v["accuracy_when_disagree_bangla"]), src + ".accuracy_when_disagree_bangla")
            add(f"{n}AccBn", pct(v["bangla_accuracy"]), src + ".bangla_accuracy")
            add(f"{n}AccConfSameCov", pct(v["confidence_accuracy_same_coverage"]), src + ".confidence_accuracy_same_coverage")
            add(f"{n}AurocAgree", f"{v['auroc_agreement']:.3f}", src + ".auroc_agreement")
            add(f"{n}AurocConf", f"{v['auroc_confidence']:.3f}", src + ".auroc_confidence")
            if "auroc_tokprob" in v:
                add(f"{n}AurocTok", f"{v['auroc_tokprob']:.3f}", src + ".auroc_tokprob")
                add(f"{n}AccTokSameCov", pct(v["tokprob_accuracy_same_coverage"]), src + ".tokprob_accuracy_same_coverage")
        elif k in ("S2", "S3", "S4"):
            n = SEL_NAME[k]
            add(f"{n}Acc", pct(v["plurality_accuracy"]), f"selection.json: selectors.{k}.plurality_accuracy")
            add(f"{n}Auroc", f"{v['auroc_score']:.3f}", f"selection.json: selectors.{k}.auroc_score")
    for fname, tag in (("certified_primary.json", "Prim"), ("certified_splits.json", "Split")):
        d = json.loads((RES / fname).read_text())
        if tag == "Split":
            add("NSplits", str(d["n_splits"]), f"{fname}: n_splits")
        for k, v in d["selectors"].items():
            for a, an in ALPHA_NAME.items():
                r = v[a]
                src = f"{fname}: selectors.{k}.{a}"
                n = f"{tag}{SEL_NAME[k]}{an}"
                if tag == "Prim":
                    add(n + "Cov", pct(r["test_coverage"]), src + ".test_coverage")
                    add(n + "Err", pct(r["test_error"]), src + ".test_error")
                    add(n + "Bound", pct(r["cal_bound"]) if r["certified"] else "--", src + ".cal_bound")
                else:
                    add(n + "Cov", pct(r["median_test_coverage"]), src + ".median_test_coverage")
                    add(n + "Err", pct(r["median_test_error_when_certified"]), src + ".median_test_error_when_certified")
                    add(n + "Cert", pct(r["share_certified"]), src + ".share_certified")
                    add(n + "Viol", pct(r["share_all_data_error_above_alpha"]), src + ".share_all_data_error_above_alpha")
        if tag == "Split":
            worst = max(r["share_all_data_error_above_alpha"] or 0 for v in d["selectors"].values()
                        for a, r in v.items() if a in ALPHA_NAME)
            add("MaxViol", pct(worst), f"{fname}: max over selectors and alphas of share_all_data_error_above_alpha")
    c = json.loads((RES / "abstention_cost.json").read_text())["splits_median"]
    for a, an in ALPHA_NAME.items():
        src = f"abstention_cost.json: splits_median.{a}"
        for key, n in (("cost", "Cost"), ("matched_cost", "MatchedCost"), ("recovered", "Recovered"),
                       ("english_S3", "EnVoteCov"), ("best_bangla_only_coverage", "BestBnCov"),
                       ("best_english_coverage", "BestEnCov"), ("best_translation_coverage", "BestTransCov")):
            add(f"{n}{an}", pct(c[a][key]), f"{src}.{key}")
        for rule, v in c[a]["matched_by_rule"].items():
            add(f"MatchedCost{an}{SEL_NAME.get('C_' + rule, 'Vote')[4:] if rule != 'plurality' else 'Vote'}", pct(v),
                f"{src}.matched_by_rule.{rule}")
    out = ROOT / "paper" / "generated"
    out.mkdir(parents=True, exist_ok=True)
    lines = ["% Generated by code/make_numbers.py from results/. Do not edit by hand."]
    lines += [f"\\newcommand{{\\{n}}}{{{v}}} % {s}" for n, v, s in macros]
    (out / "numbers.tex").write_text("\n".join(lines) + "\n", encoding="utf-8")
    print(f"wrote {out / 'numbers.tex'} with {len(macros)} macros")


if __name__ == "__main__":
    main()
