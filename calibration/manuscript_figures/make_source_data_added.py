"""Source data for the figures of the npj Digital Medicine manuscript, one CSV per figure.

Reads added_results.json, added_splits.json (added_analysis.py) and the two source-data files of
the calibration study; writes ../source_data/*.csv. No number is typed here.
Usage: python -I make_source_data_added.py
"""
import csv
import json
import shutil
from pathlib import Path

HERE = Path(__file__).resolve().parent
OUT = HERE.parent / "source_data"
OUT.mkdir(exist_ok=True)
R = json.loads((HERE / "added_results.json").read_text(encoding="utf-8"))
SP = json.loads((HERE / "added_splits.json").read_text(encoding="utf-8"))
SRC1 = Path("D:/bangla-med-calibration/paper/nature/source_data")
NAME = {"OssL": "gpt-oss-120b", "OssS": "gpt-oss-20b", "Qwen": "Qwen 3.8 27B", "Gemma": "Gemma 3 12B",
        "Llama": "Llama 3.1 8B"}
RULE = {"S2": "Vote of five Bangla answers", "C_OssL": "gpt-oss-120b Bangla confidence",
        "T_Qwen": "Qwen 3.8 27B token probability", "S1_OssL": "gpt-oss-120b agreement",
        "S4": "Vote of all ten answers", "S3": "Vote of five English answers",
        "CE_OssL": "gpt-oss-120b English confidence"}
ALPHAS = ["0.05", "0.1", "0.15", "0.2"]


def write(name, header, rows):
    with open(OUT / name, "w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        w.writerow(header)
        w.writerows(rows)
    print("wrote", name, len(rows))


write("fig1_overview.csv", ["quantity", "value"], [[k, v if not isinstance(v, list) else ";".join(map(str, v))]
                                                    for k, v in R["flow"].items()])
_cal = R["pilot_sensitivity"]["calibration"]
_RM = {"gpt-oss-120b": "gpt-oss-120b", "gpt-oss-20b": "gpt-oss-20b-local", "Qwen 3.8 27B": "qwen3.8-27b-local",
       "Gemma 3 12B": "gemma3-12b", "Llama 3.1 8B": "llama3.1-8b"}
_RS = {"English original": "paired_en:conf_en_v1", "Translated Bangla": "paired_bn:conf_bn_v1",
       "BanglaMedQA (native Bangla)": "banglamedqa:conf_bn_v1"}
with open(SRC1 / "fig_reliability.csv", encoding="utf-8", newline="") as _f:
    _rows = list(csv.DictReader(_f))
for _r in _rows:  # unrounded ECE, as printed in Fig. 2 (see checks/rounding)
    _key = "full:" + _RS[_r["question_set"]] + ":" + _RM[_r["model"]]
    _r["series_ece_pct"] = "%.4f" % _cal[_key]["all_questions"]["ece_pct"]
write("fig2_reliability.csv", list(_rows[0].keys()), [list(_r.values()) for _r in _rows])
shutil.copyfile(SRC1 / "fig_gap.csv", OUT / "fig3_gap.csv")
print("copied fig2_reliability.csv, fig3_gap.csv")

o = R["outcomes"]
rows = []
for k, nm in NAME.items():
    cw = o[k]["confident_wrong"]
    rows.append([nm, o[k]["both_right"], o[k]["right_in_english_only"], o[k]["right_in_bangla_only"], o[k]["both_wrong"],
                 cw["n"], cw["right_in_english"], cw["same_wrong_option"], cw["different_wrong_option"]])
write("fig4_outcomes.csv", ["model", "a_right_in_both", "a_right_in_english_only", "a_right_in_bangla_only",
                            "a_wrong_in_both", "b_wrong_bangla_answers_with_confidence_90_plus", "b_right_in_english",
                            "b_same_wrong_option_in_english", "b_different_wrong_option_in_english"], rows)

rows = []
for k, nm in NAME.items():
    for s in ("agreement", "confidence", "tokprob"):
        if s in R["auroc"][k]:
            x = R["auroc"][k][s]
            rows.append([nm, s, x["auroc"], x["ci95"][0], x["ci95"][1]])
write("fig5_ranking.csv", ["model", "signal", "auroc", "ci95_low", "ci95_high"], rows)

c = R["curves"]
rows = []
for k, nm in NAME.items():
    m = c["models"][k]
    rows.append([nm, "agreement rule (one point)", 100 * m["agreement_point"][0], 100 * m["agreement_point"][1]])
    rows.append([nm, "every question answered", 100.0, 100 * m["bangla_accuracy"]])
    for s in ("confidence", "tokprob"):
        if s in m:
            rows += [[nm, f"ranked by {s}", 100 * cov, 100 * acc] for cov, acc in zip(c["coverage_grid"], m[s]) if cov >= 0.10]
for key, pts in c["votes"].items():
    rows += [["votes across models", f"{RULE[key]}, at least {p['level']} agreeing", 100 * p["coverage"],
              None if p["accuracy"] is None else 100 * p["accuracy"]] for p in pts]
write("fig6_selective.csv", ["panel", "series", "questions_answered_pct", "accuracy_among_answered_pct"], rows)

rows = []
for key, nm in RULE.items():
    for a in ALPHAS:
        for p in ("reported", "strict"):
            d = R["splits"][p][key][a]
            qq = d["coverage_q05_q25_median_q75_q95"]
            rows.append([nm, 100 * float(a), p, 100 * qq[2], 100 * qq[1], 100 * qq[3], 100 * d["share_certified"]])
write("fig7abc_figS2_certified_medians.csv", ["rule", "alpha_pct", "procedure", "median_coverage_pct", "q25_pct", "q75_pct",
                                              "splits_certified_pct"], rows)
rows = []
for key, nm in RULE.items():
    for a in ("0.05", "0.1"):
        d = SP["reported"][key][a]
        rows += [[nm, 100 * float(a), i + 1, 100 * cv, None if er is None else 100 * er]
                 for i, (cv, er) in enumerate(zip(d["cov"], d["err"]))]
write("fig7def_certified_splits.csv", ["rule", "alpha_pct", "split", "test_coverage_pct",
                                       "test_error_pct_if_certified"], rows)

rows = []
for k, nm in NAME.items():
    for lg in ("en", "bn"):
        rows += [[nm, {"en": "English", "bn": "Bangla"}[lg], v, n] for v, n in
                 sorted(o[k]["confidence_counts"][lg].items(), key=lambda t: int(t[0]))]
write("figS1_confidence.csv", ["model", "language", "stated_confidence", "replies"], rows)
