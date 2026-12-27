"""Numbers and supplementary tables for the added analyses, written as LaTeX.

Reads added_results.json (added_analysis.py) and, for two stored values, selection.json of the
agreement study. Writes, in the manuscript folder:
  added_numbers.tex   \\N{key} macros used in main.tex (an undefined key stops the build)
  si_added.tex        Supplementary Tables 4 to 9 and Supplementary Figs. 1 and 2
Usage: python -I make_numbers_added.py
"""
import json
from pathlib import Path

HERE = Path(__file__).resolve().parent
OUT = HERE.parent
R = json.loads((HERE / "added_results.json").read_text(encoding="utf-8"))
SEL = json.loads(Path("D:/bangla-agreement-abstention/results/selection.json").read_text())["selectors"]
KEYS = ["OssL", "OssS", "Qwen", "Gemma", "Llama"]
NAME = {"OssL": "gpt-oss-120b", "OssS": "gpt-oss-20b", "Qwen": "Qwen 3.8 27B", "Gemma": "Gemma 3 12B",
        "Llama": "Llama 3.1 8B"}
ALPHAS = ["0.05", "0.1", "0.15", "0.2"]
RULES = [("S2", "Bangla only", "Vote of five Bangla answers"), ("C_OssL", "Bangla only", "gpt-oss-120b Bangla confidence"),
         ("T_Qwen", "Bangla only", "Qwen 3.8 27B token probability"),
         ("S1_OssL", "Translation assisted", "gpt-oss-120b agreement"), ("S4", "Translation assisted", "Vote of all ten answers"),
         ("S3", "English reference", "Vote of five English answers"),
         ("CE_OssL", "English reference", "gpt-oss-120b English confidence")]


def sgn(x, nd):
    s = f"{abs(x):.{nd}f}"
    return ("$-$" + s) if (x < 0 and float(s) != 0) else s


def pc(x, nd=1):
    return sgn(100 * x, nd)


def pval(p):
    if p < 0.001:
        return "<\\,0.001"
    return f"{p:.2f}" if p >= 0.1 else f"{p:.3f}"


def pval_text(p):
    return ("P\\,<\\,0.001" if p < 0.001 else "P\\,=\\," + pval(p))


num = {}
a = R["auroc"]
for k in KEYS:
    d = a[k]["agreement_minus_confidence"]
    num[f"aucdiff.{k}"] = sgn(d["difference"], 3)
    num[f"aucdiff.lo.{k}"] = sgn(d["ci95"][0], 3)
    num[f"aucdiff.hi.{k}"] = sgn(d["ci95"][1], 3)
    num[f"aucdiff.p.{k}"] = pval(d["p_bootstrap"])
    num[f"aucdiff.holm.{k}"] = pval(d["p_holm"])
    for s in ("agreement", "confidence", "tokprob"):
        if s in a[k]:
            num[f"auc.{s}.{k}"] = f"{a[k][s]['auroc']:.3f}"
            num[f"auc.{s}.lo.{k}"] = f"{a[k][s]['ci95'][0]:.3f}"
            num[f"auc.{s}.hi.{k}"] = f"{a[k][s]['ci95'][1]:.3f}"
    if "agreement_minus_tokprob" in a[k]:
        t = a[k]["agreement_minus_tokprob"]  # reported as token probability minus agreement where that reads better
        num[f"tokminusagree.{k}"] = sgn(-t["difference"], 3)
        num[f"tokminusagree.lo.{k}"] = sgn(-t["ci95"][1], 3)
        num[f"tokminusagree.hi.{k}"] = sgn(-t["ci95"][0], 3)
        num[f"tokminusagree.p.{k}"] = pval(t["p_bootstrap"])
        num[f"samecov.tok.{k}"] = pc(SEL[f"S1_{k}"]["tokprob_accuracy_same_coverage"])
    num[f"samecov.conf.{k}"] = pc(SEL[f"S1_{k}"]["confidence_accuracy_same_coverage"])
    num[f"samecov.agree.{k}"] = pc(SEL[f"S1_{k}"]["accuracy_when_agree"])
o = R["outcomes"]
for k in KEYS:
    num[f"enonly.{k}"] = f"{o[k]['right_in_english_only']:,}"
    num[f"bnonly.{k}"] = f"{o[k]['right_in_bangla_only']:,}"
    num[f"encorrect.{k}"] = f"{o[k]['right_in_english_only'] + o[k]['both_right']:,}"
    num[f"agree.n.{k}"] = f"{o[k]['agree']:,}"
    num[f"agreewrong.n.{k}"] = f"{o[k]['agree_and_wrong']:,}"
    num[f"agreewrong.pct.{k}"] = pc(o[k]["agree_and_wrong"] / o[k]["agree"])
    num[f"conf100.bn.{k}"] = f"{o[k]['confidence_counts']['bn'].get('100', 0):,}"
    num[f"conf100.en.{k}"] = f"{o[k]['confidence_counts']['en'].get('100', 0):,}"
num["unanimous.n"] = f"{o['all_ten_unanimous']['n']:,}"
num["unanimous.wrong"] = f"{o['all_ten_unanimous']['wrong']:,}"
sp, cost = R["splits"], R["cost"]
for key, _, _ in RULES:
    for al in ALPHAS:
        for p in ("reported", "strict"):
            d = sp[p][key][al]
            qq = d["coverage_q05_q25_median_q75_q95"]
            num[f"cov.{p}.{key}.{al}"] = pc(qq[2])
            num[f"cov.q25.{p}.{key}.{al}"] = pc(qq[1])
            num[f"cov.q75.{p}.{key}.{al}"] = pc(qq[3])
            num[f"cert.{p}.{key}.{al}"] = pc(d["share_certified"])
            num[f"notcert.{p}.{key}.{al}"] = pc(1 - d["share_certified"])
            if d["share_of_certified_splits_with_test_error_above_alpha"] is not None:
                num[f"testabove.{p}.{key}.{al}"] = pc(d["share_of_certified_splits_with_test_error_above_alpha"])
for p in ("reported", "strict"):
    for al in ALPHAS:
        c = cost[p][al]
        num[f"cost.{p}.{al}"] = pc(c["matched_cost_q25_median_q75"][1])
        num[f"precost.{p}.{al}"] = pc(c["prespecified_cost_q25_median_q75"][1])
        num[f"recovered.{p}.{al}"] = pc(c["recovered_q25_median_q75"][1])
        num[f"bestbn.{p}.{al}"] = pc(c["best_bangla_only_coverage_median"])
        num[f"besten.{p}.{al}"] = pc(c["best_english_coverage_median"])
        num[f"besttr.{p}.{al}"] = pc(c["best_translation_coverage_median"])
for al, v in R["skip_values_min_answered"].items():
    num[f"skip.{al}"] = str(v)
ps = R["pilot_sensitivity"]
num["pilot.n.bmq"] = str(ps["pilot_sizes"]["banglamedqa"])
num["pilot.n.paired"] = str(ps["pilot_sizes"]["paired"])
num["pilot.max.acc"] = f"{ps['largest_absolute_change']['accuracy_pct']:.2f}"
num["pilot.max.conf"] = f"{ps['largest_absolute_change']['mean_confidence_pct']:.2f}"
num["pilot.max.ece"] = f"{ps['largest_absolute_change']['ece_pct']:.2f}"
num["pilot.max.auroc"] = f"{ps['largest_absolute_change']['auroc']:.3f}"
aw = ps["agreement_without_pilot"]
num["pilot.n.left"] = f"{aw['n_questions']:,}"
num["pilot.n.test"] = f"{aw['n_test']:,}"
for key, _, _ in RULES:
    for al in ALPHAS:
        num[f"pilot.cov.{key}.{al}"] = pc(aw["certified"][key][al]["median_coverage"])
        num[f"pilot.cert.{key}.{al}"] = pc(aw["certified"][key][al]["share_certified"])
for al in ALPHAS:
    num[f"pilot.cost.{al}"] = pc(aw["matched_cost_median"][al])
num["pilot.max.aucagree"] = f"{max(abs(aw['auroc'][k]['auroc_agreement'] - a[k]['agreement']['auroc']) for k in KEYS):.3f}"
num["nboot"] = f"{R['meta']['n_boot']:,}"
num["bootseed"] = str(R["meta"]["boot_seed"])
num["splitseed"] = str(R["meta"]["split_seed"])

lines = ["%% Generated by figures/make_numbers_added.py from figures/added_results.json. Do not edit by hand.",
         "\\makeatletter",
         "\\newcommand{\\N}[1]{\\@ifundefined{addednum@#1}{\\errmessage{Undefined added number: #1}}"
         "{\\csname addednum@#1\\endcsname}}"]
for k, v in sorted(num.items()):
    lines.append(f"\\@namedef{{addednum@{k}}}{{{v}}}")
lines.append("\\makeatother")
(OUT / "added_numbers.tex").write_text("\n".join(lines) + "\n", encoding="utf-8")

# ------------------------------------------------------------------ supplementary tables and figures
def ci(lo, hi, nd=3):
    return f"({sgn(lo, nd)} to {sgn(hi, nd)})"


T = []
T.append(r"""\clearpage
\begin{landscape}
\begin{table}[p]
\caption*{\textbf{Supplementary Table 4. AUROC of each signal for right against wrong Bangla answers, with bootstrap intervals.} All 1,001 paired questions; a missing or unparseable answer counts as wrong and as a disagreement. Intervals are 95\% percentile intervals from """ + num["nboot"] + r""" bootstrap resamples of the questions. The P value of a difference is two-sided and comes from the same resamples; the five comparisons of agreement with stated confidence are adjusted by the Holm method. Token probability was not recorded for gpt-oss-120b.}
\footnotesize\setlength{\tabcolsep}{4pt}\renewcommand{\arraystretch}{1.15}
\begin{tabular}{@{}lllllrrlr@{}}
\toprule
 & \multicolumn{3}{c}{\textbf{AUROC (95\% CI)}} & \multicolumn{3}{c}{\textbf{Agreement minus stated confidence}} & \multicolumn{2}{c}{\textbf{Agreement minus token probability}} \\
\cmidrule(lr){2-4}\cmidrule(lr){5-7}\cmidrule(l){8-9}
\textbf{Model} & \textbf{Agreement} & \textbf{Stated confidence} & \textbf{Token probability} & \textbf{Difference (95\% CI)} & \textbf{P} & \textbf{P, Holm} & \textbf{Difference (95\% CI)} & \textbf{P} \\
\midrule""")
for k in KEYS:
    r = a[k]
    cell = lambda s: f"{r[s]['auroc']:.3f} {ci(*r[s]['ci95'])}" if s in r else "--"
    d = r["agreement_minus_confidence"]
    t = r.get("agreement_minus_tokprob")
    T.append(f"{NAME[k]} & {cell('agreement')} & {cell('confidence')} & {cell('tokprob')} & "
             f"{sgn(d['difference'], 3)} {ci(*d['ci95'])} & ${pval(d['p_bootstrap'])}$ & ${pval(d['p_holm'])}$ & "
             + (f"{sgn(t['difference'], 3)} {ci(*t['ci95'])} & ${pval(t['p_bootstrap'])}$" if t else "-- & --") + r" \\")
T.append(r"""\bottomrule
\end{tabular}
\end{table}
""")

T.append(r"""\begin{table}[p]
\caption*{\textbf{Supplementary Table 5. Certified coverage over the 1,000 splits under the reported and the pre-specified procedure.} Share of the 501 test questions answered (\%): median with the first and third quartiles, and the share of splits in which a rule was certified. Reported: fixed sequence that skips levels answering fewer calibration questions than a certificate requires (""" + ", ".join(num[f"skip.{al}"] for al in ALPHAS) + r""" questions at the four targets). Pre-specified: fixed sequence without the skip, on the same splits. Test error is the error among answered test questions in the splits with a certified rule under the reported procedure; the last column is the share of those splits in which it exceeded the target.}
\scriptsize\setlength{\tabcolsep}{3.5pt}\renewcommand{\arraystretch}{1.1}
\begin{tabular}{@{}llrrrrrrr@{}}
\toprule
 & & & \multicolumn{2}{c}{\textbf{Reported}} & \multicolumn{2}{c}{\textbf{Pre-specified}} & \multicolumn{2}{c}{\textbf{Test error, reported}} \\
\cmidrule(lr){4-5}\cmidrule(lr){6-7}\cmidrule(l){8-9}
\textbf{Setting} & \textbf{Rule} & \textbf{$\alpha$ (\%)} & \textbf{Median (quartiles)} & \textbf{Certified, \%} & \textbf{Median (quartiles)} & \textbf{Certified, \%} & \textbf{Median (quartiles), \%} & \textbf{Above target, \%} \\
\midrule""")
shown = set()
for key, setting, label in RULES:
    for i, al in enumerate(ALPHAS):
        first_of_setting = i == 0 and setting not in shown
        shown.add(setting)
        rp, st = sp["reported"][key][al], sp["strict"][key][al]
        qr, qs = rp["coverage_q05_q25_median_q75_q95"], st["coverage_q05_q25_median_q75_q95"]
        te = rp["test_error_q05_q25_median_q75_q95"]
        err = f"{pc(te[2])} ({pc(te[1])} to {pc(te[3])})" if te[2] is not None else "--"
        ab = rp["share_of_certified_splits_with_test_error_above_alpha"]
        T.append(f"{setting if first_of_setting else ''} & {label if i == 0 else ''} & {100 * float(al):.0f} & "
                 f"{pc(qr[2])} ({pc(qr[1])} to {pc(qr[3])}) & {pc(rp['share_certified'])} & "
                 f"{pc(qs[2])} ({pc(qs[1])} to {pc(qs[3])}) & {pc(st['share_certified'])} & {err} & "
                 f"{pc(ab) if ab is not None else '--'}" + r" \\")
    if key != RULES[-1][0]:
        T.append(r"\addlinespace[2pt]")
T.append(r"""\bottomrule
\end{tabular}
\end{table}
""")

T.append(r"""\begin{table}[p]
\caption*{\textbf{Supplementary Table 6. Bangla abstention cost under both procedures.} Percentage points of test coverage, median over the 1,000 splits with the first and third quartiles of the per-split values. Matched cost: best English rule (English vote or any model's English confidence) minus best Bangla-only rule (Bangla vote or any model's Bangla confidence); this is the cost reported in the main text. Pre-specified cost: English vote minus best Bangla-only rule. Recovered: best translation-assisted rule minus best Bangla-only rule. Under the pre-specified sequence no stated-confidence rule of the two gpt-oss models was certified, so the best rules on both sides were votes and the two definitions of cost coincide.}
\footnotesize\setlength{\tabcolsep}{5pt}\renewcommand{\arraystretch}{1.15}
\begin{tabular}{@{}lrrrrrr@{}}
\toprule
 & \multicolumn{3}{c}{\textbf{Reported procedure}} & \multicolumn{3}{c}{\textbf{Pre-specified sequence}} \\
\cmidrule(lr){2-4}\cmidrule(l){5-7}
\textbf{$\alpha$ (\%)} & \textbf{Matched cost} & \textbf{Pre-specified cost} & \textbf{Recovered} & \textbf{Matched cost} & \textbf{Pre-specified cost} & \textbf{Recovered} \\
\midrule""")
for al in ALPHAS:
    row = [f"{100 * float(al):.0f}"]
    for p in ("reported", "strict"):
        c = cost[p][al]
        for kk in ("matched_cost_q25_median_q75", "prespecified_cost_q25_median_q75", "recovered_q25_median_q75"):
            v = c[kk]
            row.append(f"{pc(v[1])} ({pc(v[0])} to {pc(v[2])})")
    T.append(" & ".join(row) + r" \\")
T.append(r"""\bottomrule
\end{tabular}
\end{table}
""")

SETNAME = {"banglamedqa": "BanglaMedQA", "paired_en": "Paired, English", "paired_bn": "Paired, Bangla"}
TAG = {"gpt-oss-120b": "gpt-oss-120b (API)", "gpt-oss-20b-local": "gpt-oss-20b (own run)",
       "qwen3.8-27b-local": "Qwen 3.8 27B (own run)", "gemma3-12b": "Gemma 3 12B", "llama3.1-8b": "Llama 3.1 8B"}
T.append(r"""\begin{table}[p]
\caption*{\textbf{Supplementary Table 7. Calibration measures with and without the questions used in the prompt pilot.} Forced-answer prompt, the runs used in the main text. The pilot used """ + num["pilot.n.bmq"] + r""" BanglaMedQA questions and """ + num["pilot.n.paired"] + r""" paired questions; the prompts were not changed after it. Each cell gives the value on all questions and, after the arrow, the value without the pilot questions.}
\footnotesize\setlength{\tabcolsep}{5pt}\renewcommand{\arraystretch}{1.12}
\begin{tabular}{@{}llrrrrr@{}}
\toprule
\textbf{Model} & \textbf{Question set} & \textbf{n} & \textbf{Accuracy, \%} & \textbf{Mean confidence, \%} & \textbf{ECE, points} & \textbf{AUROC} \\
\midrule""")
order = ["llama3.1-8b", "gpt-oss-120b", "gpt-oss-20b-local", "qwen3.8-27b-local", "gemma3-12b"]
rows = {}
for name, v in ps["calibration"].items():
    _, dataset, _, tag = name.split(":")
    rows[(tag, dataset)] = v
for tag in order:
    for ds in ("banglamedqa", "paired_en", "paired_bn"):
        x, y = rows[(tag, ds)]["all_questions"], rows[(tag, ds)]["without_pilot_questions"]
        ar = r" $\rightarrow$ "
        T.append(f"{TAG[tag]} & {SETNAME[ds]} & {x['n']:,}{ar}{y['n']:,} & {x['accuracy_pct']:.1f}{ar}{y['accuracy_pct']:.1f} & "
                 f"{x['mean_confidence_pct']:.1f}{ar}{y['mean_confidence_pct']:.1f} & {x['ece_pct']:.1f}{ar}{y['ece_pct']:.1f} & "
                 f"{x['auroc']:.3f}{ar}{y['auroc']:.3f}" + r" \\")
T.append(r"""\bottomrule
\end{tabular}
\end{table}
""")

T.append(r"""\begin{table}[p]
\caption*{\textbf{Supplementary Table 8. Certified coverage without the """ + num["pilot.n.paired"] + r""" paired pilot questions.} Median share of test questions answered (\%) over 1,000 random splits, with the share of splits in which a rule was certified in parentheses. All questions: 1,001 questions, 500 calibration and 501 test (Table 3 of the main text). Without pilot questions: """ + num["pilot.n.left"] + r""" questions, 500 calibration and """ + num["pilot.n.test"] + r""" test. Where a rule is certified in about half of the splits its median moves between zero and its usual coverage; Supplementary Table 5 gives the quartiles.}
\footnotesize\setlength{\tabcolsep}{4pt}\renewcommand{\arraystretch}{1.15}
\begin{tabular}{@{}llrrrrrrrr@{}}
\toprule
 & & \multicolumn{4}{c}{\textbf{All questions}} & \multicolumn{4}{c}{\textbf{Without pilot questions}} \\
\cmidrule(lr){3-6}\cmidrule(l){7-10}
\textbf{Setting} & \textbf{Rule} & \textbf{$\alpha$\,=\,5\%} & \textbf{10\%} & \textbf{15\%} & \textbf{20\%} & \textbf{5\%} & \textbf{10\%} & \textbf{15\%} & \textbf{20\%} \\
\midrule""")
prev = None
for key, setting, label in RULES:
    cells = [f"{num[f'cov.reported.{key}.{al}']} ({num[f'cert.reported.{key}.{al}']})" for al in ALPHAS]
    cells += [f"{num[f'pilot.cov.{key}.{al}']} ({num[f'pilot.cert.{key}.{al}']})" for al in ALPHAS]
    T.append(f"{setting if setting != prev else ''} & {label} & " + " & ".join(cells) + r" \\")
    prev = setting
T.append(r"\midrule")
T.append(r"\multicolumn{2}{@{}l}{Bangla abstention cost, points} & " + " & ".join(num[f"cost.reported.{al}"] for al in ALPHAS)
         + " & " + " & ".join(num[f"pilot.cost.{al}"] for al in ALPHAS) + r" \\")
T.append(r"""\bottomrule
\end{tabular}
\end{table}
""")

# model inventory: facts already stated in Methods, arranged as a table (no computed values)
T.append(r"""\begin{table}[p]
\caption*{\textbf{Supplementary Table 9. The five language models and how they were run.} All runs used temperature 0; the runs with Ollama used seed 0, and the Ollama version is recorded with each reply. Token probability is the probability of the chosen answer letter.}
\footnotesize\setlength{\tabcolsep}{4pt}\renewcommand{\arraystretch}{1.2}
\begin{tabular}{@{}l>{\raggedright}p{3.2cm}>{\raggedright}p{3.4cm}>{\raggedright}p{4.6cm}>{\raggedright}p{3.2cm}>{\raggedright}p{2.6cm}>{\raggedright\arraybackslash}p{2.8cm}@{}}
\toprule
\textbf{Model} & \textbf{Identifier} & \textbf{Access} & \textbf{Build and hardware} & \textbf{Run dates (2026)} & \textbf{Context; maximum reply (tokens)} & \textbf{Token probability} \\
\midrule
gpt-oss-120b & openai/gpt-oss-120b & Groq API & Provider's hosted model & 28 November to 17 December & Set by the provider; 4,096 & Not available \\
gpt-oss-20b & gpt-oss:20b & Ollama, public build; also the Groq API as a cross-check & Build f38aa0c53da5, MXFP4; Tesla T4 & 8 to 13 December & 8,192; 4,096 & Recorded, not informative \\
Qwen 3.8 27B & qwen3.8:27b & Ollama, public build; also the Groq API as a cross-check & Build aaee06c39dcf, Q4\_K\_M, reasoning mode off; Tesla T4 & 8 to 13 December & 4,096; 256 & Recorded in the main run \\
Gemma 3 12B & gemma3:12b & Ollama, public build & Build b92b218582c5, Q4\_K\_M; cloud processors and Tesla T4 & 1 to 8 December & 4,096; 64 & Recorded in the main run \\
Llama 3.1 8B & llama3.1:8b & Ollama, public build & Build 46e0c10c039e, Q4\_K\_M; laptop and cloud processors & 24 to 30 November & 4,096; 64 & Recorded in a second run \\
\bottomrule
\end{tabular}
\end{table}
\end{landscape}
""")

T.append(r"""\input{si_native}
\input{si_sensitivity}
\clearpage
\begin{figure}[p]
\centering
\includegraphics[width=\linewidth]{figures/figS_strict.pdf}
\caption*{\textbf{Supplementary Fig. 1. Certified coverage under the reported and the pre-specified procedure.} Median share of the 501 test questions answered over the same 1,000 splits. Filled circles, the reported procedure, which skips confidence or vote levels that answer too few calibration questions to be certified; open circles, the pre-specified fixed sequence, which stops at the first level that fails. Where one circle sits inside the other the two procedures gave the same median. The agreement and vote rules and the token probability rule were unaffected; the stated-confidence rules of gpt-oss-120b were certified only under the reported procedure.}
\end{figure}
\begin{figure}[p]
\centering
\includegraphics[width=\linewidth]{figures/figS_confidence.pdf}
\caption*{\textbf{Supplementary Fig. 2. Distribution of stated confidence on the paired questions.} Share of replies with a valid confidence in each range, for the same 1,001 questions in English (blue) and in Bangla (vermilion), under the forced-answer prompt.}
\end{figure}
""")
(OUT / "si_added.tex").write_text("\n".join(T), encoding="utf-8")
print("wrote added_numbers.tex (%d numbers) and si_added.tex" % len(num))
for k in ("aucdiff.OssL", "aucdiff.p.OssL", "aucdiff.OssS", "aucdiff.p.OssS", "aucdiff.holm.OssS", "aucdiff.holm.Llama",
          "tokminusagree.Qwen", "tokminusagree.lo.Qwen", "tokminusagree.hi.Qwen", "agreewrong.pct.OssL",
          "agreewrong.pct.Gemma", "conf100.bn.OssL", "conf100.bn.OssS", "cost.strict.0.05", "cost.strict.0.1",
          "pilot.max.acc", "pilot.max.aucagree", "encorrect.Llama", "samecov.tok.Qwen"):
    print(" ", k, "=", num[k])
