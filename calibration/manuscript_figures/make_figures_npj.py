"""Figures for the npj Digital Medicine manuscript, redrawn in one style.

Reads only saved results; no number is typed here.
  calibration study : D:/bangla-med-calibration/paper/nature/source_data/fig_gap.csv, fig_reliability.csv
  agreement study   : D:/bangla-agreement-abstention/results/selection.json, certified_splits.json
Writes fig1_reliability.pdf, fig2_gap.pdf, fig3_ranking.pdf, fig4_coverage.pdf
next to this script (vector PDF, fonttype 42).
Palettes checked with the dataviz validate_palette.js (light): language pair #0072B2/#D55E00 pass;
sets #0072B2/#D55E00/#CC79A7 pass; signals #0072B2/#D55E00/#8E5BB0 pass; marker shapes and direct
labels are used as well, so colour is never the only cue.
Usage: python -I make_figures_npj.py
"""
import csv
import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

HERE = Path(__file__).resolve().parent
SRC1 = Path("D:/bangla-med-calibration/paper/nature/source_data")
SRC2 = Path("D:/bangla-agreement-abstention/results")

INK, INK2, GRID, RULE = "#1A1A1A", "#5C5C5C", "#E9E9E9", "#BDBDBD"
EN, BN, NATIVE, TOK = "#0072B2", "#D55E00", "#CC79A7", "#8E5BB0"
SKY = "#56B4E9"
MODELS = ["gpt-oss-120b", "gpt-oss-20b", "Qwen 3.8 27B", "Gemma 3 12B", "Llama 3.1 8B"]
SHORT = {"OssL": "gpt-oss-120b", "OssS": "gpt-oss-20b", "Qwen": "Qwen 3.8 27B", "Gemma": "Gemma 3 12B",
         "Llama": "Llama 3.1 8B"}
MM = 1 / 25.4
W2, W1 = 180 * MM, 88 * MM

plt.rcParams.update({
    "font.family": "Arial", "font.size": 7, "pdf.fonttype": 42, "ps.fonttype": 42,
    "axes.edgecolor": RULE, "axes.linewidth": 0.6, "axes.labelcolor": INK, "axes.titlesize": 7.5,
    "axes.titleweight": "bold", "axes.titlecolor": INK, "axes.spines.top": False, "axes.spines.right": False,
    "xtick.color": INK2, "ytick.color": INK2, "xtick.major.width": 0.6, "ytick.major.width": 0.6,
    "xtick.major.size": 2.5, "ytick.major.size": 2.5, "legend.frameon": False, "lines.solid_capstyle": "round",
})


def letter(ax, ch, x=-0.02, y=1.10):
    ax.text(x, y, ch, transform=ax.transAxes, fontsize=9, fontweight="bold", color=INK, va="bottom", ha="right")


def grid(ax, axis="both"):
    ax.grid(axis=axis, color=GRID, linewidth=0.6)
    ax.set_axisbelow(True)


def save(fig, name):
    fig.savefig(HERE / name, bbox_inches="tight", pad_inches=0.02)
    plt.close(fig)
    print("wrote", name)


# ---------------------------------------------------------------- Fig. 1 reliability
RUN_MODEL = {"gpt-oss-120b": "gpt-oss-120b", "gpt-oss-20b": "gpt-oss-20b-local", "Qwen 3.8 27B": "qwen3.8-27b-local",
             "Gemma 3 12B": "gemma3-12b", "Llama 3.1 8B": "llama3.1-8b"}
RUN_SET = {"English original": "paired_en:conf_en_v1", "Translated Bangla": "paired_bn:conf_bn_v1",
           "BanglaMedQA (native Bangla)": "banglamedqa:conf_bn_v1"}


def exact_ece(model, question_set):
    """ECE label from the unrounded score (fig_reliability.csv stores it at 2 decimals; see checks/rounding)."""
    cal = json.loads((HERE / "added_results.json").read_text(encoding="utf-8"))["pilot_sensitivity"]["calibration"]
    return float(cal[f"full:{RUN_SET[question_set]}:{RUN_MODEL[model]}"]["all_questions"]["ece_pct"])


def fig_reliability():
    rows = list(csv.DictReader(open(SRC1 / "fig_reliability.csv", encoding="utf-8")))
    sets = [("English original", "English", EN, "o"),
            ("Translated Bangla", "Translated Bangla", BN, "s"),
            ("BanglaMedQA (native Bangla)", "Native Bangla", NATIVE, "D")]
    fig, axes = plt.subplots(1, 5, figsize=(W2, 2.05), sharey=True)
    for i, (ax, m) in enumerate(zip(axes, MODELS)):
        ax.fill_between([0, 100], [0, 100], [0, 0], color="#F6F6F6", zorder=0, linewidth=0)
        ax.plot([0, 100], [0, 100], color="#9A9A9A", lw=0.8, ls=(0, (4, 3)), zorder=1)
        grid(ax)
        eces = []
        for key, lab, col, mk in sets:
            r = [x for x in rows if x["model"] == m and x["question_set"] == key]
            r.sort(key=lambda x: float(x["bin_mean_stated_confidence_pct"]))
            xs = [float(x["bin_mean_stated_confidence_pct"]) for x in r]
            ys = [float(x["bin_accuracy_pct"]) for x in r]
            ns = [int(x["bin_replies"]) for x in r]
            ax.plot(xs, ys, color=col, lw=1.4, zorder=2, alpha=0.9)
            ax.scatter(xs, ys, s=[5 + 1.1 * n ** 0.5 for n in ns], color=col, marker=mk, edgecolor="white",
                       linewidth=0.7, zorder=3, label=lab if i == 0 else None)
            eces.append((col, mk, exact_ece(m, key)))
        ax.text(0.0, 1.035, "ECE", transform=ax.transAxes, fontsize=5.8, color=INK2, va="bottom")
        for j, (col, mk, e) in enumerate(eces):
            x0 = 0.25 + 0.26 * j
            ax.scatter([x0], [1.06], s=10, color=col, marker=mk, edgecolor="white", linewidth=0.4,
                       transform=ax.transAxes, clip_on=False, zorder=5)
            ax.text(x0 + 0.04, 1.035, f"{e:.1f}", transform=ax.transAxes, fontsize=5.8, color=INK, va="bottom")
        ax.set_title(m, loc="left", pad=13)
        ax.set_xlim(0, 101)
        ax.set_ylim(0, 103)
        ax.set_xticks([0, 50, 100])
        ax.set_yticks([0, 50, 100])
        ax.set_aspect("equal")
        letter(ax, "abcde"[i], x=-0.06, y=1.115)
        if i == 0:
            ax.set_ylabel("Accuracy (%)")
            ax.text(97, 6, "overconfident", fontsize=5.6, color=INK2, ha="right", style="italic")
    fig.supxlabel("Stated confidence (%)", fontsize=7, y=0.08)
    from matplotlib.lines import Line2D
    h = [Line2D([], [], color=c, marker=mk, lw=1.4, markersize=4.5, markeredgecolor="white", markeredgewidth=0.6)
         for _, _, c, mk in sets]
    fig.legend(h, [x[1] for x in sets], loc="lower center", ncol=3, bbox_to_anchor=(0.5, -0.06), fontsize=6.6,
               handletextpad=0.4, columnspacing=1.8)
    fig.subplots_adjust(wspace=0.18)
    save(fig, "fig1_reliability.pdf")


# ---------------------------------------------------------------- Fig. 2 language gap (dumbbells)
def fig_gap():
    rows = list(csv.DictReader(open(SRC1 / "fig_gap.csv", encoding="utf-8")))
    panels = [("a", "accuracy_pct", "Accuracy"), ("b", "mean_stated_confidence_pct", "Mean stated confidence"),
              ("c", "mean_token_probability_pct", "Mean probability of the chosen letter")]
    fig, axes = plt.subplots(1, 3, figsize=(W2, 1.85), sharey=True)
    for ax, (ch, meas, title) in zip(axes, panels):
        grid(ax, "x")
        for yi, m in enumerate(MODELS):
            r = [x for x in rows if x["measure"] == meas and x["model"] == m]
            if not r:
                ax.text(31, yi, "not recorded", fontsize=5.8, color=INK2, va="center", style="italic")
                continue
            en, bn, d = float(r[0]["english"]), float(r[0]["bangla"]), float(r[0]["bangla_minus_english"])
            ax.plot([bn, en], [yi, yi], color="#C9C9C9", lw=2.2, zorder=1)
            ax.scatter([en], [yi], s=30, color=EN, marker="o", edgecolor="white", linewidth=0.9, zorder=3,
                       label="English" if yi == 0 else None)
            ax.scatter([bn], [yi], s=30, color=BN, marker="s", edgecolor="white", linewidth=0.9, zorder=3,
                       label="Bangla" if yi == 0 else None)
            txt = "0.0" if abs(d) < 0.05 else f"\u2212{abs(d):.1f}"
            ax.text(min(en, bn) - 2.2, yi, txt, fontsize=6.0, color=INK, va="center", ha="right")
        ax.set_xlim(20, 102)
        ax.set_xticks([25, 50, 75, 100])
        ax.set_xlabel(f"{title} (%)")
        letter(ax, ch, x=-0.03 if ch != "a" else -0.42, y=1.02)
    axes[0].set_yticks(range(len(MODELS)))
    axes[0].set_yticklabels(MODELS)
    axes[0].invert_yaxis()
    axes[0].tick_params(axis="y", length=0)
    for ax in axes[1:]:
        ax.tick_params(axis="y", length=0)
    h, l = axes[0].get_legend_handles_labels()
    fig.legend(h, l, loc="upper center", ncol=2, bbox_to_anchor=(0.55, 1.07), fontsize=6.6, handletextpad=0.3)
    fig.subplots_adjust(wspace=0.08)
    save(fig, "fig2_gap.pdf")


# ---------------------------------------------------------------- Fig. 3 ranking
def fig_ranking():
    s = json.loads((SRC2 / "selection.json").read_text())["selectors"]
    keys = ["OssL", "OssS", "Qwen", "Gemma", "Llama"]
    series = [("auroc_agreement", "Agreement with its English answer", EN, "o"),
              ("auroc_confidence", "Stated confidence", BN, "s"),
              ("auroc_tokprob", "Token probability", TOK, "^")]
    fig, ax = plt.subplots(figsize=(W1, 2.15))
    grid(ax, "x")
    ax.axvline(0.5, color="#9A9A9A", lw=0.8, ls=(0, (4, 3)))
    ax.text(0.505, 4.55, "chance", fontsize=5.8, color=INK2, va="center")
    for yi, k in enumerate(keys):
        v = s[f"S1_{k}"]
        vals = [v.get(key) for key, *_ in series]
        present = [x for x in vals if x is not None]
        ax.plot([min(present), max(present)], [yi, yi], color="#D5D5D5", lw=2.2, zorder=1)
        for (key, lab, col, mk), x in zip(series, vals):
            if x is not None:
                ax.scatter(x, yi, s=30, color=col, marker=mk, edgecolor="white", linewidth=0.9, zorder=3, label=lab)
        ax.text(v["auroc_agreement"] + 0.012, yi - 0.28, f"{v['auroc_agreement']:.2f}", fontsize=5.8, color=INK,
                va="center")
    ax.set_yticks(range(len(keys)))
    ax.set_yticklabels([SHORT[k] for k in keys])
    ax.tick_params(axis="y", length=0)
    ax.invert_yaxis()
    ax.set_xlim(0.45, 0.9)
    ax.set_ylim(4.8, -0.7)
    ax.set_xlabel("AUROC for right against wrong Bangla answers")
    h, l = ax.get_legend_handles_labels()
    keep = dict(zip(l, h))
    ax.legend([keep[x[1]] for x in series], [x[1] for x in series], loc="upper center", bbox_to_anchor=(0.4, -0.25),
              ncol=2, fontsize=6.3, handletextpad=0.3, columnspacing=1.2)
    save(fig, "fig3_ranking.pdf")


# ---------------------------------------------------------------- Fig. 4 certified coverage
def fig_coverage():
    d = json.loads((SRC2 / "certified_splits.json").read_text())
    alphas = ["0.05", "0.1", "0.15", "0.2"]
    xs = [5, 10, 15, 20]

    def cov(key):
        return [100 * (d["selectors"][key][a]["median_test_coverage"] or 0) for a in alphas]

    best_en = [max(a, b) for a, b in zip(cov("S3"), cov("CE_OssL"))]
    panels = [("a", "Bangla answers only",
               [("C_OssL", "gpt-oss-120b Bangla confidence", BN, "s"), ("S2", "Vote of five Bangla answers", NATIVE, "D"),
                ("T_Qwen", "Qwen token probability", TOK, "^")]),
              ("b", "Bangla and English answers",
               [("S4", "Vote of all ten answers", EN, "o"), ("S1_OssL", "gpt-oss-120b agreement", SKY, "v")]),
              ("c", "English answers (reference)",
               [("CE_OssL", "gpt-oss-120b English confidence", "#3D3D3D", "s"),
                ("S3", "Vote of five English answers", "#8C8C8C", "o")])]
    fig, axes = plt.subplots(1, 3, figsize=(W2, 2.2), sharey=True)
    for ax, (ch, title, rules) in zip(axes, panels):
        grid(ax)
        if ch != "c":
            ax.plot(xs, best_en, color="#A8A8A8", lw=1.2, ls=(0, (4, 3)), zorder=1, label="Best English-answer rule")
        for key, lab, col, mk in rules:
            ys = cov(key)
            ax.plot(xs, ys, color=col, lw=1.8, zorder=2)
            ax.scatter(xs, ys, s=26, color=col, marker=mk, edgecolor="white", linewidth=0.9, zorder=3, label=lab)
        ax.set_title(title, loc="left", pad=4)
        ax.set_xticks(xs)
        ax.set_xlim(3.5, 21.5)
        ax.set_ylim(-4, 106)
        ax.set_yticks([0, 25, 50, 75, 100])
        ax.legend(loc="upper center", bbox_to_anchor=(0.5, -0.2), fontsize=6.0, handletextpad=0.3, ncol=1)
        letter(ax, ch, x=-0.04, y=1.04)
    axes[0].set_ylabel("Questions answered (%)\nmedian of 1,000 splits")
    axes[1].set_xlabel("Target error rate among answered questions, \u03b1 (%)")
    # the 5% point is where the Bangla-only rules fail; mark the vote-of-ten value named in the text
    v = cov("S4")[0]
    axes[1].annotate(f"{v:.1f}%", xy=(5, v), xytext=(7.2, v - 15), fontsize=6.0, color=INK,
                     arrowprops=dict(arrowstyle="-", color=INK2, lw=0.6))
    fig.subplots_adjust(wspace=0.1)
    save(fig, "fig4_coverage.pdf")


if __name__ == "__main__":
    fig_reliability()
    fig_gap()
    fig_ranking()
    fig_coverage()
