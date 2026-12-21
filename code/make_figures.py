"""Figures for the paper, from results/*.json only. Writes paper/figures/*.pdf (vector, fonttype 42).

fig_coverage: median test coverage over the repeated splits at each target error rate, for the
              certifiable rules (legend plus marker shapes, so colour is never the only cue).
fig_ranking : how well agreement and the model's stated confidence rank right over wrong Bangla
              answers (AUROC), per model; token probability where it was recorded.
Usage: python -I code/make_figures.py
"""
import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
RES = ROOT / "results"
OUT = ROOT / "paper" / "figures"
plt.rcParams.update({"pdf.fonttype": 42, "ps.fonttype": 42, "font.size": 8, "axes.spines.top": False,
                     "axes.spines.right": False, "axes.edgecolor": "#888888", "axes.labelcolor": "#222222",
                     "xtick.color": "#444444", "ytick.color": "#444444"})
PALETTE = ["#0072B2", "#E69F00", "#009E73", "#CC79A7", "#56B4E9"]  # validated (validate_palette.js, light): passes with secondary encoding (marker shapes + legend)
TEXT = "#222222"
GRID = "#E6E6E6"
LONG = {"OssL": "gpt-oss-120b", "Qwen": "Qwen 3.8 27B", "OssS": "gpt-oss-20b", "Gemma": "Gemma 3 12B",
        "Llama": "Llama 3.1 8B"}


def fig_coverage():
    d = json.loads((RES / "certified_splits.json").read_text())
    alphas = [float(a) for a in d["alphas"]]
    rules = [("S4", "Vote of all ten answers", "o"), ("S3", "Vote of the five English answers", "s"),
             ("S2", "Vote of the five Bangla answers", "^"), ("C_OssL", "gpt-oss-120b confidence", "D"),
             ("T_Qwen", "Qwen token probability", "v")]
    fig, ax = plt.subplots(figsize=(3.5, 2.6))
    ax.grid(axis="y", color=GRID, linewidth=0.6)
    ax.set_axisbelow(True)
    for (key, label, marker), colour in zip(rules, PALETTE):
        ys = [100 * (d["selectors"][key][str(a) if str(a) in d["selectors"][key] else repr(a)]
                     ["median_test_coverage"] or 0) for a in alphas]
        xs = [100 * a for a in alphas]
        ax.plot(xs, ys, color=colour, linewidth=2, marker=marker, markersize=5,
                markeredgecolor="white", markeredgewidth=1, label=label)
    ax.set_xticks([100 * a for a in alphas])
    ax.set_xlim(4, 21)
    ax.set_ylim(-3, 103)
    ax.set_xlabel("Target error rate among answered questions (%)")
    ax.set_ylabel("Questions answered (%), median of splits")
    ax.legend(frameon=False, fontsize=7, loc="upper center", bbox_to_anchor=(0.45, -0.22), ncol=2)
    fig.savefig(OUT / "fig_coverage.pdf", bbox_inches="tight")
    plt.close(fig)


def fig_ranking():
    s = json.loads((RES / "selection.json").read_text())["selectors"]
    models = ["OssL", "Qwen", "OssS", "Gemma", "Llama"]
    fig, ax = plt.subplots(figsize=(3.5, 2.3))
    ax.grid(axis="x", color=GRID, linewidth=0.6)
    ax.set_axisbelow(True)
    series = [("auroc_agreement", "Agreement with its English answer", PALETTE[0], "o"),
              ("auroc_confidence", "Stated confidence", PALETTE[1], "s"),
              ("auroc_tokprob", "Token probability", PALETTE[2], "^")]
    for i, m in enumerate(models):
        v = s[f"S1_{m}"]
        vals = [v.get(k) for k, *_ in series]
        present = [x for x in vals if x is not None]
        ax.plot([min(present), max(present)], [i, i], color="#BBBBBB", linewidth=1, zorder=1)
        for (k, label, colour, marker), x in zip(series, vals):
            if x is not None:
                ax.scatter(x, i, color=colour, marker=marker, s=34, edgecolor="white", linewidth=1, zorder=3,
                           label=label if i == 0 or (k == "auroc_tokprob" and m == "Qwen") else None)
    ax.set_yticks(range(len(models)))
    ax.set_yticklabels([LONG[m] for m in models])
    ax.invert_yaxis()
    ax.axvline(0.5, color="#999999", linewidth=0.8, linestyle=":")
    ax.set_xlim(0.45, 0.9)
    ax.set_xlabel("AUROC for telling right from wrong Bangla answers")
    handles, labels = ax.get_legend_handles_labels()
    keep = dict(zip(labels, handles))
    ax.legend([keep[l] for _, l, *_ in series if l in keep], [l for _, l, *_ in series if l in keep],
              frameon=False, fontsize=7, loc="upper center", bbox_to_anchor=(0.45, -0.25), ncol=2)
    fig.savefig(OUT / "fig_ranking.pdf", bbox_inches="tight")
    plt.close(fig)


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    fig_coverage()
    fig_ranking()
    print("wrote", sorted(p.name for p in OUT.glob("*.pdf")))


if __name__ == "__main__":
    main()
