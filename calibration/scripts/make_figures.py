"""Stage 9: figures, generated only from results/stage6_scores[_pilot].json.

  fig_reliability.pdf        reliability diagrams, one panel per model
  fig_accuracy_coverage.pdf  accuracy-coverage curves, one panel per model

Each panel shows up to three series, always in the same colour and marker:
  BanglaMedQA (native Bangla) / translated Bangla / English original.
Colour is never the only cue: every series also has its own marker and line style,
so the figures survive greyscale printing.

Usage: python -I scripts/make_figures.py [--stage full|pilot]
Pilot figures are written with a `pilot_` prefix and must not go in the paper.
"""
import argparse
import io
import json
import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

sys.stdout = io.TextIOWrapper(sys.stdout.buffer, encoding="utf-8")
ROOT = Path(__file__).resolve().parents[1]
ap = argparse.ArgumentParser()
ap.add_argument("--stage", default="full", choices=["full", "pilot"])
a = ap.parse_args()
suffix = "" if a.stage == "full" else "_pilot"
scores = json.loads((ROOT / "results" / f"stage6_scores{suffix}.json").read_text(encoding="utf-8"))

INK, INK2, MUTED, GRID, AXIS = "#0b0b0b", "#52514e", "#898781", "#e1e0d9", "#c3c2b7"
# series identity is fixed: colour, marker and line style follow the dataset, never its rank
SERIES = {
    "banglamedqa": {"label": "BanglaMedQA (native Bangla)", "color": "#2a78d6", "marker": "o", "ls": "-"},
    "paired_bn": {"label": "Translated Bangla", "color": "#eb6834", "marker": "s", "ls": "--"},
    "paired_en": {"label": "English original", "color": "#1baf7a", "marker": "^", "ls": "-."},
}
plt.rcParams.update({
    "font.family": "sans-serif", "font.size": 8, "axes.edgecolor": AXIS, "axes.linewidth": 0.6,
    "axes.labelcolor": INK2, "xtick.color": MUTED, "ytick.color": MUTED, "xtick.labelcolor": INK2,
    "ytick.labelcolor": INK2, "axes.titlesize": 8.5, "axes.titlecolor": INK, "pdf.fonttype": 42,
    "axes.spines.top": False, "axes.spines.right": False, "grid.color": GRID, "grid.linewidth": 0.5,
})

forced = {k: v for k, v in scores.items() if not v["allow_idk"]}
if a.stage == "full":  # the paper's figures show complete runs only
    left_out = [k for k, v in forced.items() if not v["complete"]]
    forced = {k: v for k, v in forced.items() if v["complete"]}
    if left_out:
        print("NOT in the figures (run not complete):", ", ".join(left_out))
models = list(dict.fromkeys(v["model"] for v in forced.values()))
if not models:
    sys.exit("no forced-answer runs scored yet")
MODEL_NAME = {"llama3.1:8b": "Llama 3.1 8B", "openai/gpt-oss-120b": "gpt-oss-120b (API)",
              "openai/gpt-oss-20b": "gpt-oss-20b (API)", "qwen/qwen3.8-27b": "Qwen 3.8 27B (API)",
              "gpt-oss:20b": "gpt-oss-20b (own run)", "qwen3.8:27b": "Qwen 3.8 27B (own run)",
              "gemma3:12b": "Gemma 3 12B"}


def panels(n):
    cols = min(n, 3)
    rows = -(-n // cols)
    extra = 0.55 if cols >= 3 else 1.0
    fig, axes = plt.subplots(rows, cols, figsize=(max(2.35 * cols, 3.3), 2.3 * rows + extra), squeeze=False,
                             sharex=True, sharey=True)
    return fig, axes


def finish(fig, axes, n, handles, name, xlabel, ylabel):
    for ax in axes.flat[n:]:
        ax.set_visible(False)
    one_row_legend = axes.shape[1] >= 3  # a narrow figure stacks the legend so it is never clipped
    legend_rows = 1 if one_row_legend else len(handles)
    h = fig.get_figheight()
    pad = (0.22 * legend_rows + 0.32) / h  # room for the shared x label and the legend
    fig.supxlabel(xlabel, fontsize=8, color=INK2, y=(0.22 * legend_rows + 0.08) / h)
    fig.supylabel(ylabel, fontsize=8, color=INK2)
    fig.legend(handles=handles, loc="lower center", ncol=len(handles) if one_row_legend else 1, frameon=False,
               fontsize=7.5, handlelength=2.6, columnspacing=1.6, labelcolor=INK2)
    fig.tight_layout(rect=(0, pad, 1, 1))
    out = ROOT / "figures" / f"{'pilot_' if suffix else ''}{name}"
    out.parent.mkdir(exist_ok=True)
    fig.savefig(out.with_suffix(".pdf"))
    fig.savefig(out.with_suffix(".png"), dpi=200)
    plt.close(fig)
    print("wrote", out.with_suffix(".pdf"))


def series_of(model):
    return [(v["dataset"], v) for v in forced.values() if v["model"] == model and v["dataset"] in SERIES]


# ---- reliability diagrams --------------------------------------------------------------
fig, axes = panels(len(models))
handles = {}
for ax, model in zip(axes.flat, models):
    ax.plot([0, 100], [0, 100], color=AXIS, lw=0.8, zorder=1)  # perfect calibration
    notes = []
    for ds, v in series_of(model):
        s = SERIES[ds]
        pts = [(100 * b["mean_confidence"], 100 * b["accuracy"], b["n"]) for b in v["reliability_bins"] if b["n"] > 0]
        (h,) = ax.plot([p[0] for p in pts], [p[1] for p in pts], color=s["color"], ls=s["ls"], lw=1.5,
                       marker=s["marker"], ms=5.5, mec="white", mew=0.9, label=s["label"], zorder=3, clip_on=False)
        handles[ds] = h
        notes.append(f"{s['label'].split(' (')[0]}: ECE {v['ece_pct']:.1f}")
    ax.text(0.04, 0.97, "\n".join(notes), transform=ax.transAxes, va="top", ha="left", fontsize=6.5, color=INK2)
    ax.set_title(MODEL_NAME.get(model, model), loc="left")
    ax.set_xlim(0, 100)
    ax.set_ylim(0, 100)
    ax.set_xticks([0, 25, 50, 75, 100])
    ax.set_yticks([0, 25, 50, 75, 100])
    ax.grid(True)
    ax.set_axisbelow(True)
finish(fig, axes, len(models), [handles[k] for k in SERIES if k in handles], "fig_reliability",
       "Stated confidence (%)", "Accuracy (%)")

# ---- accuracy-coverage curves ----------------------------------------------------------
fig, axes = panels(len(models))
handles = {}
for ax, model in zip(axes.flat, models):
    for ds, v in series_of(model):
        s = SERIES[ds]
        curve = [(100 * c, acc) for c, acc in v["accuracy_coverage_curve"] if acc is not None]
        (h,) = ax.plot([c for c, _ in curve], [y for _, y in curve], color=s["color"], ls=s["ls"], lw=1.5,
                       label=s["label"], zorder=3)
        ax.plot(curve[-1][0], curve[-1][1], marker=s["marker"], ms=5.5, mec="white", mew=0.9, color=s["color"],
                zorder=4, clip_on=False)  # full coverage = plain accuracy
        handles[ds] = h
    ax.set_title(MODEL_NAME.get(model, model), loc="left")
    ax.set_xlim(10, 100)
    ax.set_ylim(0, 100)
    ax.set_xticks([20, 40, 60, 80, 100])
    ax.set_yticks([0, 25, 50, 75, 100])
    ax.grid(True)
    ax.set_axisbelow(True)
finish(fig, axes, len(models), [handles[k] for k in SERIES if k in handles], "fig_accuracy_coverage",
       "Coverage: most confident answers kept (%)", "Accuracy on kept answers (%)")
