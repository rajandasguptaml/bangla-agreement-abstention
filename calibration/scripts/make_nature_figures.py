"""Nature-style figures for the LaTeX/PDF version of the paper (paper/nature).

Every number is read from code/results; nothing is typed here.

  fig_gap*.pdf           a-c  paired English vs Bangla: accuracy, stated confidence, token probability
                              (base + one PDF layer per model)
  fig_reliability*.pdf   a-e  reliability diagrams, one panel per model (base + one PDF layer per series)
  fig_coverage*.pdf      a-e  accuracy-coverage curves, same layout and layers
  fig_token*.pdf         a-b  token probability vs stated confidence: AUROC and ECE
                              (base + one layer for the stated-confidence markers, one for token probability)
  fig_<name>.json        panel boxes and layer list, used by build_nature_tex.py for the clickable overlay
  figures_manifest.json  data sources, models shown, runs left out and why
  ../source_data/fig_<name>.csv   the plotted values of each figure (attached to the PDF as source data)

Layered figures: the base PDF holds axes, titles and labels; each series is saved as a separate
transparent PDF with identical geometry, so LaTeX can stack them as optional content groups that a
reader can switch on and off. The flat fig_<name>.pdf/.png shows everything, for previews.

Style: Arial 7 pt (Nature figure guidelines: 5-7 pt, 183 mm double-column width), Okabe-Ito
colour-blind-safe palette, every series also has its own marker and line style, no top/right spines.

Usage (from code/):  python -I scripts/make_nature_figures.py
"""
import datetime as dt
import io
import json
import re
import sys
from pathlib import Path

import numpy as np
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

sys.stdout = io.TextIOWrapper(sys.stdout.buffer, encoding="utf-8")
CODE = Path(__file__).resolve().parents[1]
PROJ = CODE.parent
RES = CODE / "results"
OUT = PROJ / "paper" / "nature" / "figures"
OUT.mkdir(parents=True, exist_ok=True)
SRC_OUT = PROJ / "paper" / "nature" / "source_data"
SRC_OUT.mkdir(parents=True, exist_ok=True)

scores = json.loads((RES / "stage6_scores.json").read_text(encoding="utf-8"))
gaps = json.loads((RES / "stage7_language_gap.json").read_text(encoding="utf-8"))
tok = json.loads((RES / "stage6c_token_probability.json").read_text(encoding="utf-8"))

MM = 1 / 25.4
W2 = 183 * MM            # Nature double-column width
INK, MUTED, LIGHT, GRID = "#1a1a1a", "#6b6b6b", "#c9c9c9", "#e6e6e6"
MINUS = "−"

plt.rcParams.update({
    "font.family": "sans-serif", "font.sans-serif": ["Arial", "DejaVu Sans"], "font.size": 7,
    "axes.titlesize": 7.5, "axes.labelsize": 7, "xtick.labelsize": 6.5, "ytick.labelsize": 6.5,
    "axes.linewidth": 0.5, "axes.edgecolor": INK, "axes.labelcolor": INK, "xtick.color": INK,
    "ytick.color": INK, "xtick.major.width": 0.5, "ytick.major.width": 0.5, "xtick.major.size": 2.5,
    "ytick.major.size": 2.5, "axes.spines.top": False, "axes.spines.right": False,
    "pdf.fonttype": 42, "ps.fonttype": 42, "axes.unicode_minus": True, "mathtext.default": "regular",
    "legend.frameon": False,
})

# Series identity is fixed: colour, marker and line style follow the question set, never its rank.
SETS = {
    "banglamedqa": {"label": "BanglaMedQA (native Bangla)", "short": "Native Bn", "color": "#0072B2",
                    "marker": "o", "ls": "-", "tikz_ls": "solid", "tikz_shape": "circle"},
    "paired_bn": {"label": "Translated Bangla", "short": "Transl. Bn", "color": "#D55E00",
                  "marker": "s", "ls": "--", "tikz_ls": "dashed", "tikz_shape": "rectangle"},
    "paired_en": {"label": "English original", "short": "English", "color": "#009E73",
                  "marker": "^", "ls": "-.", "tikz_ls": "dash dot", "tikz_shape": "diamond"},
}
# The five models of the paper, in display order. API cross-check runs are not drawn.
TRI, TRI_DOWN = "regular polygon,regular polygon sides=3", "regular polygon,regular polygon sides=3,shape border rotate=180"
MODELS = {
    "openai/gpt-oss-120b": {"label": "gpt-oss-120b", "color": "#000000", "marker": "o", "tikz_shape": "circle"},
    "gpt-oss:20b": {"label": "gpt-oss-20b", "color": "#0072B2", "marker": "s", "tikz_shape": "rectangle"},
    "qwen3.8:27b": {"label": "Qwen 3.8 27B", "color": "#D55E00", "marker": "D", "tikz_shape": "diamond"},
    "gemma3:12b": {"label": "Gemma 3 12B", "color": "#009E73", "marker": "^", "tikz_shape": TRI},
    "llama3.1:8b": {"label": "Llama 3.1 8B", "color": "#CC79A7", "marker": "v", "tikz_shape": TRI_DOWN},
}
manifest = {"generated": dt.datetime.now().isoformat(timespec="seconds"),
            "sources": ["results/stage6_scores.json", "results/stage7_language_gap.json",
                        "results/stage6c_token_probability.json"],
            "figures": {}, "source_data": {}, "left_out": []}


def write_csv(name, header, rows):
    """Source-data file for one figure: exactly the values that were plotted."""
    import csv
    p = SRC_OUT / f"{name}.csv"
    with p.open("w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        w.writerow(header)
        w.writerows(rows)
    manifest["source_data"][name] = str(p.relative_to(PROJ)).replace("\\", "/")
    print("wrote", p, f"({len(rows)} rows)")


def panel_box(ax, ch):
    b = ax.get_position().bounds
    return {"letter": ch, "x0": round(b[0], 4), "y0": round(b[1], 4), "w": round(b[2], 4), "h": round(b[3], 4)}


def slug(model_id):
    return re.sub(r"[^a-z0-9]+", "-", model_id.lower()).strip("-")


def signed(x, nd=1):
    s = f"{x:+.{nd}f}"
    return s.replace("-", MINUS)


def letter(ax, ch, x=-0.04, y=1.03):
    ax.text(x, y, ch, transform=ax.transAxes, fontsize=8, fontweight="bold", ha="right", va="bottom", color=INK)


def spread(vals, gap, lo, hi):
    """Push label positions apart by at least `gap`, staying inside [lo, hi]."""
    vals = np.asarray(vals, float)
    order = np.argsort(vals)
    y = vals[order].copy()
    for i in range(1, len(y)):
        if y[i] - y[i - 1] < gap:
            y[i] = y[i - 1] + gap
    if len(y) and y[-1] > hi:
        y -= y[-1] - hi
        for i in range(len(y) - 2, -1, -1):
            if y[i + 1] - y[i] < gap:
                y[i] = y[i + 1] - gap
    if len(y) and y[0] < lo:
        y += lo - y[0]
    out = np.empty_like(y)
    out[order] = y
    return out


# =========================================================== Fig: paired language gap (slope chart)
def gap_rows():
    acc, conf, tokp = [], [], []
    for tag, g in gaps.items():
        mid = g.get("model")
        if mid not in MODELS:
            continue
        if not g.get("complete"):
            manifest["left_out"].append(f"fig_gap: {MODELS[mid]['label']} ({tag}) paired Bangla run incomplete")
            continue
        acc.append((mid, g["accuracy"]["en_pct"], g["accuracy"]["bn_pct"]))
        conf.append((mid, g["mean_confidence"]["en"], g["mean_confidence"]["bn"]))
    # token probability: Llama is the top-level record, the other own-run models sit under other_models
    tsrc = {"llama3.1:8b": tok}
    for tag, rec in tok.get("other_models", {}).items():
        tsrc[rec.get("model")] = rec
    for mid in MODELS:
        rec = tsrc.get(mid)
        if not rec:
            continue
        pg = rec.get("paired_language_gap", {})
        if not pg.get("complete"):
            manifest["left_out"].append(f"fig_gap panel c: {MODELS[mid]['label']} token-probability gap incomplete")
            continue
        m = pg["mean_token_probability"]
        tokp.append((mid, m["en"], m["bn"]))
    return acc, conf, tokp


def slope_panel(ax, rows, ch, ylabel, series):
    ax.set_xlim(-0.2, 2.55)
    ax.set_ylim(0, 100)
    ax.set_xticks([0, 1])
    ax.set_xticklabels(["English", "Bangla"])
    ax.set_yticks([0, 25, 50, 75, 100])
    ax.set_ylabel(ylabel)
    ax.grid(axis="y", color=GRID, lw=0.4)
    ax.set_axisbelow(True)
    ax.spines["bottom"].set_bounds(0, 1)
    rows = sorted(rows, key=lambda r: list(MODELS).index(r[0]))
    lab = spread([r[2] for r in rows], 6.0, 3, 99)
    for (mid, en, bn), ly in zip(rows, lab):
        m = MODELS[mid]
        arts = series.setdefault(slug(mid), [])   # everything drawn for one model goes into that model's layer
        (h,) = ax.plot([0, 1], [en, bn], color=m["color"], lw=1.1, marker=m["marker"], ms=3.6, mec="white", mew=0.6,
                       zorder=3, clip_on=False, solid_capstyle="round")
        arts.append(h)
        if abs(ly - bn) > 0.05:
            (lead,) = ax.plot([1.04, 1.12], [bn, ly], color=LIGHT, lw=0.5, zorder=2, clip_on=False)
            arts.append(lead)
        arts.append(ax.text(1.16, ly, f"{m['label']}  {signed(bn - en)}", va="center", ha="left", fontsize=6.5,
                            color=m["color"], clip_on=False))
    letter(ax, ch)


def make_gap():
    acc, conf, tokp = gap_rows()
    fig, axes = plt.subplots(1, 3, figsize=(W2, 2.35))
    fig.subplots_adjust(left=0.07, right=0.985, bottom=0.14, top=0.9, wspace=0.5)
    series = {}
    slope_panel(axes[0], acc, "a", "Accuracy (%)", series)
    slope_panel(axes[1], conf, "b", "Mean stated confidence (%)", series)
    slope_panel(axes[2], tokp, "c", "Mean token probability (%)", series)
    for ax in axes:
        ax.tick_params(axis="x", length=0)
    panels = [panel_box(ax, ch) for ax, ch in zip(axes, "abc")]
    shown = [m for m in MODELS if slug(m) in series]
    series = {slug(m): series[slug(m)] for m in shown}
    export_layers(fig, axes, "fig_gap", series)
    plt.close(fig)
    layers = [{"key": slug(m), "label": MODELS[m]["label"], "color": MODELS[m]["color"], "tikz_ls": "solid",
               "tikz_shape": MODELS[m]["tikz_shape"], "fill": None, "file": f"fig_gap_L_{slug(m)}.pdf"} for m in shown]
    (OUT / "fig_gap.json").write_text(json.dumps({"width_in": W2, "height_in": 2.35, "panels": panels,
                                                  "layers": layers}, indent=1), encoding="utf-8")
    csv_rows = []
    for ch, measure, rows in (("a", "accuracy_pct", acc), ("b", "mean_stated_confidence_pct", conf),
                              ("c", "mean_token_probability_pct", tokp)):
        for mid, en, bn in rows:
            csv_rows.append((ch, measure, MODELS[mid]["label"], en, bn, round(bn - en, 2)))
    write_csv("fig_gap", ["panel", "measure", "model", "english", "bangla", "bangla_minus_english"], csv_rows)
    manifest["figures"]["fig_gap"] = {
        "panels": {"a": "accuracy, stage7_language_gap.json accuracy.en_pct/bn_pct",
                   "b": "mean stated confidence, stage7_language_gap.json mean_confidence.en/bn",
                   "c": "mean token probability, stage6c_token_probability.json paired_language_gap"},
        "models": {"a_b": [MODELS[r[0]]["label"] for r in acc], "c": [MODELS[r[0]]["label"] for r in tokp]},
        "values": {"accuracy": acc, "stated_confidence": conf, "token_probability": tokp}}


# =========================================================== layered panel figures (reliability, coverage)
def forced_runs(mid):
    return {v["dataset"]: v for v in scores.values()
            if v["model"] == mid and not v["allow_idk"] and v["complete"] and v["dataset"] in SETS}


def layered(name, draw, xlabel, ylabel, xlim, xticks):
    models = list(MODELS)
    n = len(models)
    fig, axes = plt.subplots(1, n, figsize=(W2, 2.05), sharey=True)
    fig.subplots_adjust(left=0.055, right=0.982, bottom=0.18, top=0.79, wspace=0.14)
    series = {k: [] for k in SETS}
    panels = []
    for i, (ax, mid) in enumerate(zip(axes, models)):
        runs = forced_runs(mid)
        for k in SETS:
            if k not in runs:
                manifest["left_out"].append(f"{name}: {MODELS[mid]['label']} has no complete {SETS[k]['label']} run")
        arts = draw(ax, runs)
        for k, a in arts.items():
            series[k].extend(a)
        ax.set_title(MODELS[mid]["label"], loc="left", pad=12)
        ax.set_xlim(*xlim)
        ax.set_ylim(0, 100)
        ax.set_xticks(xticks)
        ax.set_yticks([0, 25, 50, 75, 100])
        ax.grid(True, color=GRID, lw=0.4)
        ax.set_axisbelow(True)
        letter(ax, "abcdefg"[i], x=-0.06 if i else -0.22, y=1.13)
        b = ax.get_position().bounds
        panels.append({"model": mid, "slug": slug(mid), "label": MODELS[mid]["label"], "letter": "abcdefg"[i],
                       "x0": round(b[0], 4), "y0": round(b[1], 4), "w": round(b[2], 4), "h": round(b[3], 4),
                       "series": sorted(runs)})
    fig.text(0.525, 0.025, xlabel, ha="center", va="bottom", fontsize=7, color=INK)
    fig.text(0.006, 0.515, ylabel, ha="left", va="center", rotation=90, fontsize=7, color=INK)
    export_layers(fig, axes, name, series)
    plt.close(fig)
    meta = {"width_in": W2, "height_in": 2.05, "panels": panels,
            "layers": [{"key": k.replace("_", ""), "set": k, **{kk: vv for kk, vv in s.items()}, "fill": None,
                        "file": f"{name}_L_{k}.pdf"} for k, s in SETS.items()]}
    (OUT / f"{name}.json").write_text(json.dumps(meta, indent=1), encoding="utf-8")
    manifest["figures"][name] = {"models": [MODELS[m]["label"] for m in models],
                                 "source": "stage6_scores.json, forced-answer runs marked complete"}


def export_layers(fig, axes, name, series):
    out = OUT / name
    fig.savefig(out.with_suffix(".pdf"))
    fig.savefig(out.with_suffix(".png"), dpi=200)
    every = [a for arts in series.values() for a in arts]
    for a in every:
        a.set_visible(False)
    fig.savefig(OUT / f"{name}_base.pdf")
    for a in every:
        a.set_visible(True)
    hidden = []

    def hide(a):
        if a is not None and a.get_visible():
            a.set_visible(False)
            hidden.append(a)

    keep = set(map(id, every))
    for ax in axes.flat:
        hide(ax.patch)
        for s in ax.spines.values():
            hide(s)
        hide(ax.xaxis)
        hide(ax.yaxis)
        hide(ax.title)
        for a in list(ax.texts) + list(ax.lines) + list(ax.collections) + list(ax.patches):
            if id(a) not in keep:
                hide(a)
    for t in fig.texts:
        hide(t)
    for k, arts in series.items():
        for a in every:
            a.set_visible(id(a) in set(map(id, arts)))
        fig.savefig(OUT / f"{name}_L_{k}.pdf", transparent=True)
    for a in hidden + every:
        a.set_visible(True)
    print("wrote", out.with_suffix(".pdf"), "+ base +", len(series), "layers")


def draw_reliability(ax, runs):
    arts = {}
    ax.plot([0, 100], [0, 100], color=LIGHT, lw=0.7, zorder=1)
    # ECE values sit on a line between the panel title and the axes, one fixed slot per series,
    # so that nothing is drawn over the curves and a hidden series leaves its slot empty
    ax.text(0.0, 1.03, "ECE", transform=ax.transAxes, va="bottom", ha="left", fontsize=6, color=MUTED)
    for slot, k in enumerate(SETS):
        if k not in runs:
            continue
        v, s = runs[k], SETS[k]
        pts = [(100 * b["mean_confidence"], 100 * b["accuracy"]) for b in v["reliability_bins"] if b["n"] > 0]
        (h,) = ax.plot([p[0] for p in pts], [p[1] for p in pts], color=s["color"], ls=s["ls"], lw=1.0,
                       marker=s["marker"], ms=3.4, mec="white", mew=0.5, zorder=3, clip_on=False)
        t = ax.text(0.24 + 0.27 * slot, 1.03, f"{v['ece_pct']:.1f}", transform=ax.transAxes,
                    va="bottom", ha="left", fontsize=6.2, color=s["color"], fontweight="bold")
        arts[k] = [h, t]
    return arts


def draw_coverage(ax, runs):
    arts = {}
    for k in SETS:
        if k not in runs:
            continue
        v, s = runs[k], SETS[k]
        curve = [(100 * c, acc) for c, acc in v["accuracy_coverage_curve"] if acc is not None]
        (h,) = ax.plot([c for c, _ in curve], [y for _, y in curve], color=s["color"], ls=s["ls"], lw=1.0, zorder=3)
        (m,) = ax.plot(curve[-1][0], curve[-1][1], marker=s["marker"], ms=3.6, mec="white", mew=0.5,
                       color=s["color"], zorder=4, clip_on=False)
        arts[k] = [h, m]
    return arts


# =========================================================== Fig: token probability vs stated confidence
def token_rows():
    srcs = {"llama3.1:8b": tok}
    for tag, rec in tok.get("other_models", {}).items():
        srcs[rec.get("model")] = rec
    rows = []
    for mid in MODELS:
        rec = srcs.get(mid)
        if not rec:
            continue
        for k in ("banglamedqa", "paired_en", "paired_bn"):
            r = rec.get(k, {})
            if not r.get("complete"):
                manifest["left_out"].append(f"fig_token: {MODELS[mid]['label']} {k} incomplete")
                continue
            rows.append((mid, k, r["stated_confidence_same_replies"], r["token_probability"]))
    return rows


def make_token():
    rows = token_rows()
    models = [m for m in MODELS if any(r[0] == m for r in rows)]
    fig, axes = plt.subplots(1, 2, figsize=(W2, 2.6), sharey=True)
    # fixed margins (no bbox_inches="tight"), so that the base and the layers have identical geometry
    fig.subplots_adjust(left=0.19, right=0.99, bottom=0.145, top=0.95, wspace=0.08)
    ypos, ylab, group = {}, [], []
    y = 0
    for mid in models:
        group.append((mid, y))
        for k in ("banglamedqa", "paired_en", "paired_bn"):
            ypos[(mid, k)] = y
            ylab.append(SETS[k]["short"] if k != "banglamedqa" else "Native Bn")
            y -= 1
        y -= 0.7
    series = {"stated": [], "token": []}
    for ax, (key, lo, hi, xl, ch, ref) in zip(axes, [
            ("auroc", 0.4, 1.0, "AUROC of confidence (higher is better)", "a", 0.5),
            ("ece_pct", 0, 50, "Expected calibration error, points (lower is better)", "b", None)]):
        for mid, k, st, tp in rows:
            yy = ypos[(mid, k)]
            c = SETS[k]["color"]
            cik = "auroc_ci95" if key == "auroc" else "ece_ci95_pct"
            ax.plot([st[key], tp[key]], [yy + 0.16, yy - 0.16], color=c, lw=0.6, zorder=2)   # connector: base layer
            for val, ci, lay, dy, face in ((st, st.get(cik), "stated", 0.16, "white"), (tp, tp.get(cik), "token", -0.16, c)):
                if ci and ci[0] is not None:
                    (l,) = ax.plot(ci, [yy + dy, yy + dy], color=c, lw=0.6, alpha=0.55, zorder=2, solid_capstyle="butt")
                    series[lay].append(l)
                (m,) = ax.plot(val[key], yy + dy, marker=SETS[k]["marker"], ms=3.8, mfc=face, mec=c, mew=0.8, zorder=4)
                series[lay].append(m)
        if ref is not None:
            ax.axvline(ref, color=LIGHT, lw=0.6, ls=":", zorder=1)
        ax.set_xlim(lo, hi)
        ax.set_xlabel(xl)
        ax.set_ylim(min(ypos.values()) - 0.8, 0.8)
        ax.grid(axis="x", color=GRID, lw=0.4)
        ax.set_axisbelow(True)
        ax.tick_params(axis="y", length=0)
        letter(ax, ch, x=-0.02 if ax is axes[1] else -0.45)
    axes[0].set_yticks(list(ypos.values()))
    axes[0].set_yticklabels(ylab)
    for mid, y0 in group:
        axes[0].text(-0.44, y0 + 0.05, MODELS[mid]["label"], transform=axes[0].get_yaxis_transform(), ha="left",
                     va="center", fontsize=6.8, fontweight="bold", color=INK, clip_on=False)
    # the legend (hollow = stated, filled = token) is drawn by LaTeX as clickable layer switches
    panels = [panel_box(ax, ch) for ax, ch in zip(axes, "ab")]
    export_layers(fig, axes, "fig_token", series)
    plt.close(fig)
    layers = [{"key": "stated", "label": "Stated confidence (hollow markers)", "color": MUTED, "tikz_shape": "circle",
               "fill": "white", "file": "fig_token_L_stated.pdf"},
              {"key": "token", "label": "Token probability (filled markers)", "color": MUTED, "tikz_shape": "circle",
               "fill": None, "file": "fig_token_L_token.pdf"}]
    (OUT / "fig_token.json").write_text(json.dumps({"width_in": W2, "height_in": 2.6, "panels": panels,
                                                    "layers": layers}, indent=1), encoding="utf-8")
    csv_rows = []
    for mid, k, st, tp in rows:
        for measure, rec in (("stated_confidence", st), ("token_probability", tp)):
            aci = rec.get("auroc_ci95") or [None, None]
            eci = rec.get("ece_ci95_pct") or [None, None]
            csv_rows.append((MODELS[mid]["label"], SETS[k]["label"], measure, rec["auroc"], aci[0], aci[1],
                             rec["ece_pct"], eci[0], eci[1]))
    write_csv("fig_token", ["model", "question_set", "measure", "auroc", "auroc_ci95_lo", "auroc_ci95_hi",
                            "ece_pct", "ece_ci95_lo", "ece_ci95_hi"], csv_rows)
    manifest["figures"]["fig_token"] = {"models": [MODELS[m]["label"] for m in models],
                                        "source": "stage6c_token_probability.json: token_probability and "
                                                  "stated_confidence_same_replies per set (auroc, ece_pct, CIs)"}


def write_panel_sources():
    """Source data for the reliability and coverage figures: the plotted points of every model and set."""
    rel, cov = [], []
    for mid in MODELS:
        for k, v in sorted(forced_runs(mid).items()):
            for b in v["reliability_bins"]:
                if b["n"] > 0:
                    rel.append((MODELS[mid]["label"], SETS[k]["label"], round(100 * b["mean_confidence"], 2),
                                round(100 * b["accuracy"], 2), b["n"], v["ece_pct"]))
            for c, a in v["accuracy_coverage_curve"]:
                if a is not None:
                    cov.append((MODELS[mid]["label"], SETS[k]["label"], round(100 * c, 2), a))
    write_csv("fig_reliability", ["model", "question_set", "bin_mean_stated_confidence_pct", "bin_accuracy_pct",
                                  "bin_replies", "series_ece_pct"], rel)
    write_csv("fig_coverage", ["model", "question_set", "coverage_pct", "accuracy_on_kept_answers_pct"], cov)


make_gap()
layered("fig_reliability", draw_reliability, "Stated confidence (%)", "Accuracy (%)", (0, 100), [0, 50, 100])
layered("fig_coverage", draw_coverage, "Coverage: most confident answers kept (%)", "Accuracy on kept answers (%)",
        (10, 100), [20, 60, 100])
make_token()
write_panel_sources()
(OUT / "figures_manifest.json").write_text(json.dumps(manifest, indent=1), encoding="utf-8")
print("left out:", *manifest["left_out"], sep="\n  ")
