"""Added figures for the npj Digital Medicine manuscript, in the style of make_figures_npj.py.

Reads only added_results.json and added_splits.json (written by added_analysis.py) and, for the
median lines of the certified-coverage figure, the stored certified_splits.json of the agreement
study. No number is typed here.

Writes, next to this script (vector PDF, fonttype 42):
  fig_overview.pdf       study design, counts from the audit and pairing results
  fig_outcomes.pdf       each question in the two languages; confident wrong Bangla answers
  fig_ranking_ci.pdf     AUROC of each signal with 95% bootstrap intervals
  fig_selective.pdf      accuracy against the share of questions answered
  fig_certified.pdf      certified coverage: medians, spread over the 1,000 splits, test error
  figS_strict.pdf        reported against pre-specified fixed sequence
  figS_confidence.pdf    distribution of stated confidence by model and language

Colours follow the manuscript: English #0072B2, Bangla #D55E00, native Bangla #CC79A7, token
probability #8E5BB0. Greys are used only for context categories and carry direct labels. The
hue sets were checked with the dataviz validate_palette.js (light): #0072B2/#D55E00 pass,
#0072B2/#D55E00/#8E5BB0 pass, #0072B2/#D55E00/#CC79A7 pass.
Usage: python -I make_figures_added.py
"""
import json
import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
from matplotlib.lines import Line2D  # noqa: E402
from matplotlib.patches import FancyArrowPatch, FancyBboxPatch, Patch  # noqa: E402

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import make_figures_npj as B  # noqa: E402  (style, colours, helpers; nothing is drawn on import)

INK, INK2, GRID, RULE = B.INK, B.INK2, B.GRID, B.RULE
EN, BN, NATIVE, TOK, SKY = B.EN, B.BN, B.NATIVE, B.TOK, B.SKY
MM, W2, W1 = B.MM, B.W2, B.W1
LIGHT, MID, DARK = "#DEDEDE", "#A8A8A8", "#5C5C5C"
KEYS = ["OssL", "OssS", "Qwen", "Gemma", "Llama"]
NAME = B.SHORT

R = json.loads((HERE / "added_results.json").read_text(encoding="utf-8"))
SP = json.loads((HERE / "added_splits.json").read_text(encoding="utf-8"))
ALPHAS = ["0.05", "0.1", "0.15", "0.2"]
RULES = [  # key, label, colour, marker, setting
    ("S2", "Vote of five Bangla answers", NATIVE, "D", "Bangla only"),
    ("C_OssL", "gpt-oss-120b Bangla confidence", BN, "s", "Bangla only"),
    ("T_Qwen", "Qwen token probability", TOK, "^", "Bangla only"),
    ("S1_OssL", "gpt-oss-120b agreement", SKY, "v", "Translation assisted"),
    ("S4", "Vote of all ten answers", EN, "o", "Translation assisted"),
    ("S3", "Vote of five English answers", "#8C8C8C", "o", "English reference"),
    ("CE_OssL", "gpt-oss-120b English confidence", "#3D3D3D", "s", "English reference"),
]


def n(x):
    return f"{x:,}"


# ---------------------------------------------------------------- overview diagram
def fig_overview():
    f = R["flow"]
    Wmm, Hmm, strip = 180.0, 98.5, 25.0
    fig = plt.figure(figsize=(Wmm * MM, Hmm * MM))
    ax = fig.add_axes([0, 0, 1, 1])
    ax.set_xlim(0, Wmm)
    ax.set_ylim(0, Hmm)
    ax.axis("off")
    cw, gap = 40.5, 6.0
    xs = [i * (cw + gap) for i in range(4)]
    step, pad_top, pad_bot = 3.0, 4.0, 1.7

    def box(x, ytop, title, lines, marker=None, fill="#F7F7F7", edge=RULE):
        h = pad_top + step * len(lines) + pad_bot
        ax.add_patch(FancyBboxPatch((x, ytop - h), cw, h, boxstyle="round,pad=0,rounding_size=1.2", fc=fill, ec=edge,
                                    lw=0.6, zorder=2))
        tx = x + 2.2
        if marker:
            col, mk = marker
            ax.scatter([x + 3.2], [ytop - 2.75], s=17, color=col, marker=mk, edgecolor="white", linewidth=0.5, zorder=4)
            tx = x + 5.6
        ax.text(tx, ytop - 2.75, title, fontsize=6.6, fontweight="bold", color=INK, va="center", ha="left", zorder=4)
        for i, ln in enumerate(lines):
            ax.text(x + 2.2, ytop - pad_top - 1.3 - step * i, ln, fontsize=6.0, color=INK2, va="center", ha="left",
                    zorder=4)
        return ytop - h

    def down(x, y0, y1):
        ax.add_patch(FancyArrowPatch((x, y0), (x, y1), arrowstyle="-|>", mutation_scale=6, lw=0.8, color="#8A8A8A",
                                     shrinkA=0, shrinkB=0, zorder=3))

    heads = [("a", "Question sets and audit"), ("b", "Model runs"), ("c", "Calibration analysis"),
             ("d", "Certified rules")]
    ytop0 = Hmm - 7.5
    for x, (ch, title) in zip(xs, heads):
        ax.text(x, Hmm - 2.6, ch, fontsize=9, fontweight="bold", color=INK, va="center", ha="left")
        ax.text(x + 4.2, Hmm - 2.7, title, fontsize=7.5, fontweight="bold", color=INK, va="center", ha="left")
        ax.plot([x, x + cw], [Hmm - 5.6, Hmm - 5.6], color=INK, lw=0.6)
    for x in xs[:-1]:  # the stages follow one another
        ax.add_patch(FancyArrowPatch((x + cw + 0.9, Hmm - 2.7), (x + cw + gap - 0.9, Hmm - 2.7), arrowstyle="-|>",
                                     mutation_scale=6, lw=0.8, color="#8A8A8A", shrinkA=0, shrinkB=0))
    vgap = 3.4

    # a. question sets
    x = xs[0]
    y = box(x, ytop0, "BanglaMedQA", ["native Bangla questions",
                                      f"{n(f['banglamedqa_rows'])} rows, {n(f['banglamedqa_repeated_rows'])} repeated",
                                      f"{n(f['banglamedqa_usable'])} distinct and scorable"], (NATIVE, "D"))
    y = box(x, y - vgap, "BanglaMMedBench", ["machine translated into Bangla",
                                             f"{n(f['translated_rows'])} translated rows"], (BN, "s"))
    ax.text(x + cw / 2, y - vgap / 2, "+", fontsize=8, color="#8A8A8A", va="center", ha="center")
    y = box(x, y - vgap, "MMedBench, English", [f"{n(f['english_pool'])} questions searched",
                                                 "for each English original"], (EN, "o"))
    down(x + cw / 2, y - 0.3, y - vgap + 0.3)
    box(x, y - vgap, f"{n(f['paired_usable'])} paired questions",
        ["the same question in two languages", f"{n(f['verified_pairs'])} rows matched, "
         f"{n(f['pairs_from_training_split'])} of them",
         "from the MMedBench training split"], fill="#EEF4F9", edge="#9DBBD1")

    # b. model runs
    x = xs[1]
    names = B.MODELS
    y = box(x, ytop0, f"{['Zero', 'One', 'Two', 'Three', 'Four', 'Five'][f['n_models']]} language models",
            [", ".join(names[:2]) + ",", ", ".join(names[2:4]) + ",", names[4], "temperature 0, no fine-tuning"])
    down(x + cw / 2, y - 0.3, y - vgap + 0.3)
    y = box(x, y - vgap, "Forced-answer prompt", ["one option, A to D", "stated confidence, 0 to 100",
                                                  "asked in Bangla and in English"])
    y = box(x, y - vgap, "Abstention prompt", ["the same, with \u201cI don\u2019t know\u201d", "allowed as an answer"])
    box(x, y - vgap, "Token probability", ["of the chosen letter, where", "the interface returns it"])

    # c. calibration analysis
    x = xs[2]
    y = box(x, ytop0, "Calibration in Bangla", ["accuracy, expected calibration", "error, AUROC of stated confidence",
                                                "native and translated questions"])
    y = box(x, y - vgap, "Same question, two languages", ["change in accuracy and in",
                                                          "confidence, Bangla minus English",
                                                          "confident errors traced to English"])
    box(x, y - vgap, "Remedies inside the model", ["permission to abstain", "recalibration of stated confidence",
                                                   "token probability"])

    # d. certified rules
    x = xs[3]
    y = box(x, ytop0, "Agreement signals", ["from the forced-answer replies:", "one model, Bangla against English",
                                           "vote of five Bangla answers", "vote of all ten answers"])
    down(x + cw / 2, y - 0.3, y - vgap + 0.3)
    alphas = ", ".join(f"{100 * a:.0f}" for a in f["alphas"])
    y = box(x, y - vgap, "Certification", [f"{f['n_calibration']} calibration, {f['n_test']} test questions",
                                           f"{n(f['n_splits'])} random splits",
                                           f"Clopper\u2013Pearson bound, \u03b4 = {f['delta']:.2f}",
                                           f"error targets {alphas}%"])
    down(x + cw / 2, y - 0.3, y - vgap + 0.3)
    box(x, y - vgap, "Answer or abstain", ["compared across three settings:", "Bangla only, translation assisted,",
                                           "English reference"], fill="#EEF4F9", edge="#9DBBD1")
    # e. the agreement rule for one question
    ys = strip
    ax.text(0, ys - 2.6, "e", fontsize=9, fontweight="bold", color=INK, va="center", ha="left")
    ax.text(4.2, ys - 2.7, "The agreement rule for one question", fontsize=7.5, fontweight="bold", color=INK,
            va="center", ha="left")
    ax.plot([0, Wmm], [ys - 5.6, ys - 5.6], color=INK, lw=0.6)
    r1, r2, nh = ys - 11.0, ys - 19.6, 6.4

    def node(x0, x1, yc, text, h=nh, marker=None, fill="#F7F7F7", edge=RULE):
        ax.add_patch(FancyBboxPatch((x0, yc - h / 2), x1 - x0, h, boxstyle="round,pad=0,rounding_size=1.2", fc=fill,
                                    ec=edge, lw=0.6, zorder=2))
        if marker:
            ax.scatter([x0 + 3.2], [yc], s=17, color=marker[0], marker=marker[1], edgecolor="white", linewidth=0.5,
                       zorder=4)
        ax.text((x0 + x1) / 2 + (1.6 if marker else 0), yc, text, fontsize=6.3, color=INK, va="center", ha="center",
                zorder=4)

    def right(x0, x1, y0, y1=None):
        ax.add_patch(FancyArrowPatch((x0, y0), (x1, y0 if y1 is None else y1), arrowstyle="-|>", mutation_scale=6,
                                     lw=0.8, color="#8A8A8A", shrinkA=0, shrinkB=0, zorder=3))

    mid, tall = (r1 + r2) / 2, r1 - r2 + nh
    node(0, 34, r1, "Question in Bangla", marker=(BN, "s"))
    node(0, 34, r2, "Its English version", marker=(EN, "o"))
    node(43, 71, mid, "One language model", h=tall)
    node(80, 112, r1, "Answer in Bangla")
    node(80, 112, r2, "Answer in English")
    node(121, 147, mid, "Same option?", h=tall)
    node(156, Wmm, r1, "Yes: give the answer", fill="#EEF4F9", edge="#9DBBD1")
    node(156, Wmm, r2, "No: abstain")
    for y in (r1, r2):
        right(34.6, 42.4, y)
        right(71.6, 79.4, y)
        right(112.6, 120.4, y)
        right(147.6, 155.4, y)
    fig.savefig(HERE / "fig_overview.pdf")
    plt.close(fig)
    print("wrote fig_overview.pdf")


# ---------------------------------------------------------------- outcomes in the two languages
def _stack(ax, y, parts, total, height=0.62, min_label=5.5):
    left = 0.0
    for val, col, dark in parts:
        w = 100.0 * val / total
        ax.barh(y, w, left=left, height=height, color=col, edgecolor="white", linewidth=1.0, zorder=2)
        if w >= min_label:
            ax.text(left + w / 2, y, n(val), fontsize=5.8, color="white" if dark else INK, va="center", ha="center",
                    zorder=3)
        left += w


def fig_outcomes():
    o = R["outcomes"]
    fig, axes = plt.subplots(1, 2, figsize=(W2, 2.55), sharey=True)
    cats_a = [("both_right", "Right in both languages", LIGHT, False),
              ("right_in_english_only", "Right in English only", EN, True),
              ("right_in_bangla_only", "Right in Bangla only", BN, True),
              ("both_wrong", "Wrong in both", DARK, True)]
    cats_b = [("right_in_english", "Right in English", EN, True),
              ("same_wrong_option", "Same wrong option in English", DARK, True),
              ("different_wrong_option", "Different wrong option in English", MID, False)]
    rows = KEYS + ["ALL"]
    ypos = [0, 1, 2, 3, 4, 5.35]
    for ax in axes:
        B.grid(ax, "x")
        ax.set_xlim(0, 100)
        ax.set_xticks([0, 25, 50, 75, 100])
        ax.axhline(4.68, color=RULE, lw=0.6)
    ax = axes[0]
    for y, k in zip(ypos, rows):
        vals = [sum(o[m][c] for m in KEYS) if k == "ALL" else o[k][c] for c, *_ in cats_a]
        _stack(ax, y, [(v, col, dark) for v, (_, _, col, dark) in zip(vals, cats_a)], sum(vals))
    ax.set_yticks(ypos)
    ax.set_yticklabels([NAME[k] for k in KEYS] + ["All five models"])
    ax.tick_params(axis="y", length=0)
    ax.set_ylim(5.95, -0.6)
    ax.set_xlabel("Share of the paired questions (%)")
    ax.legend([Patch(fc=c, ec="white") for *_, c, _ in cats_a], [lab for _, lab, *_ in cats_a], loc="lower left",
              bbox_to_anchor=(-0.02, 1.0), ncol=2, fontsize=6.2, handlelength=1.1, handletextpad=0.4,
              columnspacing=1.2, borderaxespad=0.2)
    B.letter(ax, "a", x=-0.33, y=1.13)

    ax = axes[1]
    for y, k in zip(ypos, rows):
        cw_ = R["outcomes"]["confident_wrong_pooled"] if k == "ALL" else o[k]["confident_wrong"]
        vals = [cw_[c] for c, *_ in cats_b]
        _stack(ax, y, [(v, col, dark) for v, (_, _, col, dark) in zip(vals, cats_b)], sum(vals))
        ax.text(101.5, y, f"n = {n(cw_['n'])}", fontsize=5.8, color=INK2, va="center", ha="left", clip_on=False)
    ax.tick_params(axis="y", length=0)
    ax.set_xlabel("Share of wrong Bangla answers stated with confidence \u2265 90 (%)")
    ax.legend([Patch(fc=c, ec="white") for *_, c, _ in cats_b], [lab for _, lab, *_ in cats_b], loc="lower left",
              bbox_to_anchor=(-0.02, 1.0), ncol=2, fontsize=6.2, handlelength=1.1, handletextpad=0.4,
              columnspacing=1.2, borderaxespad=0.2)
    B.letter(ax, "b", x=-0.03, y=1.13)
    fig.subplots_adjust(wspace=0.16, right=0.93)
    B.save(fig, "fig_outcomes.pdf")


# ---------------------------------------------------------------- AUROC with intervals
def fig_ranking_ci():
    a = R["auroc"]
    series = [("agreement", "Agreement with its English answer", EN, "o", -0.25),
              ("confidence", "Stated confidence", BN, "s", 0.0),
              ("tokprob", "Token probability", TOK, "^", 0.25)]
    fig, ax = plt.subplots(figsize=(W1, 2.75))
    B.grid(ax, "x")
    ax.axvline(0.5, color="#9A9A9A", lw=0.8, ls=(0, (4, 3)))
    ax.text(0.505, 4.62, "chance", fontsize=5.8, color=INK2, va="center")
    for yi, k in enumerate(KEYS):
        if yi % 2 == 0:
            ax.axhspan(yi - 0.5, yi + 0.5, color="#F6F6F6", zorder=0, linewidth=0)
        for key, lab, col, mk, dy in series:
            if key not in a[k]:
                continue
            v, (lo, hi) = a[k][key]["auroc"], a[k][key]["ci95"]
            ax.plot([lo, hi], [yi + dy, yi + dy], color=col, lw=1.3, zorder=2, solid_capstyle="butt")
            ax.scatter(v, yi + dy, s=24, color=col, marker=mk, edgecolor="white", linewidth=0.8, zorder=3, label=lab)
            if key == "agreement":
                ax.text(hi + 0.008, yi + dy, f"{v:.2f}", fontsize=5.8, color=INK, va="center")
    ax.set_yticks(range(len(KEYS)))
    ax.set_yticklabels([NAME[k] for k in KEYS])
    ax.tick_params(axis="y", length=0)
    ax.set_xlim(0.45, 0.9)
    ax.set_ylim(4.85, -0.55)
    ax.set_xlabel("AUROC for right against wrong Bangla answers")
    h, l = ax.get_legend_handles_labels()
    keep = dict(zip(l, h))
    ax.legend([keep[s[1]] for s in series], [s[1] for s in series], loc="upper center", bbox_to_anchor=(0.4, -0.2),
              ncol=2, fontsize=6.3, handletextpad=0.3, columnspacing=1.2)
    B.save(fig, "fig_ranking_ci.pdf")


# ---------------------------------------------------------------- accuracy against coverage
def fig_selective():
    c = R["curves"]
    grid = np.array(c["coverage_grid"])
    use = grid >= 0.10
    fig, axes = plt.subplots(2, 3, figsize=(W2, 4.1))
    for i, (ax, k) in enumerate(zip(axes.flat, KEYS)):
        m = c["models"][k]
        B.grid(ax)
        base = 100 * m["bangla_accuracy"]
        ax.axhline(base, color="#9A9A9A", lw=0.8, ls=(0, (4, 3)), zorder=1)
        vals = [base, 100 * m["agreement_point"][1]]
        conf = 100 * np.array(m["confidence"])[use]
        ax.plot(100 * grid[use], conf, color=BN, lw=1.6, zorder=2)
        vals += list(conf)
        if "tokprob" in m:
            tok = 100 * np.array(m["tokprob"])[use]
            ax.plot(100 * grid[use], tok, color=TOK, lw=1.6, zorder=2)
            vals += list(tok)
        px, py = 100 * m["agreement_point"][0], 100 * m["agreement_point"][1]
        ax.scatter([px], [py], s=36, color=EN, marker="o", edgecolor="white", linewidth=0.9, zorder=4)
        lo = 5 * np.floor((min(vals) - 1.5) / 5)
        hi = min(100.0, 5 * np.ceil((max(vals) + 0.5) / 5))
        ax.set_ylim(lo, hi + (hi - lo) * 0.04)
        ax.set_xlim(8, 102)
        ax.set_xticks([25, 50, 75, 100])
        ax.text(11, base - (hi - lo) * 0.02, "all answered", fontsize=5.6, color=INK2, va="top", ha="left")
        ax.set_title(NAME[k], loc="left", pad=4)
        B.letter(ax, "abcdef"[i], x=-0.08, y=1.03)
    ax = axes.flat[5]
    B.grid(ax)
    votes = [("S2", "Vote of five Bangla answers", NATIVE, "D"), ("S3", "Vote of five English answers", "#8C8C8C", "o"),
             ("S4", "Vote of all ten answers", EN, "o")]
    for key, lab, col, mk in votes:
        pts = sorted({(100 * p["coverage"], 100 * p["accuracy"]) for p in c["votes"][key]})
        ax.plot([p[0] for p in pts], [p[1] for p in pts], color=col, lw=1.6, zorder=2)
        ax.scatter([p[0] for p in pts], [p[1] for p in pts], s=22, color=col, marker=mk, edgecolor="white",
                   linewidth=0.8, zorder=3, label=lab)
    ax.set_xlim(8, 102)
    ax.set_xticks([25, 50, 75, 100])
    ax.set_ylim(85, 100.6)
    ax.set_title("Votes across models", loc="left", pad=4)
    ax.legend(loc="lower left", fontsize=6.0, handletextpad=0.3, borderaxespad=0.3)
    B.letter(ax, "f", x=-0.08, y=1.03)
    for ax in axes[1]:
        ax.set_xlabel("Questions answered (%)")
    for ax in axes[:, 0]:
        ax.set_ylabel("Accuracy among answered (%)")
    h = [Line2D([], [], color=EN, marker="o", lw=0, markersize=5.2, markeredgecolor="white", markeredgewidth=0.7),
         Line2D([], [], color=BN, lw=1.6), Line2D([], [], color=TOK, lw=1.6),
         Line2D([], [], color="#9A9A9A", lw=0.8, ls=(0, (4, 3)))]
    fig.legend(h, ["Answer when the Bangla and English answers agree", "Most confident answers first (stated confidence)",
                   "Highest token probability first", "Every question answered"], loc="lower center", ncol=2,
               bbox_to_anchor=(0.5, -0.075), fontsize=6.4, handletextpad=0.5, columnspacing=2.0)
    fig.subplots_adjust(wspace=0.24, hspace=0.36)
    B.save(fig, "fig_selective.pdf")


# ---------------------------------------------------------------- certified coverage, medians and spread
def _ridge(ax, y, values, lo, hi, width, col, scale=0.82):
    bins = np.arange(lo, hi + width, width)
    cnt, edges = np.histogram(np.clip(values, lo, hi - 1e-9), bins=bins)
    if cnt.max() == 0:
        return
    hgt = scale * cnt / cnt.max()
    xs = np.repeat(edges, 2)[1:-1]
    ys = np.repeat(hgt, 2)
    ax.fill_between(xs, y, y - ys, color=col, alpha=0.85, linewidth=0, zorder=2)
    ax.plot([lo, hi], [y, y], color=RULE, lw=0.5, zorder=1)


def fig_certified():
    d = json.loads((B.SRC2 / "certified_splits.json").read_text())
    xs = [5, 10, 15, 20]

    def cov(key):
        return [100 * (d["selectors"][key][a]["median_test_coverage"] or 0) for a in ALPHAS]

    fig = plt.figure(figsize=(W2, 5.15))
    gs = fig.add_gridspec(2, 3, height_ratios=[1.0, 1.12], hspace=0.78, wspace=0.1)
    top = [fig.add_subplot(gs[0, i]) for i in range(3)]
    best_en = [max(a, b) for a, b in zip(cov("S3"), cov("CE_OssL"))]
    panels = [("a", "Bangla answers only", ["C_OssL", "S2", "T_Qwen"]),
              ("b", "Bangla and English answers", ["S4", "S1_OssL"]),
              ("c", "English answers (reference)", ["CE_OssL", "S3"])]
    look = {k: (lab, col, mk) for k, lab, col, mk, _ in RULES}
    for ax, (ch, title, keys) in zip(top, panels):
        B.grid(ax)
        if ch != "c":
            ax.plot(xs, best_en, color="#A8A8A8", lw=1.2, ls=(0, (4, 3)), zorder=1, label="Best English-answer rule")
        for key in keys:
            lab, col, mk = look[key]
            ys = cov(key)
            ax.plot(xs, ys, color=col, lw=1.8, zorder=2)
            ax.scatter(xs, ys, s=26, color=col, marker=mk, edgecolor="white", linewidth=0.9, zorder=3, label=lab)
        ax.set_title(title, loc="left", pad=4)
        ax.set_xticks(xs)
        ax.set_xlim(3.5, 21.5)
        ax.set_ylim(-4, 106)
        ax.set_yticks([0, 25, 50, 75, 100])
        if ch != "a":
            ax.tick_params(labelleft=False)
        ax.legend(loc="upper center", bbox_to_anchor=(0.5, -0.2), fontsize=6.0, handletextpad=0.3, ncol=1)
        B.letter(ax, ch, x=-0.04, y=1.04)
    top[0].set_ylabel("Questions answered (%)\nmedian of 1,000 splits")
    top[1].set_xlabel("Target error rate among answered questions, \u03b1 (%)")
    v = cov("S4")[0]
    top[1].annotate(f"{v:.1f}%", xy=(5, v), xytext=(7.6, v - 9), fontsize=6.0, color=INK, va="top", ha="left",
                    arrowprops=dict(arrowstyle="-", color=INK2, lw=0.6, shrinkA=0, shrinkB=3))

    bot = [fig.add_subplot(gs[1, i]) for i in range(3)]
    rep = SP["reported"]
    ypos = {"S2": 0, "C_OssL": 1, "T_Qwen": 2, "S1_OssL": 3.3, "S4": 4.3, "S3": 5.6, "CE_OssL": 6.6}
    specs = [("d", "0.05", "cov", "Each split, 5% target", "Questions answered (%)", 0, 100, 2.5),
             ("e", "0.1", "cov", "Each split, 10% target", "Questions answered (%)", 0, 100, 2.5),
             ("f", "0.1", "err", "Test error, 10% target", "Error among answered (%)", 0, 15, 0.5)]
    for ax, (ch, a, what, title, xlabel, lo, hi, width) in zip(bot, specs):
        ax.grid(axis="x", color=GRID, linewidth=0.6)
        ax.set_axisbelow(True)
        for key, lab, col, mk, _ in RULES:
            y = ypos[key]
            vals = np.array([100 * x for x in rep[key][a][what] if x is not None], float)
            if len(vals) == 0:
                continue
            _ridge(ax, y, vals, lo, hi, width, col)
            ax.scatter([np.median(vals)], [y], s=20, color="white", marker="o", edgecolor=INK, linewidth=0.9, zorder=4)
            if what == "err":
                above = 100 * float(np.mean(vals > 100 * float(a)))
                ax.text(hi + 0.25, y - 0.3, f"{above:.1f}%", fontsize=5.6, color=INK2, va="center", ha="left",
                        clip_on=False)
        if what == "err":
            ax.axvline(100 * float(a), color=INK, lw=0.8, ls=(0, (4, 3)), zorder=3)
            ax.text(1.017, 1.0, "above\ntarget", transform=ax.transAxes, fontsize=5.6, color=INK2, va="bottom",
                    ha="left", clip_on=False)
        ax.set_xlim(lo, hi)
        ax.set_ylim(7.05, -1.25)
        ax.set_xlabel(xlabel)
        ax.set_title(title, loc="left", pad=4)
        ax.spines["left"].set_visible(False)
        ax.tick_params(axis="y", length=0)
        ax.set_yticks(list(ypos.values()))
        ax.set_yticklabels([look[k][0] for k in ypos] if ch == "d" else [])
        B.letter(ax, ch, x=-0.04, y=1.03)
    pos0 = bot[0].get_position()
    shift = 0.165  # room for the rule names left of panel d
    total = bot[2].get_position().x1 - pos0.x0 - shift
    wpan = (total - 2 * 0.022) / 3
    for i, ax in enumerate(bot):
        p = ax.get_position()
        ax.set_position([pos0.x0 + shift + i * (wpan + 0.022), p.y0, wpan, p.height])
    B.save(fig, "fig_certified.pdf")


# ---------------------------------------------------------------- supplementary: strict sequence
def figS_strict():
    s = R["splits"]
    fig, axes = plt.subplots(1, 4, figsize=(W2, 2.3), sharey=True)
    for ax, a in zip(axes, ALPHAS):
        B.grid(ax, "x")
        for yi, (key, lab, col, mk, _) in enumerate(RULES):
            r = 100 * s["reported"][key][a]["coverage_q05_q25_median_q75_q95"][2]
            t = 100 * s["strict"][key][a]["coverage_q05_q25_median_q75_q95"][2]
            ax.plot([t, r], [yi, yi], color="#C9C9C9", lw=1.6, zorder=1)
            ax.scatter([t], [yi], s=44, facecolor="white", edgecolor=INK, marker="o", linewidth=0.9, zorder=2,
                       label="Pre-specified sequence (no skip)" if yi == 0 else None)
            ax.scatter([r], [yi], s=13, color=INK, marker="o", zorder=3,
                       label="Reported (small levels skipped)" if yi == 0 else None)
        ax.set_xlim(-6, 106)
        ax.set_xticks([0, 50, 100])
        ax.set_title(f"\u03b1 = {100 * float(a):.0f}%", loc="left", pad=4)
        ax.tick_params(axis="y", length=0)
    axes[0].set_yticks(range(len(RULES)))
    axes[0].set_yticklabels([r[1] for r in RULES])
    axes[0].invert_yaxis()
    fig.supxlabel("Median share of test questions answered over 1,000 splits (%)", fontsize=7, y=-0.02)
    h, l = axes[0].get_legend_handles_labels()
    fig.legend(h, l, loc="upper center", ncol=2, bbox_to_anchor=(0.6, 1.1), fontsize=6.4, handletextpad=0.3)
    fig.subplots_adjust(wspace=0.12)
    B.save(fig, "figS_strict.pdf")


# ---------------------------------------------------------------- supplementary: stated confidence
def figS_confidence():
    o = R["outcomes"]
    bins = [(0, 69, "<70"), (70, 79, "70\u201379"), (80, 84, "80\u201384"), (85, 89, "85\u201389"),
            (90, 94, "90\u201394"), (95, 99, "95\u201399"), (100, 100, "100")]
    fig, axes = plt.subplots(1, 5, figsize=(W2, 1.95), sharey=True)
    for i, (ax, k) in enumerate(zip(axes, KEYS)):
        B.grid(ax, "y")
        for j, (lg, col, lab) in enumerate((("en", EN, "English"), ("bn", BN, "Bangla"))):
            cnt = o[k]["confidence_counts"][lg]
            tot = sum(cnt.values())
            share = [100 * sum(c for v, c in cnt.items() if lo <= int(v) <= hi) / tot for lo, hi, _ in bins]
            ax.bar(np.arange(len(bins)) + (j - 0.5) * 0.4, share, width=0.36, color=col, edgecolor="white",
                   linewidth=0.5, zorder=2, label=lab if i == 0 else None)
        ax.set_xticks(range(len(bins)))
        ax.set_xticklabels([b[2] for b in bins], rotation=55, ha="right", rotation_mode="anchor", fontsize=5.8)
        ax.set_ylim(0, 100)
        ax.set_title(NAME[k], loc="left", pad=4)
        ax.tick_params(axis="x", length=0)
    axes[0].set_ylabel("Share of replies (%)")
    fig.supxlabel("Stated confidence", fontsize=7, y=-0.12)
    h, l = axes[0].get_legend_handles_labels()
    fig.legend(h, l, loc="upper center", ncol=2, bbox_to_anchor=(0.5, 1.12), fontsize=6.6, handletextpad=0.4,
               handlelength=1.1)
    fig.subplots_adjust(wspace=0.12)
    B.save(fig, "figS_confidence.pdf")


if __name__ == "__main__":
    fig_overview()
    fig_outcomes()
    fig_ranking_ci()
    fig_selective()
    fig_certified()
    figS_strict()
    figS_confidence()
