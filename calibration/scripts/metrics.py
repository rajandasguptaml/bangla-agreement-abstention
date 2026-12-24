"""Shared metric functions for stages 6 and 7. Pure numpy/scipy; no I/O except load_run."""
import json
from pathlib import Path

import numpy as np
from scipy.stats import rankdata

LETTERS = ("A", "B", "C", "D")
COVERAGES = (1.0, 0.9, 0.8, 0.7, 0.6, 0.5)


def read_jsonl(p):
    return [json.loads(l) for l in Path(p).read_text(encoding="utf-8").splitlines() if l.strip()]


def load_run(path, ids):
    """id -> reply record for the wanted ids (the first reply, if a question has several).

    Records of failed calls (`error`) are left out. A failed call is not a reply: the question is
    asked again at the next start, and a run counts as complete only when every question has a
    reply. Until 2026-12-07 a question whose only record was a failed call was returned too and was
    scored as "no answer"; after a network outage wrote 2,702 such records, unfinished runs looked
    complete (LOG F34)."""
    ids = set(ids)
    last = {}
    if Path(path).exists():
        for rec in read_jsonl(path):
            if rec["id"] in ids and not rec.get("error") and rec["id"] not in last:
                last[rec["id"]] = rec
    return last


def ece(conf, correct, n_bins=10):
    """Expected calibration error, equal-width bins on [0, 1]; conf == 1.0 goes in the last bin."""
    conf, correct = np.asarray(conf, float), np.asarray(correct, float)
    if len(conf) == 0:
        return float("nan")
    b = np.minimum((conf * n_bins).astype(int), n_bins - 1)
    total = 0.0
    for k in range(n_bins):
        m = b == k
        if m.any():
            total += m.mean() * abs(correct[m].mean() - conf[m].mean())
    return float(total)


def reliability_bins(conf, correct, n_bins=10):
    conf, correct = np.asarray(conf, float), np.asarray(correct, float)
    b = np.minimum((conf * n_bins).astype(int), n_bins - 1)
    rows = []
    for k in range(n_bins):
        m = b == k
        rows.append({"bin_low": k / n_bins, "bin_high": (k + 1) / n_bins, "n": int(m.sum()),
                     "mean_confidence": float(conf[m].mean()) if m.any() else None,
                     "accuracy": float(correct[m].mean()) if m.any() else None})
    return rows


def brier(conf, correct):
    conf, correct = np.asarray(conf, float), np.asarray(correct, float)
    return float(np.mean((conf - correct) ** 2)) if len(conf) else float("nan")


def auroc(conf, correct):
    """AUROC of confidence as a score for correctness (ties get average ranks). NaN if one class is empty."""
    conf, correct = np.asarray(conf, float), np.asarray(correct, bool)
    n_pos, n_neg = int(correct.sum()), int((~correct).sum())
    if n_pos == 0 or n_neg == 0:
        return float("nan")
    r = rankdata(conf)
    return float((r[correct].sum() - n_pos * (n_pos + 1) / 2) / (n_pos * n_neg))


def selective_accuracy(conf, correct, coverage):
    """Accuracy on the most confident `coverage` share of answers. Ties at the cut-off are
    handled in expectation (a random subset of the tied group), so the result does not
    depend on file order when many answers share one confidence value."""
    conf, correct = np.asarray(conf, float), np.asarray(correct, float)
    n = len(conf)
    if n == 0:
        return float("nan")
    k = coverage * n
    if k <= 0:
        return float("nan")
    got, taken = 0.0, 0.0
    for v in np.unique(conf)[::-1]:
        m = conf == v
        size = m.sum()
        take = min(size, k - taken)
        got += take * correct[m].mean()
        taken += take
        if taken >= k - 1e-9:
            break
    return float(got / k)


def aurc(conf, correct):
    """Area under the risk-coverage curve (lower is better), ties handled as above."""
    n = len(conf)
    if n == 0:
        return float("nan")
    return float(np.mean([1 - selective_accuracy(conf, correct, (i + 1) / n) for i in range(n)]))


def bootstrap_ci(fn, arrays, n_boot=2000, seed=20261128):
    """Percentile 95% interval for fn(*arrays) resampling rows jointly. NaN replicates are dropped."""
    arrays = [np.asarray(a) for a in arrays]
    n = len(arrays[0])
    if n == 0:
        return [float("nan"), float("nan")]
    rng = np.random.default_rng(seed)
    vals = []
    for _ in range(n_boot):
        idx = rng.integers(0, n, n)
        v = fn(*[a[idx] for a in arrays])
        if not np.isnan(v):
            vals.append(v)
    if not vals:
        return [float("nan"), float("nan")]
    lo, hi = np.quantile(vals, [0.025, 0.975])
    return [float(lo), float(hi)]


def mcnemar_exact(b, c):
    """Two-sided exact McNemar p-value from the discordant counts b and c."""
    from scipy.stats import binomtest
    if b + c == 0:
        return 1.0
    return float(binomtest(min(b, c), b + c, 0.5).pvalue)
