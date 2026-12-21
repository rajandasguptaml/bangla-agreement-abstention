"""Finite-sample guarantee on the error rate among answered questions (selective risk).

cp_upper: one-sided Clopper-Pearson upper bound. If a rule is fixed before the calibration labels
are seen, P(true selective risk <= cp_upper(K, m, delta)) >= 1 - delta, where m is the number of
answered calibration questions and K the errors among them (Theorem 1 of the feasibility note).

fixed_sequence: choose among nested rules "answer when score >= level" by testing from the
strictest level down and stopping at the first level whose bound exceeds alpha; the last level
that passed is returned. The chosen rule has risk <= alpha with probability >= 1 - delta
(Theorem 2b), with no correction for the number of levels.
"""
import numpy as np
from scipy.stats import beta


def cp_upper(k, m, delta):
    """One-sided (1 - delta) Clopper-Pearson upper bound for k errors in m answered questions."""
    if m <= 0 or k >= m:
        return 1.0
    return float(beta.ppf(1 - delta, k + 1, m - k))


def fixed_rule(errors, answered, delta):
    """Bound for one rule fixed in advance. errors, answered: boolean arrays over calibration questions."""
    errors, answered = np.asarray(errors, bool), np.asarray(answered, bool)
    m = int(answered.sum())
    k = int((errors & answered).sum())
    return {"m": m, "k": k, "bound": cp_upper(k, m, delta)}


def min_answered(alpha, delta):
    """Smallest m for which zero errors in m answered questions certify alpha: m >= ln(delta) / ln(1 - alpha)."""
    return int(np.ceil(np.log(delta) / np.log(1 - alpha) - 1e-12))


def fixed_sequence(levels, score, errors, alpha, delta, skip_small=True):
    """Most permissive certified level of 'answer when score >= level', or level None.

    levels: candidate thresholds in any order; they are tested from the largest (strictest) down.
    skip_small: skip a level that answers fewer calibration questions than min_answered(alpha, delta);
    such a level cannot be certified even with no errors, and whether it is skipped depends on the
    scores only, never on the labels (DECISIONS.md, D3). With skip_small=False the walk stops there.
    Returns {"level", "m", "k", "bound"} for the chosen level (m, k, bound of the last test if none)."""
    score, errors = np.asarray(score, float), np.asarray(errors, bool)
    m_min = min_answered(alpha, delta)
    chosen = {"level": None, "m": 0, "k": 0, "bound": 1.0}
    for lv in sorted(levels, reverse=True):
        if skip_small and int((score >= lv).sum()) < m_min:
            continue
        r = fixed_rule(errors, score >= lv, delta)
        if r["bound"] > alpha:
            if chosen["level"] is None:
                chosen.update(m=r["m"], k=r["k"], bound=r["bound"])
            break
        chosen = {"level": lv, **r}
    return chosen
