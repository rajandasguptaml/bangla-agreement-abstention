import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "code"))
import agreement as A  # noqa: E402
import analyze as Z  # noqa: E402


def synthetic(n=600, seed=0):
    """Model x always right in both languages; model y right half the time, random otherwise."""
    rng = np.random.default_rng(seed)
    rows = []
    for q in range(n):
        gold = "ABCD"[q % 4]
        for lg in ("bn", "en"):
            rows.append({"id": f"q{q:04d}", "model": "x", "lang": lg, "answer": gold, "gold": gold,
                         "conf": 90, "tokprob": ""})
            y = gold if rng.random() < 0.5 else "ABCD"[(q + 1) % 4]
            rows.append({"id": f"q{q:04d}", "model": "y", "lang": lg, "answer": y, "gold": gold,
                         "conf": 90, "tokprob": ""})
    return A.wide(pd.DataFrame(rows))


def test_always_right_model_certifies_strict_alpha_with_full_coverage():
    w = synthetic()
    sel = Z.build_selectors(w, models=["x", "y"])
    cal, test = np.arange(0, 300), np.arange(300, 600)
    r = Z.certify(sel["S1_x"], cal, test, alpha=0.05)
    assert r["certified"] and r["test_coverage"] == 1.0 and r["test_error"] == 0.0


def test_uncertified_rule_answers_nothing():
    w = synthetic()
    sel = Z.build_selectors(w, models=["x", "y"])
    r = Z.certify(sel["C_y"], np.arange(0, 300), np.arange(300, 600), alpha=0.05)
    assert not r["certified"] and r["test_coverage"] == 0.0


def test_acc_at_coverage_resolves_ties_in_expectation():
    assert Z.acc_at_coverage([1, 1, 1, 1], [1, 0, 1, 0], 0.5) == pytest.approx(0.5)
    assert Z.acc_at_coverage([3, 2, 1, 0], [1, 1, 0, 0], 0.5) == pytest.approx(1.0)


def test_plurality_tie_break_uses_fixed_order_not_labels():
    w = synthetic(n=8)
    s1 = Z.build_selectors(w, models=["x", "y"])["S2"]["answer"]
    s2 = Z.build_selectors(w.assign(gold="A"), models=["x", "y"])["S2"]["answer"]
    assert (s1 == s2).all()
