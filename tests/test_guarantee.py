import sys
from pathlib import Path

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "code"))
import guarantee as G  # noqa: E402


def test_cp_upper_zero_errors_closed_form():
    assert G.cp_upper(0, 10, 0.1) == pytest.approx(1 - 0.1 ** 0.1)


def test_cp_upper_all_wrong_or_nothing_answered_is_one():
    assert G.cp_upper(10, 10, 0.1) == 1.0
    assert G.cp_upper(0, 0, 0.1) == 1.0


def test_cp_upper_increases_with_errors():
    b = [G.cp_upper(k, 100, 0.1) for k in range(0, 30)]
    assert all(x < y for x, y in zip(b, b[1:]))


def test_cp_upper_covers_at_least_one_minus_delta():
    rng = np.random.default_rng(0)
    p, m = 0.1, 400
    k = rng.binomial(m, p, size=20000)
    cover = np.mean([G.cp_upper(int(x), m, 0.1) >= p for x in k])
    assert cover >= 0.89


def test_fixed_rule_counts_answered_errors_only():
    errors = np.array([True, False, True, False])
    answered = np.array([True, True, False, False])
    r = G.fixed_rule(errors, answered, 0.1)
    assert (r["m"], r["k"]) == (2, 1)
    assert r["bound"] == pytest.approx(G.cp_upper(1, 2, 0.1))


def test_fixed_sequence_returns_none_when_strictest_level_answers_nothing():
    score = np.array([1, 2, 2, 3])
    errors = np.zeros(4, bool)
    r = G.fixed_sequence([1, 2, 3, 4], score, errors, alpha=0.5, delta=0.1)
    assert r["level"] is None


def test_fixed_sequence_walks_down_to_most_permissive_certified_level():
    score = np.repeat([1, 2, 3], 200)
    errors = np.r_[np.ones(200, bool), np.zeros(400, bool)]  # level 1 adds only wrong answers
    r = G.fixed_sequence([1, 2, 3], score, errors, alpha=0.05, delta=0.1)
    assert r["level"] == 2 and r["m"] == 400 and r["k"] == 0
