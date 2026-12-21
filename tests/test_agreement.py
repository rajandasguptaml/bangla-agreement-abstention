import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "code"))
import agreement as S  # noqa: E402


def table(rows):
    """rows: list of (id, model, lang, answer, gold)."""
    return pd.DataFrame([{"id": i, "model": m, "lang": lg, "answer": a, "gold": g, "conf": "", "tokprob": ""}
                         for i, m, lg, a, g in rows])


def test_wide_has_one_row_per_question():
    w = S.wide(table([("q1", "x", "bn", "A", "A"), ("q1", "x", "en", "B", "A"), ("q2", "x", "bn", "", "C"),
                      ("q2", "x", "en", "C", "C")]))
    assert list(w.index) == ["q1", "q2"]
    assert w.loc["q1", "ans_x_en"] == "B" and w.loc["q2", "gold"] == "C"


def test_same_model_two_parse_failures_do_not_agree():
    w = S.wide(table([("q1", "x", "bn", "", "A"), ("q1", "x", "en", "", "A"),
                      ("q2", "x", "bn", "B", "A"), ("q2", "x", "en", "B", "A")]))
    answered, answer = S.same_model(w, "x")
    assert answered.tolist() == [False, True]
    assert answer[1] == "B"


def test_plurality_tie_goes_to_higher_ranked_model_and_empty_never_votes():
    rows = [("q1", m, "bn", a, "A") for m, a in [("m1", "A"), ("m2", "A"), ("m3", "B"), ("m4", "B"), ("m5", "")]]
    w = S.wide(table(rows))
    score, answer = S.plurality(w, ["m1", "m2", "m3", "m4", "m5"], ["bn"], rank=["m3", "m1", "m2", "m4", "m5"])
    assert answer[0] == "B" and score[0] == 2


def test_plurality_all_failed_gives_score_zero_and_empty_answer():
    w = S.wide(table([("q1", "m1", "bn", "", "A"), ("q1", "m2", "bn", "", "A")]))
    score, answer = S.plurality(w, ["m1", "m2"], ["bn"], rank=["m1", "m2"])
    assert score[0] == 0 and answer[0] == ""


def test_correct_marks_empty_answer_wrong():
    assert S.correct(np.array(["A", "", "B"]), np.array(["A", "A", "C"])).tolist() == [True, False, False]
