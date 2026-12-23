"""Practise: a round deals distinct cards; the tally counts the student's score and CERTA's decisions."""
import random

from app import practise as P


def test_deal_draws_distinct_cards():
    d = P.deal(list(range(50)), random.Random(1))
    assert len(d) == P.ROUND == 10 and len(set(d)) == 10 and set(d) <= set(range(50))


def test_deal_small_and_empty_pools():
    assert sorted(P.deal([3, 4], random.Random(1))) == [3, 4]
    assert P.deal([], random.Random(1)) == []


def test_tally_counts_student_and_certa():
    done = [{"pick": "A", "gold": "A", "answered": True, "answer": "A"},
            {"pick": "B", "gold": "C", "answered": True, "answer": "D"},
            {"pick": "C", "gold": "C", "answered": False, "answer": None}]
    assert P.tally(done) == {"n": 3, "you": 2, "certa_answered": 2, "certa_right": 1, "certa_held": 1}


def test_tally_of_nothing_is_zero():
    assert P.tally([]) == {"n": 0, "you": 0, "certa_answered": 0, "certa_right": 0, "certa_held": 0}


def test_a_second_pick_does_not_change_the_first():
    state = {"px_pick": None}
    P.pick(state, "A")
    P.pick(state, "C")  # a second answer button clicked before the page redraws
    assert state["px_pick"] == "A"


def test_next_twice_records_the_card_once():
    state = {"px_pick": "A", "px_pos": 0, "px_done": []}
    card = {"pick": "A", "gold": "A", "answered": True, "answer": "A"}
    P.advance(state, card)
    P.advance(state, card)  # a double-click on Next card
    assert state["px_pos"] == 1 and state["px_done"] == [card] and state["px_pick"] is None
