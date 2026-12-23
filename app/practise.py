"""Practise: the card game over the held-out test questions. Pure functions, so the page stays thin."""
ROUND = 10  # cards per round


def deal(pool, rng, n=ROUND):
    """Up to n distinct items of pool in random order ([] for an empty pool)."""
    return rng.sample(list(pool), min(n, len(pool)))


def tally(done):
    """done: one dict per played card with pick, gold, answered, answer. Returns the student's score and CERTA's."""
    answered = [d for d in done if d["answered"]]
    return {"n": len(done), "you": sum(d["pick"] == d["gold"] for d in done), "certa_answered": len(answered),
            "certa_right": sum(d["answer"] == d["gold"] for d in answered), "certa_held": len(done) - len(answered)}


def pick(state, letter):
    """Record the student's answer for the shown card; a second click before the page redraws changes nothing."""
    if state.get("px_pick") is None:
        state["px_pick"] = letter


def advance(state, card):
    """Keep the played card and move to the next; a second click on Next before the redraw changes nothing."""
    if state.get("px_pick") is None:
        return
    state["px_done"] = list(state["px_done"]) + [card]
    state["px_pos"] += 1
    state["px_pick"] = None
