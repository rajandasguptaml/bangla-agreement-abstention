# CERTA redesign Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** Rebuild CERTA's pages as Home, Ask, Practise and For researchers, students first, with short CSS animations.

**Architecture:** Stay in Streamlit (approach A). Pure HTML builders for the animated parts go in `app/visuals.py`, the card-game logic in `app/practise.py`, both unit-tested without Streamlit. `app/streamlit_app.py` keeps the pages and wires them together; the old Test page body moves under For researchers unchanged in behaviour.

**Tech Stack:** Python 3.12, Streamlit 1.68 (`streamlit.testing.v1.AppTest`), pytest, CSS keyframes in `app/ui.css`, Playwright (msedge, venv `E:\venvs\shots`) for the visual check.

**Spec:** `docs/superpowers/specs/2026-12-23-certa-redesign-design.md`

## Global Constraints

- No new model calls, prompts, rules, thresholds or numbers; every figure from `RES` (`results/certified_primary.json`) or the recorded study.
- English default; Bangla interface uses `num`/`pct` for Bangla digits.
- Every page renders without `data/answers.csv` / `data/questions.json`.
- Animations 0.3-0.6 s, CSS only, all off under `@media (prefers-reduced-motion: reduce)`.
- Never say the guarantee covers a visitor's own question or a single answer; every Ask answer carries the not-medical-advice line.
- Test venv: `E:\venvs\bangla-agreement-app\Scripts\python.exe -m pytest -q`; all existing behaviours in `tests/test_app_core.py` stay green.
- Commit only when the user asks.

## Review Focus

1. Language switch in the middle of a Practise round: the round, its position and the score must survive (state keyed independent of language).
2. Practise when `questions.json` is missing but `answers.csv` exists: the pool is empty, so the page must show the info message, not crash on `deal([])`.
3. A recorded answer that could not be read (`None` letter) in the lanes: shown as a dash, counted as "not sure", never as agreement.
4. Ask with no owner key: the Settings popover must open by itself to the key field (today's expander is `expanded=not owners`), so a visitor is not stuck.
5. Narrow phone width (390 px): lanes and the four answer buttons must not overflow.

---

### Task 1: Animated HTML builders

**Files:**
- Create: `app/visuals.py`
- Modify: `app/ui.css`
- Test: `tests/test_visuals.py`

**Interfaces:**
- Produces:
  - `lanes(bn: str | None, en: str | None, bn_label: str, en_label: str, result: str, play: bool = True) -> str`. Returns one `<div class="cx-lanes agree|split">` with two lane rows and a result row; a `None` letter renders as `—`; `agree` only when both letters are present and equal; `play=False` adds class `still` (no animation, for history bubbles).
  - `steps(items: list[tuple[str, str]]) -> str`: numbered step cards (`cx-steps`), each `(title, sentence)`, staggered by `style="--i:N"`.
  - `flip(front_html: str, back_html: str) -> str`: a `cx-card` whose back is shown with the flip animation.
  - All text escaped with `html.escape`; caller-provided HTML only in `flip`.

- [ ] **Step 1: Write the failing tests**

```python
from app import visuals as V

def test_lanes_agree_when_letters_match():
    h = V.lanes("B", "B", "Bangla", "English", "Answer: B")
    assert 'cx-lanes agree' in h and h.count("cx-lane ") == 2 and "Answer: B" in h

def test_lanes_split_when_letters_differ_or_missing():
    assert "cx-lanes split" in V.lanes("A", "B", "Bangla", "English", "Not sure")
    h = V.lanes(None, None, "Bangla", "English", "Not sure")
    assert "cx-lanes split" in h and h.count("—") == 2

def test_lanes_escape_and_still():
    h = V.lanes("<b>", "B", "<i>", "English", "x", play=False)
    assert "<b>" not in h and "&lt;i&gt;" in h and "still" in h

def test_steps_numbered_in_order():
    h = V.steps([("Translate", "a"), ("Compare", "b"), ("Certify", "c")])
    assert h.index("Translate") < h.index("Compare") < h.index("Certify") and "--i:2" in h
```

- [ ] **Step 2: Run to verify they fail** — `pytest tests/test_visuals.py -q` → FAIL (module missing).
- [ ] **Step 3: Implement `app/visuals.py`** and add to `app/ui.css`: `.cx-lanes`, `.cx-lane` (fill keyframe 0.45 s, English lane delayed 0.3 s), `.cx-result` (merge: slide-in green 0.4 s after lanes; split: amber shake-free fade), `.cx-steps` (fade-up 0.35 s with `animation-delay: calc(var(--i) * .15s)`), `.cx-card` (rotateY flip 0.5 s), `.still *{animation:none}`, and one `@media (prefers-reduced-motion: reduce){ .cx-lanes *, .cx-steps *, .cx-card, .cx-hero * { animation: none !important; transition: none !important; } }`. Lanes stack vertically under 480 px.
- [ ] **Step 4: Run** `pytest tests/test_visuals.py -q` → PASS.

### Task 2: Practise logic

**Files:**
- Create: `app/practise.py`
- Test: `tests/test_practise.py`

**Interfaces:**
- Produces:
  - `ROUND = 10`
  - `deal(pool: list[int], rng: random.Random, n: int = ROUND) -> list[int]`: up to `n` distinct items of `pool` in random order; `[]` for an empty pool.
  - `tally(done: list[dict]) -> dict`: each item `{"pick": str, "gold": str, "answered": bool, "answer": str | None}`; returns `{"n", "you", "certa_answered", "certa_right", "certa_held"}`.

- [ ] **Step 1: Write the failing tests**

```python
import random
from app import practise as P

def test_deal_draws_distinct_cards():
    d = P.deal(list(range(50)), random.Random(1))
    assert len(d) == 10 and len(set(d)) == 10 and set(d) <= set(range(50))

def test_deal_small_and_empty_pools():
    assert sorted(P.deal([3, 4], random.Random(1))) == [3, 4]
    assert P.deal([], random.Random(1)) == []

def test_tally_counts_student_and_certa():
    done = [{"pick": "A", "gold": "A", "answered": True, "answer": "A"},
            {"pick": "B", "gold": "C", "answered": True, "answer": "D"},
            {"pick": "C", "gold": "C", "answered": False, "answer": None}]
    assert P.tally(done) == {"n": 3, "you": 2, "certa_answered": 2, "certa_right": 1, "certa_held": 1}
```

- [ ] **Step 2: Run to verify they fail.**
- [ ] **Step 3: Implement** with `rng.sample(pool, min(n, len(pool)))`.
- [ ] **Step 4: Run** → PASS.

### Task 3: Navigation, Home, For researchers

**Files:**
- Modify: `app/streamlit_app.py`, `app/shell.py` only if `page_paths` needs the new list
- Modify: `tests/test_app_pages.py`, `tests/test_signin_off.py` if they name old pages

**Interfaces:**
- Consumes: `V.lanes`, `V.steps` (Task 1).
- Produces: pages keyed `home`, `ask`, `practise`, `research` in `PAGES`; `CERTA_DEFAULT_PAGE` accepts those keys (default `home`); `page_paths=["", "ask", "practise", "research"]`.

- [ ] **Step 1: Write the failing tests** in `tests/test_app_pages.py`: parametrize pages over `["home", "ask", "practise", "research"]` for with/without data; `test_home_shows_promise_from_results` asserts `"4.8%"` and `"92"` in text (from `RES`, not typed) and `"not medical advice"` (case-insensitive); with data, `research` keeps the old Test assertions (`selectbox[0].value == "S1_OssL"`, `"Same?"`, Bangla switch keeps `S4`, `"এক?"`, `"৯.৮%"`); without data, `research` shows `"not certified"` and `"92.4%"` and the not-included info.
- [ ] **Step 2: Run to verify they fail.**
- [ ] **Step 3: Implement**: `page_home()` (headline, `cx-hero` lanes loop built from two demo examples written in the file with a comment saying they are not from the dataset, Ask/Practise `st.page_link` buttons, researchers link, promise line from `RULES_RES[C.LIVE_RULE][str(C.LIVE_ALPHA)]` and `N_TEST`, calm line); `page_research()` = `V.steps` for translate/compare/certify, then the current `page_how` cards and `results_table()`, then a bordered "Explore the test questions" section holding the current `page_test` body (rule/target/question controls, decision tile, Same? table) without its own header; delete `page_test`/`page_how` and the `banner()` box use there (keep one calm caption line).
- [ ] **Step 4: Run the full suite** → PASS.

### Task 4: Practise page

**Files:**
- Modify: `app/streamlit_app.py`
- Test: `tests/test_app_pages.py`

**Interfaces:**
- Consumes: `P.deal`, `P.tally`, `P.ROUND` (Task 2); `V.flip` (Task 1); `C.decide(S, C.LIVE_RULE, C.LIVE_ALPHA, i)`.
- Produces: session keys `px_deck: list[int]`, `px_pos: int`, `px_done: list[dict]`, `px_pick: str | None` (language-independent).

- [ ] **Step 1: Write the failing tests** (data-gated): `test_practise_round_flow` opens `practise`, clicks the button labelled `"A"`, asserts the reveal text contains `"Correct answer"` and a score line `"You "`; clicks `"Next card"`, asserts card position `2 / 10` (or `২ / ১০` in Bangla); switches language mid-round and asserts `px_pos` and `px_done` unchanged. Not data-gated: `test_practise_without_question_text` with an empty data dir shows an info message and a link to Ask.
- [ ] **Step 2: Run to verify they fail.**
- [ ] **Step 3: Implement `page_practise()`**: pool = test positions whose question id is in `S.questions`; deal on first visit or "New round" with `random.Random()`; show `show_item` (Bangla default, segmented switch for English) and four answer buttons in one horizontal container; on pick store `px_pick`; reveal via `V.flip`: CERTA's tile (answered letter, or amber "Not sure") then correct answer, and You/CERTA right-or-wrong; score line from `P.tally(px_done + current)`; "Next card" appends to `px_done`; after `P.ROUND` a summary with the score and "New round". One teaching sentence: when CERTA holds back, check your textbook.
- [ ] **Step 4: Run the full suite** → PASS.

### Task 5: Ask page changes

**Files:**
- Modify: `app/streamlit_app.py`
- Test: `tests/test_app_pages.py`

**Interfaces:**
- Consumes: `V.lanes` (Task 1). `answer()` and `C.live_session` unchanged.

- [ ] **Step 1: Write the failing tests**: `test_ask_has_no_warning_box_and_key_in_settings` (no `at.warning` on first render with an owner key set in env; a text input labelled "Groq API key or Hugging Face token" exists); existing `test_chat_asks_for_options_and_needs_a_key` and `test_example_button_fills_the_chat` still pass; a `bot_bubble` render test feeding a stored answer message `{"kind": "answer", "res": {"answered": False, "answer": None, "bn": ("A", None), "en": ("B", None), "en_item": item}, "item": item}` via session state asserts `"cx-lanes split"` and `"Not medical advice"` in the markdown.
- [ ] **Step 2: Run to verify they fail.**
- [ ] **Step 3: Implement**: replace `st.warning(BANNER + LIVE_NOTE)` with one `st.caption`; `bot_bubble` uses `V.lanes(bn, en, ...)` (`play=False` for every message except the newest) then the result tile with option text, then the not-medical-advice line and the translation expander; replace the key expander with `st.popover(label, ...)` holding the same input and help (label "Settings" with owners, "Add your key (needed)" without; without owners also show the caption above the chat as today).
- [ ] **Step 4: Run the full suite** → PASS.

### Task 6: Visual check and docs

**Files:**
- Modify: `README.md` (pages list), module docstring of `app/streamlit_app.py`, `app/build_space.py` card text if it names pages
- Create: screenshots in the scratchpad only

- [ ] **Step 1:** Restart CERTA on port 8602 (stop only pid 16268, which this session started), then take Playwright screenshots of all four pages in light and dark at 1280 px and 390 px, plus a Practise reveal and an Ask answer; check for overflow and label collisions; fix and re-shoot.
- [ ] **Step 2:** Check reduced motion: Playwright `reduced_motion="reduce"` and assert computed `animation-name` is `none` on `.cx-lane`.
- [ ] **Step 3:** Update README and docstrings; run the full suite → all pass.
- [ ] **Step 4:** Report to the user; commit only on their yes.
