# Agreement-Based Abstention (paper 5) Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** Compute every number for paper 5 (agreement selectors, Clopper-Pearson certification, Bangla abstention cost) from the calibration study's forced-answer runs, reproducibly, with tests.

**Architecture:** One export step turns the calibration study's run files into a flat per-answer table (data/answers.csv, not committed). Pure functions for the bound, the selectors and the procedures; one analysis script writes results/*.json; make_numbers.py turns results into LaTeX macros; make_figures.py draws from results only.

**Tech Stack:** Python 3.12, numpy, scipy (beta quantile), pandas, scikit-learn (roc_auc_score), matplotlib, pytest.

**Spec:** docs/superpowers/specs/2026-12-21-agreement-abstention-design.md

## Global Constraints

- Forced-answer prompts only (conf_bn_v1, conf_en_v1); paired set; five models: llama3.1:8b, gemma3:12b, qwen3.8:27b, gpt-oss:20b, openai/gpt-oss-120b.
- First valid record per question (the calibration study's `metrics.load_run`); a parse failure = wrong answer and a disagreement.
- delta = 0.10; alpha grid = 0.05, 0.10, 0.15, 0.20; primary split seed 20261221, 500 calibration / 501 test; 1,000 random splits (seed 20261222).
- Confidence thresholds 50, 60, 70, 80, 90, 95, 100; token-probability thresholds 0.5, 0.6, 0.7, 0.8, 0.9, 0.95, 0.99.
- The calibration study's folder is read-only. data/ is git-ignored until the licence check.
- Every paper number comes from results/ through paper/generated/numbers.tex.

## Review Focus

- A model with no usable answer on a question: counts as wrong, never as agreeing, even if two models both failed to parse.
- A plurality tie (e.g. 2-2-1 among five): broken by the calibration-half accuracy ranking, never by test labels.
- No calibration question answered at a level (m = 0): bound is 1, level not certified, procedure stops.
- Token probability missing (gpt-oss-120b API, or a record without logprobs): that model is left out of the token-probability baseline, not treated as 0.
- An incomplete run (fewer than 1,001 valid-or-failed records): export refuses with an error naming the run.

---

### Task 1: Export the per-answer table

**Files:** Create `code/export_answers.py`, `tests/test_export.py`, `tests/fixtures/` (two tiny jsonl runs), `.gitignore`, `requirements.txt`

**Interfaces:**
- Produces: `data/answers.csv` with columns `id, model, lang ("bn"|"en"), answer ("A".."D" or ""), gold, conf (float or empty), tokprob (float or empty)`; function `export(calib_root: Path, out: Path) -> pd.DataFrame`.

- [ ] Test `test_export_counts_parse_failure_as_empty`: a fixture record with parsed_answer None → answer "" and conf empty.
- [ ] Test `test_export_refuses_incomplete_run`: a run missing an id raises `SystemExit` naming the run file.
- [ ] Implement by importing the calibration study's `metrics.load_run` and `score_tokprob.token_probability` from `<calib_root>/code/scripts` (sys.path insert), runs taken from its `run_manifest.json` (stage full, names `full:paired_{bn,en}:conf_*`, models above).
- [ ] Run `pytest tests/test_export.py -v` → PASS; run export on the real files; check 10,010 rows.
- [ ] Commit.

### Task 2: Clopper-Pearson bound and the two procedures

**Files:** Create `code/guarantee.py`, `tests/test_guarantee.py`

**Interfaces:**
- Produces: `cp_upper(k: int, m: int, delta: float) -> float`; `fixed_rule(errors: np.ndarray[bool], answered: np.ndarray[bool], delta) -> dict(m, k, bound)`; `fixed_sequence(levels: list[float], score: np.ndarray, errors: np.ndarray[bool], alpha, delta, higher_is_stricter=True) -> dict(level or None, m, k, bound)` (answer when score >= level; tests from the strictest level down, returns the last certified level).

- [ ] Tests: `cp_upper(0, 10, 0.1) == approx(1 - 0.1**0.1)`; `cp_upper(10, 10, .1) == 1`; `cp_upper(k, 0, .1) == 1`; monotone in k; `fixed_sequence` on a toy where the strictest level has m=0 returns None.
- [ ] Implement with `scipy.stats.beta.ppf(1 - delta, k + 1, m - k)`.
- [ ] `pytest tests/test_guarantee.py -v` → PASS. Commit.

### Task 3: Selectors

**Files:** Create `code/selectors.py`, `tests/test_selectors.py`

**Interfaces:**
- Consumes: answers.csv as a DataFrame.
- Produces: `wide(df) -> pd.DataFrame` indexed by id with columns `ans_<model>_<lang>`, `conf_…`, `tok_…`, `gold`; `same_model(w, model) -> (answered: bool[], answer: str[])`; `plurality(w, models, langs, rank: list[str]) -> (score: int[], answer: str[])` where score = number of voters agreeing with the plurality answer (empty answers never vote), ties broken by `rank` order.

- [ ] Tests: two empty answers do not agree; a 2-2-1 tie picks the answer of the higher-ranked model; score counts the winner's voters.
- [ ] Implement. `pytest tests/test_selectors.py -v` → PASS. Commit.

### Task 4: Analysis

**Files:** Create `code/analyze.py`, `tests/test_analyze.py`

**Interfaces:**
- Consumes: Tasks 2 and 3.
- Produces: `results/selection.json` (AUROC and accuracy at matched coverage per score, all 1,001 questions), `results/certified_primary.json` (per selector and alpha: level, calibration m/k/bound, test coverage and error), `results/certified_splits.json` (per selector and alpha over 1,000 splits: median coverage, median test error, share certified, share with all-data error > alpha), `results/abstention_cost.json` (per alpha: English reference, best Bangla-only, translation-assisted coverages and the two differences).
- Plurality rank for tie-breaks comes from calibration-half accuracy inside each split.

- [ ] Test on a synthetic 200-question table where model X is always right: S1 for X certifies alpha 0.05 with coverage 1.
- [ ] Implement; run `python code/analyze.py`; check that the S1 Qwen fixed-rule coverage is close to the feasibility note's 82.6% (sanity only, not a paper number).
- [ ] Commit.

### Task 5: Numbers, figures, paper skeleton, repository front matter

**Files:** Create `code/make_numbers.py`, `code/make_figures.py`, `paper/main.tex`, `paper/references.bib`, `README.md`, `LICENSE` (MIT), `CITATION.cff`, `ROADMAP.md`, `.github/workflows/tests.yml`

- [ ] `make_numbers.py` writes `paper/generated/numbers.tex`, one macro per number with a `% file: key` comment; test that every macro name is alphabetic.
- [ ] Figures: coverage against guaranteed error per deployment setting; agreement versus confidence selection curves.
- [ ] Paper sections in the order of the spec; references as search queries plus candidates (no citation from memory).
- [ ] CI runs pytest on the synthetic fixtures only (no data/).
- [ ] Commit.
