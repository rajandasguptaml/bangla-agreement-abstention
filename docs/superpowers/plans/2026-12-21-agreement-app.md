# Agreement abstention app implementation plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** A two-tab Streamlit app (recorded test questions; live Bangla question through gpt-oss-120b) deployable as a Hugging Face Space.

**Architecture:** `app/core.py` holds all logic, tested without a network; `app/streamlit_app.py` is a thin interface. Recorded decisions reuse `code/analyze.py` selectors and the certified levels in `results/certified_primary.json`.

**Tech Stack:** Python 3.12, Streamlit, pandas, numpy, scipy, scikit-learn, requests, pytest.

**Spec:** docs/superpowers/specs/2026-12-21-agreement-app-design.md

## Global Constraints

- Model `openai/gpt-oss-120b`, base URL `https://api.groq.com/openai/v1`, temperature 0, seed 0, max_tokens 4096.
- Prompts are byte-identical copies of the calibration study's `conf_bn_v1.json` and `conf_en_v1.json`.
- Key read only from the environment variable `GROQ_API_KEY`; never logged, written or shown.
- Daily cap from `DAILY_LIMIT` (default 30 live questions per UTC day).
- `data/` stays git-ignored; the app runs without `data/questions.json`.

## Review Focus

- A reply with no JSON, bad JSON or a letter outside A-D: counts as no answer, and the app abstains (two failures never agree).
- A translation reply that is not valid JSON with all five fields: the app stops with a message and does not ask the models.
- Groq error or timeout: shown as an error, the question is not counted as answered, the cap is still charged (calls were made).
- Cap reached: the live form refuses before any call.
- A rule not certified at the chosen target (for example the Bangla vote at 5%): tab 1 says it certified nothing and abstains on every question.

---

### Task 1: Question export

**Files:** Create `code/export_questions.py`; Test `tests/test_export_questions.py`.

**Interfaces:** Produces `export_questions(calib_root, out) -> dict` mapping id to `{"bn": {question, A, B, C, D}, "en": {...}}` for the `paired_bn_en` set.

- [ ] Test on a temporary fake calibration tree: two ids, both languages kept, ids outside the set dropped, missing English item exits.
- [ ] Implement; run the test; run on the real tree (1,001 items).

### Task 2: Core logic for recorded questions

**Files:** Create `app/__init__.py`, `app/core.py`; Test `tests/test_app_core.py`.

**Interfaces:** Produces `load_study(root) -> Study` (fields `w`, `sel`, `cal`, `test`, `rules`, `questions`), `RULES` (selector key -> English and Bangla label), `decide(study, key, alpha, i) -> dict(certified, level, answered, answer, gold, correct, score)`, `voters(study, i) -> list[dict(model, lang, answer, conf)]`.

- [ ] Test: for every rule in `RULES` and every alpha, recomputing `analyze.certify` on the study's split gives the level and test coverage stored in `results/certified_primary.json` (the app and the paper agree).
- [ ] Test: S1_OssL answers question i exactly when its Bangla and English answers match; an uncertified rule abstains.
- [ ] Implement; run tests.

### Task 3: Core logic for live questions

**Files:** Modify `app/core.py`; Create `app/prompts/conf_bn_v1.json`, `app/prompts/conf_en_v1.json`; Test `tests/test_app_core.py`.

**Interfaces:** Produces `parse_reply(raw) -> (letter or "", conf or None)`, `parse_translation(raw) -> dict or None`, `ask_live(item_bn, chat) -> dict(en_item, bn, en, answered, answer)` where `chat(messages) -> str` is injected, `groq_chat(key, post=requests.post)`, `DailyCounter(path, limit)` with `remaining()` and `charge()`.

- [ ] Tests: parser cases from Review Focus; prompts equal the calibration files; `ask_live` with a fake chat answers on agreement, abstains on disagreement and on a parse failure, and raises on a bad translation; counter refuses at the limit and resets on a new UTC day.
- [ ] Implement; run tests.

### Task 4: Streamlit interface and deployment files

**Files:** Create `app/streamlit_app.py`, `app/requirements.txt`, `app/README_space.md`; Modify `README.md`, `DECISIONS.md`, `.gitignore`.

- [ ] Build both tabs with Bangla and English labels, the banner (not a clinical tool; live answers and translation outside the guarantee), and the cap message.
- [ ] Run locally; check both tabs in the browser (live tab with one question, key from the user environment variable only).
- [ ] Commit (no data, no key).
