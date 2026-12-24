# Answer Only When the Languages Agree

**Cross-lingual and cross-model abstention with a finite-sample error guarantee for Bangla medical question answering**

Code and results for the certified-abstention analysis of the manuscript "Calibration and certified abstention of language models on paired Bangla and English medical questions" (in preparation). The code of the calibration measurement is in `calibration/`. Code by Rajan Das Gupta.

![tests](https://github.com/rajandasguptaml/bangla-agreement-abstention/actions/workflows/tests.yml/badge.svg)

Large language models answer medical questions less accurately in Bangla than in English but state about the same
confidence in both, so their confidence cannot say which Bangla answers to trust. This repository tests agreement
instead: answer only when a model's Bangla and English answers agree, or when several models agree, and certify each
rule with a one-sided Clopper-Pearson bound so the error rate among answered questions stays below a chosen target
with probability at least 1 - delta.

No model is called here. The analysis reuses the forced-answer runs of the companion calibration study (five models,
1,001 paired Bangla-English exam questions).

## Main results (from `results/`)

| | gpt-oss-120b | Qwen 3.8 27B | gpt-oss-20b | Gemma 3 12B | Llama 3.1 8B |
|---|---|---|---|---|---|
| AUROC, Bangla-English agreement | 0.760 | 0.783 | 0.771 | 0.680 | 0.834 |
| AUROC, stated confidence | 0.734 | 0.611 | 0.718 | 0.564 | 0.528 |
| AUROC, token probability | not recorded | 0.824 | 0.568 | 0.675 | 0.575 |

Median share of questions answered under a certified rule (1,000 splits, delta = 0.10):

| Rule | 5% target | 10% target |
|---|---|---|
| Best Bangla-only rule | 0.0% | 95.6% |
| Vote of all ten Bangla and English answers | 58.1% | 87.0% |
| Best English rule | 82.8% | 100.0% |

The values above are copied from `paper/generated/numbers.tex`; rerun the pipeline to regenerate them.

## Reproduce

```
pip install -r requirements.txt
python -I code/export_answers.py --calib-root <path to the calibration study>   # writes data/answers.csv (not committed)
python -I code/analyze.py            # writes results/*.json (about 20 s on a CPU)
python -I code/make_numbers.py       # writes paper/generated/numbers.tex
python -I code/make_figures.py       # writes paper/figures/*.pdf
python -m pytest -q tests
```

`data/answers.csv` holds per-question answer letters derived from BanglaMedQA (CC BY-SA 4.0) and MMedBench
(CC BY-NC 4.0); it is released only after the licence check.

## App (research demo, not a clinical tool)

`app/streamlit_app.py` is CERTA (Certified Error-Rate via Translation Agreement), with three pages:

- **Home**: the idea in one screen: two example answer lanes (Bangla, English) that merge into an answer or split
  into "not sure", buttons to Ask and Practise, and the promise with the measured numbers from
  `results/certified_primary.json`.
- **Ask**: a chat. One message holds a Bangla multiple-choice question and its four options (ক) খ) গ) ঘ)
  or A) B) C) D)); gpt-oss-120b translates it, answers the Bangla and English versions with the study's prompts,
  and answers only when the two letters match; the answer is shown as the two lanes. The guarantee does not cover
  this page. Your own key goes in Settings.
- **Practise**: a 10-card round drawn from the 501 held-out test questions. Pick an answer, then the card turns to
  show CERTA's recorded decision (gpt-oss-120b agreement rule at a 10% target) and the correct answer, with a
  running score for you and for CERTA.
- **For researchers**: the three steps, the guarantee, the rules, the full results table, the limits, a replay of
  any test question under any certified rule and target (5, 10, 15 or 20%) with all ten recorded answers, privacy
  and the paper.

```
python -I code/export_questions.py --calib-root <path to the calibration study>   # writes data/questions.json (not committed)
pip install -r app/requirements.txt
streamlit run app/streamlit_app.py      # live tab: GROQ_API_KEY and/or HF_TOKEN (Groq first, Hugging Face when Groq's quota is used up; PROVIDER_ORDER); visitors may paste their own Groq key or HF token
python -I app/build_space.py            # assembles a Hugging Face Space folder in space/ (uploads nothing)
```

Questions asked on the owner's key or credits are capped by DAILY_LIMIT (default 30 a day); a visitor's own key is
not counted and is never stored; PER_VISITOR_LIMIT (default 5) caps one visit, and a failed question is given
back. COUNTER_PATH and EVENTS_PATH hold the day's count and daily event counts (never question text or keys);
put them on persistent storage to survive restarts. Without `data/answers.csv` (or `CERTA_DATA_DIR`) the app
still runs: Practise and the researchers' replay say the recorded questions are not included, the other pages work. The Bangla font
(Noto Sans Bengali, OFL) is served from `app/static`. Sign-in is off by default; `ACCOUNTS=on` turns on the
optional accounts (`app/accounts.py`, file at `ACCOUNTS_PATH`). The Space can also carry `data/answers.csv` and `data/questions.json` (`--include-data`), which wait for the licence check.

## Layout

| Path | What it holds |
|---|---|
| `code/guarantee.py` | Clopper-Pearson bound, fixed-rule certification, fixed-sequence threshold choice |
| `code/agreement.py` | same-model agreement and plurality votes |
| `code/analyze.py` | every selector, the primary split, 1,000 splits, the Bangla abstention cost |
| `results/` | all numbers in the paper |
| `app/` | the two-tab demo (`core.py` logic, `streamlit_app.py` interface, `build_space.py`) |
| `DECISIONS.md` | every decision and deviation from the pre-specified plan |
| `calibration/` | code and aggregate results of the calibration measurement this analysis builds on (audit, pairing, runs, scoring, figures); see its README |
| `docs/superpowers/specs/` | design and analysis plan, fixed before results |

## Licence

Code: MIT (see `LICENSE`).
