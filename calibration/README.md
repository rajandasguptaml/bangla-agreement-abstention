# Calibration study: code and aggregate results

This folder holds the code of the calibration measurement that the agreement analysis in this repository builds on: the audit of the two Bangla question sets, the pairing with the English originals, the model runs, the scoring, and the scripts behind the numbers, tables and figures of the manuscript "Calibration and certified abstention of language models on paired Bangla and English medical questions".

## What is here

| Path | What it holds |
|---|---|
| `scripts/` | Audit (`build_processed.py`, `inspect_*.py`), pairing (`fetch_mmedbench.py`, `pairing_embed.py`, `build_pairs.py`), runs (`build_manifest.py`, `run_model.py`, `run_tokprob.py`), scoring (`metrics.py`, `score_runs.py`, `score_tokprob.py`, `recalibrate.py`, `compare_languages.py`, `error_profile.py`), tables and figures (`make_numbers.py`, `make_tables.py`, `make_figures.py`, `make_nature_figures.py`) |
| `kaggle/` | Scripts that ran the local models and part of the API runs on Kaggle |
| `prompts/` | The prompt files, exactly as sent to the models |
| `run_manifest.json` | Every run: model, question set, prompt, settings and output file |
| `results/` | Aggregate results: audit and pairing counts, scores, calibration measures, language gaps |
| `manuscript_figures/` | Scripts for the figures, the added analyses and the supplementary tables of the merged manuscript |

## What is not here

- **Question texts** (`data/`). BanglaMedQA is tagged CC BY-SA 4.0 and MMedBench is released under CC BY-NC 4.0, so the texts are not redistributed. Get them from their authors' releases; `scripts/fetch_mmedbench.py` downloads MMedBench at a pinned revision and `scripts/build_processed.py` maps the raw files to the format the other scripts read.
- **Model replies** (`runs/`, about 180 MB).
- **Files that quote question text**: the error samples and the review sheets.
- `results/stage8_error_pool.json`, which predates the last gpt-oss-120b run. The counts in the manuscript come from `manuscript_figures/added_analysis.py`.

## Running

Scripts in `scripts/` and `kaggle/` find their inputs relative to this folder (`data/`, `runs/`, `results/`). The scripts in `manuscript_figures/` were written on the authors' machine: the constants near the top of each file (`AGR`, `CAL`, `SRC1`, `SRC2`, `SEL`) hold absolute paths to this repository and to the calibration folder, and must be changed before running.

API keys are read from the environment variable `GROQ_API_KEY`, or from a Kaggle secret with that label. No key is stored in the code.
