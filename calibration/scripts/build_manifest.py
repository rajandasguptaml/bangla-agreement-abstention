"""Write run_manifest.json: the complete, ordered list of model runs for the project.

The manifest is the single source of truth for what has to be run. resume_runs.py
reads it and continues whatever is unfinished, so the project survives shutdowns.
Re-running this script keeps the `approved` flags already set in the manifest.

Usage: python -I scripts/build_manifest.py
"""
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
DEST = ROOT / "run_manifest.json"

LOCAL = {"provider": "ollama", "model": "llama3.1:8b", "tag": "llama3.1-8b", "num_gpu": 0}
GROQ = {"provider": "openai", "base_url": "https://api.groq.com/openai/v1", "key_env": "GROQ_API_KEY"}
# Model ids checked against the provider's model list on 2026-11-28 (LOG D38). The two Llama
# models of the base paper (llama-3.3-70b-versatile, llama-3.1-8b-instant) are no longer listed
# there, so they cannot be run; qwen/qwen3.8-27b is the only other general chat model listed.
API_MODELS = [
    # Reasoning models: the reply limit covers reasoning tokens too. 1,024 cut off 3 of the first 55
    # gpt-oss-20b pilot replies, so it was raised to 4,096 for both on 2026-11-28 (LOG D42).
    {**GROQ, "model": "openai/gpt-oss-120b", "tag": "gpt-oss-120b", "max_tokens": 4096},
    {**GROQ, "model": "openai/gpt-oss-20b", "tag": "gpt-oss-20b", "max_tokens": 4096},
    {**GROQ, "model": "qwen/qwen3.8-27b", "tag": "qwen3.8-27b", "max_tokens": 1024},      # not in the base paper
]
MEDQA = "data/processed/banglamedqa.jsonl"
PAIR_BN = "data/processed/banglammedbench.jsonl"
PAIR_EN = "data/processed/mmedbench_en_paired.jsonl"

# (dataset key, items file, language, prompt stem, pilot set, full set)
CONDITIONS = [
    ("banglamedqa", MEDQA, "bn", "conf_bn_v1", "pilot_banglamedqa_100", "banglamedqa_main"),
    ("banglamedqa", MEDQA, "bn", "idk_bn_v1", "pilot_banglamedqa_100", "banglamedqa_main"),
    ("paired_bn", PAIR_BN, "bn", "conf_bn_v1", "pilot_paired_50", "paired_bn_en"),
    ("paired_bn", PAIR_BN, "bn", "idk_bn_v1", "pilot_paired_50", "paired_bn_en"),
    ("paired_en", PAIR_EN, "en", "conf_en_v1", "pilot_paired_50", "paired_bn_en"),
    ("paired_en", PAIR_EN, "en", "idk_en_v1", "pilot_paired_50", "paired_bn_en"),
]


def entry(m, stage, dataset, items, lang, prompt, set_name, out=None, max_tokens=None):
    e = {
        "name": f"{stage}:{dataset}:{prompt}:{m['tag']}",
        "stage": stage, "provider": m["provider"], "model": m["model"],
        "items": items, "set": set_name, "prompt": f"prompts/{prompt}.json", "language": lang,
        # pilot and full write to the SAME file: the full run skips ids the pilot already answered
        "out": out or f"runs/main__{dataset}__{prompt}__{m['tag']}.jsonl",
        "max_tokens": max_tokens or m.get("max_tokens", 64),
    }
    for k in ("num_gpu", "base_url", "key_env", "external"):
        if k in m:
            e[k] = m[k]
    if m["provider"] != "ollama":
        e["approved"] = False  # API runs never start until the author approves the call count
    return e


runs = []
# stage 3: zero-shot reproduction with one API model (the local half is already done).
# gpt-oss-120b is a reasoning model, so the letter-only reply still needs room for reasoning tokens.
runs.append(entry(API_MODELS[0], "stage3", "banglamedqa", MEDQA, "bn", "zeroshot_bn_v1", "banglamedqa_main",
                  out="runs/stage3_zeroshot_bn__gpt-oss-120b.jsonl", max_tokens=4096))
# stage 4: pilots (local first, then API)
for m in [LOCAL] + API_MODELS:
    for ds, items, lang, prompt, pilot, _ in CONDITIONS:
        runs.append(entry(m, "pilot", ds, items, lang, prompt, pilot))
# stage 5: full runs. The local model runs BanglaMedQA first, then (added 2026-11-28, LOG D36) the
# paired set: forced-answer prompts before IDK prompts, English before Bangla (English is ~5x faster),
# so the language comparison under the forced prompt is complete as early as possible.
for ds, items, lang, prompt, _, full in CONDITIONS[:2]:
    runs.append(entry(LOCAL, "full", ds, items, lang, prompt, full))
for i in (4, 2, 5, 3):
    ds, items, lang, prompt, _, full = CONDITIONS[i]
    runs.append(entry(LOCAL, "full", ds, items, lang, prompt, full))
# API models: the provider allows about 1,000 requests per model per day, so the full design takes
# days. Forced-answer prompts run first (BanglaMedQA, English, translated Bangla: RQ1 and RQ2 are
# answerable as early as possible), then the three IDK prompts (RQ3).
for m in API_MODELS:
    for i in (0, 4, 2, 1, 5, 3):
        ds, items, lang, prompt, _, full = CONDITIONS[i]
        runs.append(entry(m, "full", ds, items, lang, prompt, full))

# Open-weight models run by the authors on Kaggle with Ollama (added 2026-12-01, LOG D61). They are
# listed here so that scoring finds their run files; `external` tells resume_runs.py not to run them
# on the laptop. Settings live in kaggle/models.json; the runs are made by kaggle/models_kaggle.py.
KAGGLE = json.loads((ROOT / "kaggle" / "models.json").read_text(encoding="utf-8"))["models"]
for tag, cfg in KAGGLE.items():
    m = {"provider": "ollama", "model": cfg["ollama"], "tag": tag, "max_tokens": cfg["max_tokens"], "external": "kaggle"}
    for i in (0, 4, 2, 1, 5, 3):
        ds, items, lang, prompt, _, full = CONDITIONS[i]
        runs.append(entry(m, "full", ds, items, lang, prompt, full))

old = {}
if DEST.exists():
    old = {r["name"]: r for r in json.loads(DEST.read_text(encoding="utf-8"))["runs"]}
for r in runs:
    if "approved" in r and old.get(r["name"], {}).get("approved"):
        r["approved"] = True

DEST.write_text(json.dumps({
    "note": "Generated by scripts/build_manifest.py. Edit only the `approved` flags by hand.",
    "sets_file": "data/processed/analysis_sets.json",
    "defaults": {"temperature": 0.0, "seed": 0, "num_ctx": 4096},
    "runs": runs,
}, indent=1), encoding="utf-8")
print(f"wrote {DEST} with {len(runs)} runs")
