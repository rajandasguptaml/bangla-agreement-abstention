"""Write the sheet for the author's translation review (limitations: machine-translated set).

A fixed-seed random sample of 50 paired questions, Bangla translation next to its English
original, with empty columns for the author's judgement. The file opens in Excel (UTF-8 with
BOM). An existing sheet is NEVER overwritten, because it may already hold the author's answers.

Usage: python -I scripts/make_review_sheets.py
Writes results/review/translation_review_50.csv
"""
import csv
import json
import random
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
SEED, N = 20261128, 50
dest = ROOT / "results" / "review" / "translation_review_50.csv"
if dest.exists():
    sys.exit(f"{dest} already exists; not overwritten (it may hold the author's answers)")


def read_jsonl(p):
    return {r["id"]: r for r in (json.loads(l) for l in Path(p).read_text(encoding="utf-8").splitlines() if l.strip())}


ids = json.loads((ROOT / "data/processed/analysis_sets.json").read_text(encoding="utf-8"))["paired_bn_en"]
bn = read_jsonl(ROOT / "data/processed/banglammedbench.jsonl")
en = read_jsonl(ROOT / "data/processed/mmedbench_en_paired.jsonl")
sample = sorted(random.Random(SEED).sample(sorted(ids), N))
dest.parent.mkdir(parents=True, exist_ok=True)
clean = lambda s: str(s).strip().strip('"').strip()
with open(dest, "w", encoding="utf-8-sig", newline="") as f:
    w = csv.writer(f)
    w.writerow(["no", "id", "correct_option", "bangla_question", "english_question",
                "bangla_A", "english_A", "bangla_B", "english_B", "bangla_C", "english_C", "bangla_D", "english_D",
                "meaning_preserved (yes / partly / no)", "medical_term_wrong (yes / no)",
                "an_option_is_wrong_or_changed (yes / no)", "correct_answer_still_correct_in_bangla (yes / no)", "notes"])
    for n, i in enumerate(sample, 1):
        b, e = bn[i], en[i]
        w.writerow([n, i, e["gold"], clean(b["question"]), clean(e["question"])]
                   + [clean(x[k]) for k in "ABCD" for x in (b, e)] + ["", "", "", "", ""])
print(f"wrote {dest}: {N} pairs (seed {SEED}) out of {len(ids)}")
