"""Write the sheet for the author's manual check of the Bangla-English pairing (manuscript: Paired Question Set).

Uses the fixed spot-check sample that scripts/build_pairs.py wrote on 2026-11-23
(data/processed/pairing_spotcheck.csv, 85 rows: all 4 unpaired rows, all 39 rows paired by file order,
the 2 rows flagged by the automatic number check, and 40 random rows paired by embedding similarity),
so the sample is the one described in LOG.md. Only the layout changes: plain-language reason for each
row, clear answer columns, groups in order of risk. Opens in Excel (UTF-8 with BOM).
An existing sheet is NEVER overwritten, because it may already hold the author's answers.

Usage: python -I scripts/make_pairing_sheet.py
Writes results/review/pairing_check_85.csv
"""
import csv
import re
import sys
from collections import Counter
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
SRC = ROOT / "data" / "processed" / "pairing_spotcheck.csv"
dest = ROOT / "results" / "review" / "pairing_check_85.csv"
if dest.exists():
    sys.exit(f"{dest} already exists; not overwritten (it may hold the author's answers)")

# same number check as build_pairs.py (numbers())
BN_DIGITS = str.maketrans("০১২৩৪৫৬৭৮৯", "0123456789")
NUM = re.compile(r"\d+(?:\.\d+)?")


def numbers(text):
    t = text.translate(BN_DIGITS)
    t = re.sub(r"(?<=\d),(?=\d{3}\b)", "", t)
    return Counter(str(float(x)) for x in NUM.findall(t))


def flagged(r):
    for x in "ABCD":
        ne, nb = numbers(r[f"en_{x}"]), numbers(r[f"bn_{x}"])
        if ne and nb and ne != nb:
            return True
    return False


rows = list(csv.DictReader(open(SRC, encoding="utf-8-sig")))
groups = {"unmatched": [], "gap_fill": [], "flagged": [], "top1": []}
for r in rows:
    if r["status"] == "unmatched":
        groups["unmatched"].append(r)
    elif r["status"] == "verified/gap_fill":
        groups["gap_fill"].append(r)
    elif flagged(r):
        groups["flagged"].append(r)
    else:
        groups["top1"].append(r)
WHY = {
    "unmatched": "NOT used in the paper. Check that this Bangla row is a second translation of the English question shown "
                 "(the same English question is already paired with another Bangla row).",
    "gap_fill": "Paired by position in the file (the row between two confirmed pairs), not by text similarity.",
    "flagged": "Paired by text similarity, but a number in one option differs between the Bangla and the English.",
    "top1": "Random check of a pair found by text similarity.",
}
clean = lambda s: str(s).strip().strip('"').strip()
dest.parent.mkdir(parents=True, exist_ok=True)
n = 0
with open(dest, "w", encoding="utf-8-sig", newline="") as f:
    w = csv.writer(f)
    w.writerow(["no", "id", "why_in_sample", "english_source", "similarity", "correct_letter_bangla", "correct_letter_english",
                "bangla_question", "english_question",
                "bangla_A", "english_A", "bangla_B", "english_B", "bangla_C", "english_C", "bangla_D", "english_D",
                "same_question (yes / no / unsure)", "options_in_same_order (yes / no)",
                "same_correct_answer (yes / no)", "notes"])
    for g in ("unmatched", "gap_fill", "flagged", "top1"):
        for r in sorted(groups[g], key=lambda r: int(r["id"].split("-")[1])):
            n += 1
            w.writerow([n, r["id"], WHY[g], r["en_source"], r["sim"], r["bn_gold"], r["en_gold"],
                        clean(r["bn_question"]), clean(r["en_question"])]
                       + [clean(r[f"{l}_{x}"]) for x in "ABCD" for l in ("bn", "en")] + ["", "", "", ""])
print(f"wrote {dest}: {n} rows ({', '.join(f'{k} {len(v)}' for k, v in groups.items())})")
