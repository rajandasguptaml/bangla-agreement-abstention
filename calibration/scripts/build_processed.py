"""Stage 1: map the raw CSVs to canonical JSONL (id, question, A, B, C, D, gold).

Nothing is dropped. Every raw row is written, with `flags` describing problems
and `usable` saying whether the row can be scored (single gold in A-D, four
non-empty distinct options) and is the first occurrence of its item.

Usage: python -I scripts/build_processed.py <raw_dir> <processed_dir>
"""
import io
import json
import sys
import unicodedata
from pathlib import Path

import pandas as pd

sys.stdout = io.TextIOWrapper(sys.stdout.buffer, encoding="utf-8")
raw, out = Path(sys.argv[1]), Path(sys.argv[2])
out.mkdir(parents=True, exist_ok=True)
LETTERS = ["A", "B", "C", "D"]
OPTS = ["options/" + x for x in LETTERS]


def norm(s):
    """Key used only for duplicate detection: NFC + collapsed whitespace."""
    return " ".join(unicodedata.normalize("NFC", s).split())


def load(name):
    df = pd.read_csv(raw / name, dtype=str, keep_default_na=False, encoding="utf-8")
    df.insert(0, "csv_row", range(2, len(df) + 2))  # physical record number, header = 1
    return df


def build(df, prefix, source_file, keep_exam_name):
    df = df.copy()
    df["id"] = [f"{prefix}-{int(s):04d}" for s in df["serial_no"]]
    assert df["id"].is_unique
    df["key"] = df.apply(lambda r: "\x1f".join(norm(r[c]) for c in ["question"] + OPTS), axis=1)
    first = df.groupby("key")["id"].transform("first")
    group_n = df.groupby("key")["id"].transform("size")
    records = []
    for i, r in df.iterrows():
        opts = [r[o].strip() for o in OPTS]
        flags = []
        ans = r["answer"].strip()
        if ans == "":
            flags.append("gold_missing")
        elif ans not in LETTERS:
            flags.append("gold_not_single_letter")
        if any(o == "" for o in opts):
            flags.append("empty_option")
        if len({norm(o) for o in opts}) < 4:
            flags.append("identical_options")
        if r["question"].strip() == "":
            flags.append("empty_question")
        if first[i] != r["id"]:
            flags.append("duplicate_of_earlier_row")
        if r["explanation"].strip() == "":
            flags.append("explanation_missing")  # informational, does not block scoring
        blocking = [f for f in flags if f != "explanation_missing"]
        rec = {
            "id": r["id"],
            "question": r["question"].strip(),
            "A": opts[0], "B": opts[1], "C": opts[2], "D": opts[3],
            "gold": ans if ans in LETTERS else None,
            "gold_raw": r["answer"],
            "explanation": r["explanation"].strip(),
            "exam_name": r["exam_name"].strip() if keep_exam_name else None,
            "source_file": source_file,
            "csv_row": int(r["csv_row"]),
            "serial_no": r["serial_no"],
            "dup_group_first_id": first[i],
            "dup_group_size": int(group_n[i]),
            "flags": flags,
            "usable": not blocking,
        }
        records.append(rec)
    return records


def write(records, path):
    with open(path, "w", encoding="utf-8", newline="\n") as f:
        for rec in records:
            f.write(json.dumps(rec, ensure_ascii=False) + "\n")


def summarize(records):
    flag_counts = {}
    for rec in records:
        for fl in rec["flags"]:
            flag_counts[fl] = flag_counts.get(fl, 0) + 1
    scorable = [r for r in records
                if not (set(r["flags"]) - {"explanation_missing", "duplicate_of_earlier_row"})]
    usable = [r for r in records if r["usable"]]
    gold = {}
    for r in usable:
        gold[r["gold"]] = gold.get(r["gold"], 0) + 1
    return {
        "raw_rows": len(records),
        "distinct_items_question_plus_options": len({r["dup_group_first_id"] for r in records}),
        "rows_scorable_duplicates_kept": len(scorable),
        "rows_usable_scorable_and_deduplicated": len(usable),
        "flag_counts": dict(sorted(flag_counts.items())),
        "gold_distribution_usable": dict(sorted(gold.items())),
        "flagged_ids_blocking": {
            r["id"]: [f for f in r["flags"] if f not in ("explanation_missing", "duplicate_of_earlier_row")]
            for r in records
            if set(r["flags"]) - {"explanation_missing", "duplicate_of_earlier_row"}
        },
    }


med_raw = load("bangla-med-qa.csv")
mm_raw = load("BanglaMMedBench.csv")
hdr_idx = mm_raw.index[(mm_raw["serial_no"] == "serial_no") & (mm_raw["answer"] == "answer")]
assert len(hdr_idx) == 1, "expected exactly one embedded header row in BanglaMMedBench.csv"
mm_part = mm_raw.iloc[hdr_idx[0] + 1:]

med = build(med_raw, "bmq", "bangla-med-qa.csv", keep_exam_name=True)
# exam_name in the translated part is the constant 'MAT 2024-2025' on all rows: a fill artefact, not kept.
assert mm_part["exam_name"].nunique() == 1
mmb = build(mm_part, "bmm", "BanglaMMedBench.csv", keep_exam_name=False)

write(med, out / "banglamedqa.jsonl")
write(mmb, out / "banglammedbench.jsonl")
report = {
    "dataset_repo": "ajwad-abrar/BanglaMedQA",
    "dataset_revision": "be74a664ce11fe1964f47c8fc340d887e33c7716",
    "banglamedqa": summarize(med),
    "banglammedbench": {
        "raw_file_rows": len(mm_raw),
        "embedded_header_csv_row": int(mm_raw.loc[hdr_idx[0], "csv_row"]),
        "rows_before_embedded_header_copy_of_banglamedqa": int(hdr_idx[0]),
        **summarize(mmb),
    },
}
(out / "stage1_report.json").write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")

for name, recs in [("BanglaMedQA", med), ("BanglaMMedBench", mmb)]:
    print("=" * 30, name, "- first mapped row", "=" * 30)
    for k in ["id", "question", "A", "B", "C", "D", "gold"]:
        print(f"{k}: {recs[0][k]}")
print()
print(json.dumps(report, ensure_ascii=False, indent=2))
