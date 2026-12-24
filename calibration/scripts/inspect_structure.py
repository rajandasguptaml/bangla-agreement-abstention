"""Stage 1 inspection, part 2: file layout, duplicates, malformed rows. Read-only.

Usage: python -I scripts/inspect_structure.py <raw_dir>
"""
import sys
import io
from pathlib import Path

import pandas as pd

sys.stdout = io.TextIOWrapper(sys.stdout.buffer, encoding="utf-8")
raw = Path(sys.argv[1])
OPTS = ["options/A", "options/B", "options/C", "options/D"]


def load(name):
    df = pd.read_csv(raw / name, dtype=str, keep_default_na=False, encoding="utf-8")
    df.insert(0, "csv_row", range(2, len(df) + 2))  # 1-based line of record, header = 1
    return df


def dup_report(df, label):
    print(f"--- duplicates in {label} (n={len(df)}) ---")
    full = df.duplicated(subset=[c for c in df.columns if c != "csv_row"], keep=False)
    print("rows that are exact copies of another row (all columns):", int(full.sum()))
    qo = df.duplicated(subset=["question"] + OPTS, keep=False)
    print("rows sharing question+options with another row:", int(qo.sum()),
          "| distinct question+options:", len(df.drop_duplicates(subset=["question"] + OPTS)))
    q = df.duplicated(subset=["question"], keep=False)
    print("rows sharing question text with another row:", int(q.sum()),
          "| distinct question text:", df["question"].nunique())
    # Same question+options but different answer key = contradiction
    g = df.groupby(["question"] + OPTS)["answer"].nunique()
    print("question+options groups with conflicting answers:", int((g > 1).sum()))
    top = df["question"].value_counts().head(5)
    print("most repeated question texts:")
    for t, c in top.items():
        print(f"   x{c}: {t[:90]!r}")


def malformed_report(df, label):
    print(f"--- malformed in {label} (n={len(df)}) ---")
    bad_ans = df[~df["answer"].isin(list("ABCD"))]
    print("answer not in A-D:", len(bad_ans))
    for _, r in bad_ans.iterrows():
        print(f"   csv_row={r.csv_row} serial={r.serial_no!r} answer={r.answer!r} q={r.question[:60]!r}")
    empty_opt = df[(df[OPTS].apply(lambda s: s.str.strip()) == "").any(axis=1)]
    print("rows with an empty option:", len(empty_opt))
    for _, r in empty_opt.iterrows():
        print(f"   csv_row={r.csv_row} serial={r.serial_no!r} opts={[r[o][:25] for o in OPTS]} q={r.question[:60]!r}")
    same_opt = df[df[OPTS].apply(lambda r: len({v.strip() for v in r}) < 4, axis=1)]
    print("rows where two options have identical text:", len(same_opt))
    for _, r in same_opt.head(8).iterrows():
        print(f"   csv_row={r.csv_row} serial={r.serial_no!r} opts={[r[o][:25] for o in OPTS]}")
    print("empty question:", int((df["question"].str.strip() == "").sum()),
          "| empty explanation:", int((df["explanation"].str.strip() == "").sum()),
          "| empty exam_name:", int((df["exam_name"].str.strip() == "").sum()))
    num = pd.to_numeric(df["serial_no"], errors="coerce")
    print("serial_no non-numeric:", df.loc[num.isna(), "serial_no"].tolist()[:10],
          "| duplicated serial_no values:", int(df["serial_no"].duplicated(keep=False).sum()),
          "| numeric range:", num.min(), "-", num.max())


med = load("bangla-med-qa.csv")
mm = load("BanglaMMedBench.csv")

print("=" * 80)
print("bangla-med-qa.csv")
dup_report(med, "bangla-med-qa.csv")
malformed_report(med, "bangla-med-qa.csv")
print("exam_name top values:", med["exam_name"].value_counts().head(8).to_dict())

print("=" * 80)
print("BanglaMMedBench.csv layout")
hdr = mm[mm["answer"] == "answer"]
print("embedded header rows:", [(r.csv_row, list(r[1:])) for r in hdr.itertuples(index=False)])
cols = [c for c in med.columns if c != "csv_row"]
if len(hdr) == 1:
    cut = hdr.index[0]
    part1, part2 = mm.iloc[:cut].copy(), mm.iloc[cut + 1:].copy()
    print("rows before embedded header:", len(part1), "| rows after:", len(part2))
    same = len(part1) == len(med) and (part1[cols].values == med[cols].values).all()
    print("part before header is identical to bangla-med-qa.csv:", bool(same))
    if not same:
        key = lambda d: d[cols].astype(str).agg("\x1f".join, axis=1)
        k1, k0 = set(key(part1)), set(key(med))
        print("   rows of part1 not in bangla-med-qa.csv:", len(k1 - k0),
              "| rows of bangla-med-qa.csv not in part1:", len(k0 - k1))
    print("--- first row after the embedded header ---")
    for col, val in part2.iloc[0].items():
        print(f"[{col}] {val!r}")
    print("part2 exam_name values:", part2["exam_name"].value_counts().head(8).to_dict())
    print("part2 serial_no head/tail:", part2["serial_no"].head(3).tolist(), part2["serial_no"].tail(3).tolist())
    dup_report(part2, "BanglaMMedBench part after header")
    malformed_report(part2, "BanglaMMedBench part after header")
    # overlap between the two subsets
    k = lambda d: set(d[["question"] + OPTS].agg("\x1f".join, axis=1))
    print("question+options overlap between part2 and bangla-med-qa.csv:", len(k(part2) & k(med)))
    ascii_q = part2["question"].map(lambda s: sum(ch.isascii() for ch in s) / max(len(s), 1))
    print("part2 questions that are >90% ASCII (possibly untranslated):", int((ascii_q > 0.9).sum()))
    for _, r in part2[ascii_q > 0.9].head(5).iterrows():
        print(f"   csv_row={r.csv_row} q={r.question[:80]!r}")
