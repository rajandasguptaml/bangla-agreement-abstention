"""Stage 1 inspection, part 3: nature of duplicates, and how the copy of
BanglaMedQA embedded in BanglaMMedBench.csv differs from bangla-med-qa.csv. Read-only.

Usage: python -I scripts/inspect_dups.py <raw_dir>
"""
import sys
import io
from pathlib import Path

import pandas as pd

sys.stdout = io.TextIOWrapper(sys.stdout.buffer, encoding="utf-8")
raw = Path(sys.argv[1])
OPTS = ["options/A", "options/B", "options/C", "options/D"]
CONTENT = ["question"] + OPTS + ["answer", "explanation"]


def load(name):
    df = pd.read_csv(raw / name, dtype=str, keep_default_na=False, encoding="utf-8")
    df.insert(0, "csv_row", range(2, len(df) + 2))
    return df


med = load("bangla-med-qa.csv")
mm = load("BanglaMMedBench.csv")
cut = mm.index[mm["answer"] == "answer"][0]
part1 = mm.iloc[:cut].reset_index(drop=True)

print("=== bangla-med-qa.csv duplicate structure ===")
qo = ["question"] + OPTS
g = med.groupby(qo, sort=False)
sizes = g.size()
print("group size distribution (question+options):", sizes.value_counts().sort_index().to_dict())
print("groups where exam_name differs across copies:", int((g["exam_name"].nunique() > 1).sum()),
      "| groups with same exam_name on every copy:", int(((g["exam_name"].nunique() == 1) & (sizes > 1)).sum()))
print("groups where explanation differs across copies:", int((g["explanation"].nunique() > 1).sum()))
print("rows identical on exam_name+content (everything but serial_no):",
      int(med.duplicated(subset=["exam_name"] + CONTENT, keep=False).sum()))
# same question + same option SET but shuffled order
med["optset"] = med[OPTS].apply(lambda r: "\x1f".join(sorted(v.strip() for v in r)), axis=1)
gs = med.groupby(["question", "optset"], sort=False)
print("distinct question + option-set (order ignored):", gs.ngroups)
# gold text consistency under order-insensitive grouping
valid = med[med["answer"].isin(list("ABCD"))].copy()
valid["gold_text"] = valid.apply(lambda r: r["options/" + r["answer"]].strip(), axis=1)
gt = valid.groupby(["question", "optset"])["gold_text"].nunique()
print("order-insensitive groups whose gold option TEXT conflicts:", int((gt > 1).sum()))
for (q, _), n in gt[gt > 1].head(5).items():
    rows = valid[valid["question"] == q][["csv_row", "serial_no", "exam_name", "answer", "gold_text"]]
    print("   CONFLICT:", q[:70])
    print(rows.to_string(index=False))
# same question text, different options: look at a couple
qonly = med.groupby("question")["optset"].nunique()
print("question texts that appear with >1 different option sets:", int((qonly > 1).sum()))
print("--- example duplicate group (largest) ---")
big = sizes.idxmax()
ex = med[(med[qo] == pd.Series(big, index=qo)).all(axis=1)]
print(ex[["csv_row", "serial_no", "exam_name", "answer"]].to_string(index=False))
print("where do duplicates sit? first-occurrence csv_row vs repeat csv_row (quartiles of repeats):")
rep = med[med.duplicated(subset=qo, keep="first")]["csv_row"]
print("   repeats n=", len(rep), "quartiles:", rep.quantile([0, .25, .5, .75, 1]).astype(int).tolist())

print()
print("=== embedded copy (BanglaMMedBench.csv rows before the 2nd header) vs bangla-med-qa.csv ===")
print("serial_no sequence identical:", part1["serial_no"].tolist() == med["serial_no"].tolist())
both = part1.merge(med, on="serial_no", suffixes=("_mm", "_med"), how="outer", indicator=True)
print("serial_no merge:", both["_merge"].value_counts().to_dict())
inner = both[both["_merge"] == "both"]
for c in ["exam_name"] + CONTENT:
    diff = inner[inner[c + "_mm"] != inner[c + "_med"]]
    ws = inner[(inner[c + "_mm"] != inner[c + "_med"]) &
               (inner[c + "_mm"].str.split().str.join(" ") == inner[c + "_med"].str.split().str.join(" "))]
    print(f"[{c}] rows differing: {len(diff)} (of which whitespace-only: {len(ws)})")
    for _, r in diff[~diff.index.isin(ws.index)].head(2).iterrows():
        print(f"    serial={r.serial_no}\n      mm : {r[c + '_mm'][:160]!r}\n      med: {r[c + '_med'][:160]!r}")
