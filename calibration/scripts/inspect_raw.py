"""Stage 1 inspection: print the raw structure of each CSV. Read-only.

Usage: python -I scripts/inspect_raw.py <raw_dir>
"""
import sys
import io
from pathlib import Path

import pandas as pd

sys.stdout = io.TextIOWrapper(sys.stdout.buffer, encoding="utf-8")
raw = Path(sys.argv[1])

for name in ["bangla-med-qa.csv", "BanglaMMedBench.csv"]:
    path = raw / name
    head = path.read_bytes()[:4]
    print("=" * 80)
    print(name, "| first bytes:", head)
    df = pd.read_csv(path, dtype=str, keep_default_na=False, encoding="utf-8")
    print("shape:", df.shape)
    print("columns:", list(df.columns))
    print("--- row 0 ---")
    for col, val in df.iloc[0].items():
        print(f"[{col}] {val!r}")
    print("--- per-column summary ---")
    for col in df.columns:
        s = df[col]
        lens = s.str.len()
        nuniq = s.nunique()
        print(
            f"[{col}] empty={int((s.str.strip() == '').sum())} unique={nuniq} "
            f"len min/median/max={lens.min()}/{int(lens.median())}/{lens.max()}"
        )
        if nuniq <= 30:
            print("    values:", s.value_counts().to_dict())
