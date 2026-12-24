"""Stage 2 inspection: structure of the English MMedBench files. Read-only.

Usage: python -I scripts/inspect_mmedbench.py <extracted_dir>
"""
import io
import json
import sys
from collections import Counter
from pathlib import Path

sys.stdout = io.TextIOWrapper(sys.stdout.buffer, encoding="utf-8")
base = Path(sys.argv[1]) / "MMedBench"

for split in ["Test", "Train"]:
    path = base / split / "English.jsonl"
    rows = [json.loads(l) for l in path.read_text(encoding="utf-8").splitlines() if l.strip()]
    print("=" * 80)
    print(split, "English rows:", len(rows))
    print("key sets:", Counter(tuple(sorted(r.keys())) for r in rows).most_common(5))
    print("--- row 0 ---")
    for k, v in rows[0].items():
        print(f"[{k}] {str(v)[:400]!r}")
    print("option-key sets:", Counter(tuple(sorted(r["options"].keys())) for r in rows if isinstance(r.get("options"), dict)).most_common(6))
    for k in ["answer_idx", "meta_info"]:
        if k in rows[0]:
            print(f"{k} values:", Counter(str(r.get(k)) for r in rows).most_common(12))
    print("distinct question texts:", len({r["question"] for r in rows}))
