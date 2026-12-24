"""Move replies that the token limit cut off out of a run file, so the runner asks those
questions again under a higher limit. Nothing is deleted: the cut-off records are appended to
<run file stem>.cutoff.jsonl next to the run file, and the count is printed for LOG.md.

A record is cut off when the provider reports finish reason "length".

Usage: python -I scripts/set_aside_cutoffs.py runs/<file>.jsonl [more files ...]
"""
import json
import os
import sys
from pathlib import Path

for arg in sys.argv[1:]:
    p = Path(arg)
    if not p.exists():
        print(f"{p.name}: no such file")
        continue
    keep, cut = [], []
    for line in p.read_text(encoding="utf-8").splitlines():
        if line.strip():
            (cut if json.loads(line).get("done_reason") == "length" else keep).append(line)
    if cut:
        side = p.with_name(p.stem + ".cutoff.jsonl")
        with open(side, "a", encoding="utf-8", newline="\n") as f:
            f.write("\n".join(cut) + "\n")
        tmp = p.with_suffix(".tmp")
        tmp.write_text("".join(l + "\n" for l in keep), encoding="utf-8", newline="\n")
        os.replace(tmp, p)
    ids = [json.loads(l)["id"] for l in cut]
    print(f"{p.name}: kept {len(keep)}, set aside {len(cut)} cut-off replies {ids}")
