"""Record the author's approval of API runs in run_manifest.json.

Only run this after the author has approved the stated number of calls (see LOG.md).

Usage: python -I scripts/approve_runs.py --stage stage3|pilot|full|all [--revoke]
"""
import argparse
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
DEST = ROOT / "run_manifest.json"
ap = argparse.ArgumentParser()
ap.add_argument("--stage", required=True, choices=["stage3", "pilot", "full", "all"])
ap.add_argument("--revoke", action="store_true")
a = ap.parse_args()

man = json.loads(DEST.read_text(encoding="utf-8"))
n = 0
for r in man["runs"]:
    if "approved" in r and a.stage in ("all", r["stage"]):
        r["approved"] = not a.revoke
        n += 1
DEST.write_text(json.dumps(man, indent=1), encoding="utf-8")
print(f"{'revoked' if a.revoke else 'approved'}: {n} API runs (stage: {a.stage})")
