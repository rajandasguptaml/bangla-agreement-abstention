"""Export the text of the paired questions (Bangla and English) for the app's test-question tab.

Reads the companion calibration study's processed files read-only (default D:/bangla-med-calibration):
code/data/processed/analysis_sets.json (set paired_bn_en), banglammedbench.jsonl, mmedbench_en_paired.jsonl.
Writes data/questions.json: {id: {"bn": {question, A, B, C, D}, "en": {...}}}.

data/ is git-ignored. The text is derived from BanglaMedQA / MMedBench (licences unresolved; MMedBench is
CC BY-NC 4.0), so the file must not be published until the author has checked both licences.
The cleaning of the fields is the calibration study's (run_model.clean), so the app shows what the models saw.

Usage: python -I code/export_questions.py [--calib-root D:/bangla-med-calibration] [--out data/questions.json]
"""
import argparse
import json
import sys
from pathlib import Path

FIELDS = ("question", "A", "B", "C", "D")


def clean(s):
    return str(s).strip().strip('"').strip()


def _read(path, ids):
    out = {}
    with open(path, encoding="utf-8") as f:
        for line in f:
            if line.strip():
                rec = json.loads(line)
                if rec["id"] in ids and rec["id"] not in out:
                    out[rec["id"]] = {k: clean(rec[k]) for k in FIELDS}
    return out


def export_questions(calib_root, out):
    proc = Path(calib_root) / "code" / "data" / "processed"
    ids = json.loads((proc / "analysis_sets.json").read_text(encoding="utf-8"))["paired_bn_en"]
    bn = _read(proc / "banglammedbench.jsonl", set(ids))
    en = _read(proc / "mmedbench_en_paired.jsonl", set(ids))
    missing = [i for i in ids if i not in bn or i not in en]
    if missing:
        sys.exit(f"{len(missing)} paired questions lack a Bangla or English item, e.g. {missing[:3]}")
    res = {i: {"bn": bn[i], "en": en[i]} for i in ids}
    out = Path(out)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(res, ensure_ascii=False, indent=0), encoding="utf-8")
    return res


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--calib-root", default="D:/bangla-med-calibration")
    ap.add_argument("--out", default=str(Path(__file__).resolve().parents[1] / "data" / "questions.json"))
    a = ap.parse_args()
    print(f"wrote {a.out}: {len(export_questions(a.calib_root, a.out))} questions")
