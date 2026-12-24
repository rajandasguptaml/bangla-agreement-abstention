"""Bring Kaggle records of the Llama 3.1 8B paired runs into code/runs.

--tag kagglecpu (default): the Kaggle CPU machines continued the laptop's runs on the same
    CPU-only path. Records for questions the run file does not have yet are APPENDED to
    runs/<stem>.jsonl (they carry host "kaggle-cpu"; laptop records have no host field).
    Laptop records are never replaced. Works on partly finished runs.
--tag kagglegpu: the Kaggle GPU redid a run in full. Only if all 1,001 questions are present:
    runs/<stem>.jsonl -> runs/<stem>.laptopcpu.jsonl (kept), Kaggle records -> runs/<stem>.jsonl.

Records come from code/kaggle/outputs/**/<stem>.<tag>.jsonl. One non-failed record per
question is used (the earliest by timestamp). Safe to run twice.
STOP THE LAPTOP'S LOCAL RUNNER FIRST: it appends to the same files.

Run from the code folder:  python -I kaggle\\merge_kaggle.py [--tag kagglecpu|kagglegpu] [--check]
"""
import argparse
import json
import sys
from pathlib import Path

CODE = Path(__file__).resolve().parents[1]
OUT = CODE / "kaggle" / "outputs"
STEMS = {
    "main__paired_en__conf_en_v1__llama3.1-8b": "mmedbench_en_paired.jsonl",
    "main__paired_bn__conf_bn_v1__llama3.1-8b": "banglammedbench.jsonl",
    "main__paired_en__idk_en_v1__llama3.1-8b": "mmedbench_en_paired.jsonl",
    "main__paired_bn__idk_bn_v1__llama3.1-8b": "banglammedbench.jsonl",
    # second confidence measure (token probabilities), see scripts/run_tokprob.py
    "tokprob__paired_bn__conf_bn_v1__llama3.1-8b": "banglammedbench.jsonl",
    "tokprob__paired_en__conf_en_v1__llama3.1-8b": "mmedbench_en_paired.jsonl",
    "tokprob__banglamedqa__conf_bn_v1__llama3.1-8b": "banglamedqa.jsonl",
}
SET_OF = {"banglamedqa.jsonl": "banglamedqa_main"}  # every other item file uses the paired set


def read_jsonl(p):
    return [json.loads(l) for l in Path(p).read_text(encoding="utf-8").splitlines() if l.strip()]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--tag", default="kagglecpu", choices=["kagglecpu", "kagglegpu"])
    ap.add_argument("--check", action="store_true", help="report only; change nothing")
    a = ap.parse_args()
    all_sets = json.loads((CODE / "data/processed/analysis_sets.json").read_text(encoding="utf-8"))
    complete = 0
    for stem, items in STEMS.items():
        want = set(all_sets[SET_OF.get(items, "paired_bn_en")])
        recs = [r for p in sorted(OUT.rglob(f"{stem}.{a.tag}.jsonl")) for r in read_jsonl(p)]
        failed = sum(1 for r in recs if r.get("error"))
        best = {}
        for r in sorted((r for r in recs if not r.get("error")), key=lambda r: r["timestamp"]):
            best.setdefault(r["id"], r)
        extra = set(best) - want
        if extra:
            sys.exit(f"{stem}: {len(extra)} Kaggle records are outside the paired set; nothing changed")
        cur = CODE / "runs" / f"{stem}.jsonl"
        have = {r["id"] for r in read_jsonl(cur) if not r.get("error")} if cur.exists() else set()
        order = [r["id"] for r in read_jsonl(CODE / "data/processed" / items) if r["id"] in want]

        if a.tag == "kagglecpu":
            new = [i for i in order if i in best and i not in have]
            both = len(set(best) & have)
            after = len(have) + len(new)
            print(f"{stem}: laptop file has {len(have)}; Kaggle CPU answered {len(best)} ({failed} failed calls, "
                  f"{both} also in the file and not used); to append {len(new)}; total after {after}/{len(want)}")
            if after == len(want):
                complete += 1
            if new and not a.check:
                with open(cur, "a", encoding="utf-8", newline="\n") as f:
                    for i in new:
                        f.write(json.dumps(best[i], ensure_ascii=False) + "\n")
                print(f"   appended {len(new)} records to {cur.name}")
            continue

        missing = want - set(best)
        print(f"{stem}: Kaggle GPU answered {len(best)} ({failed} failed calls), {len(missing)} missing")
        if missing:
            continue
        complete += 1
        if a.check:
            continue
        if cur.exists() and {str(r.get("host")) for r in read_jsonl(cur)} == {"kaggle-gpu"}:
            print("   already merged; left as is")
            continue
        aside = CODE / "runs" / f"{stem}.laptopcpu.jsonl"
        if cur.exists():
            if aside.exists():
                sys.exit(f"   {aside.name} already exists; resolve by hand")
            cur.rename(aside)
            print(f"   laptop records kept as {aside.name}")
        with open(cur, "w", encoding="utf-8", newline="\n") as f:
            for i in order:
                f.write(json.dumps(best[i], ensure_ascii=False) + "\n")
        print(f"   wrote {cur.name}: {len(order)} records")
    print(f"runs complete after this merge: {complete} of {len(STEMS)}")


if __name__ == "__main__":
    main()
