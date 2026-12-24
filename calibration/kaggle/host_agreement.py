"""Agreement between machines on questions both answered.

Compares, per question, the parsed answer and the stated confidence. Sources:
  - hostcheck files: Kaggle CPU re-asked Bangla forced-answer questions the laptop had answered (Llama 3.1 8B)
  - the GPU smoke test: 6 questions per paired run, where the laptop has a record (Llama 3.1 8B)
  - kaggle/gpu_check.py (2026-12-08): Kaggle GPU re-asked questions Kaggle CPU had answered
    (Gemma 3 12B and gpt-oss:20b); keys start with "kaggle-gpu vs kaggle-cpu"
Writes code/results/host_agreement.json.  Run from the code folder: python -I kaggle\\host_agreement.py
"""
import json
from pathlib import Path

CODE = Path(__file__).resolve().parents[1]
OUT = CODE / "kaggle" / "outputs"


def read_jsonl(p):
    return [json.loads(l) for l in Path(p).read_text(encoding="utf-8").splitlines() if l.strip()]


def laptop_records(stem):
    """Laptop records only (no host field), first non-failed record per question."""
    best = {}
    for name in (f"{stem}.jsonl", f"{stem}.laptopcpu.jsonl"):
        p = CODE / "runs" / name
        if p.exists():
            for r in read_jsonl(p):
                if not r.get("error") and not r.get("host"):
                    best.setdefault(r["id"], r)
    return best


def cpu_records(stem):
    """Kaggle CPU records of a run, first non-failed record per question: from the run file and from the
    downloaded kernel outputs (for a model whose answers are taken from GPU, the CPU answers are no
    longer in the run file; LOG D75)."""
    recs = []
    p = CODE / "runs" / f"{stem}.jsonl"
    if p.exists():
        recs += read_jsonl(p)
    for q in sorted(OUT.rglob(f"{stem}.kagglecpu.jsonl")):
        recs += read_jsonl(q)
    best = {}
    for r in sorted((r for r in recs if not r.get("error") and r.get("host") == "kaggle-cpu"), key=lambda r: r["timestamp"]):
        best.setdefault(r["id"], r)
    return best


def compare(kaggle_recs, stem, reference=None):
    lap = laptop_records(stem) if reference is None else reference
    both = [r for r in kaggle_recs if not r.get("error") and r["id"] in lap]
    same_a = [r["id"] for r in both if r["parsed_answer"] == lap[r["id"]]["parsed_answer"]]
    same_c = [r["id"] for r in both if r["parsed_confidence"] == lap[r["id"]]["parsed_confidence"]]
    same_raw = [r["id"] for r in both if r["raw_output"] == lap[r["id"]]["raw_output"]]
    return {"questions_on_both": len(both), "same_answer": len(same_a), "same_confidence": len(same_c),
            "same_raw_output": len(same_raw),
            "different_answer_ids": sorted(r["id"] for r in both if r["id"] not in same_a)}


def main():
    res = {}
    for p in sorted(OUT.rglob("hostcheck__*.kagglecpu.jsonl")):
        stem = "main__" + p.name.split(".kagglecpu")[0].split("__", 1)[1]
        res[f"kaggle-cpu vs laptop | {stem} | {p.parent.name}"] = compare(read_jsonl(p), stem)
    for p in sorted(OUT.rglob("main__*.kagglegpu.jsonl")):
        stem = p.name.split(".kagglegpu")[0]
        r = compare(read_jsonl(p), stem)
        if r["questions_on_both"]:
            res[f"kaggle-gpu vs laptop | {stem} | {p.parent.name}"] = r
        # models run on Kaggle only (2026-12-08): questions asked again on GPU that Kaggle CPU had answered
        r = compare(read_jsonl(p), stem, cpu_records(stem))
        if r["questions_on_both"]:
            res[f"kaggle-gpu vs kaggle-cpu | {stem} | {p.parent.name}"] = r
    # laptop graphics-card answers (host "laptop-gpu", 2026-12-13) that GPU-primary merging replaced by Kaggle GPU
    # answers (LOG D75): the old file is kept in runs/_replaced_by_gpu; compare it with the current run file.
    for p in sorted((CODE / "runs" / "_replaced_by_gpu").glob("main__*.jsonl")):
        stem = p.name.rsplit(".", 2)[0]  # <stem>.<YYYYMMDD_HHMMSS>.jsonl; the model tag itself contains a dot
        cur = CODE / "runs" / f"{stem}.jsonl"
        if not cur.exists():
            continue
        lap = {}
        for r in read_jsonl(p):
            if not r.get("error") and r.get("host") == "laptop-gpu":
                lap.setdefault(r["id"], r)
        if not lap:
            continue
        gpu = [r for r in read_jsonl(cur) if not r.get("error") and r.get("host") == "kaggle-gpu"]
        r = compare(gpu, stem, lap)
        if r["questions_on_both"]:
            res[f"kaggle-gpu vs laptop-gpu | {stem} | {p.name}"] = r
    (CODE / "results" / "host_agreement.json").write_text(json.dumps(res, indent=2), encoding="utf-8")
    for k, v in res.items():
        print(k, "->", {a: b for a, b in v.items() if a != "different_answer_ids"}, v["different_answer_ids"])


if __name__ == "__main__":
    main()
