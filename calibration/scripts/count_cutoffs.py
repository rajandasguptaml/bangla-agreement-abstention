"""Count cut-off replies (done_reason == "length") among the scored replies of every full run,
with the same record selection as score_runs.py (first non-error record per planned question).
Also counts cut-off replies that were set aside (*.cutoff.jsonl) and asked again. Read-only."""
import json, sys
from collections import defaultdict
from pathlib import Path
ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))
import metrics as M
man = json.loads((ROOT / "run_manifest.json").read_text(encoding="utf-8"))
sets = json.loads((ROOT / man["sets_file"]).read_text(encoding="utf-8"))
out = {"runs": {}, "by_model": defaultdict(lambda: {"replies": 0, "cut_off": 0, "cut_off_parsed": 0}), "set_aside": {}}
for r in man["runs"]:
    if r["stage"] != "full":
        continue
    recs = M.load_run(ROOT / r["out"], sets[r["set"]])
    n = len(recs); total = len(sets[r["set"]])
    cut = [x for x in recs.values() if x.get("done_reason") == "length"]
    parsed = sum(1 for x in cut if x.get("parsed_answer") in set(M.LETTERS) | {"IDK"})
    out["runs"][r["name"]] = {"model": r.get("model"), "replies": n, "planned": total, "complete": n == total,
                              "cut_off": len(cut), "cut_off_with_answer": parsed,
                              "cut_off_ids": sorted(x["id"] for x in cut)}
    if n == total:
        b = out["by_model"][r.get("model")]
        b["replies"] += n; b["cut_off"] += len(cut); b["cut_off_parsed"] += parsed
for f in sorted((ROOT / "runs").glob("*.cutoff.jsonl")):
    recs = M.read_jsonl(f)
    out["set_aside"][f.name] = {"records": len(recs), "ids": sorted({x["id"] for x in recs})}
out["by_model"] = dict(out["by_model"])
dst = ROOT / "results" / "cutoff_counts.json"
dst.write_text(json.dumps(out, indent=1, ensure_ascii=False), encoding="utf-8")
for name, v in out["runs"].items():
    print(f'{name:55s} {v["replies"]:5d}/{v["planned"]:<5d} cut-off {v["cut_off"]:3d} (with answer {v["cut_off_with_answer"]})')
print("complete runs by model:", json.dumps(out["by_model"]))
print("set aside:", {k: v["records"] for k, v in out["set_aside"].items()})
print("wrote", dst)
