"""Facts about HOW the replies were produced, read from the run files (not typed by hand).

For every model in the manifest (stage 3 and full runs): number of replies, where they were
made (laptop / Kaggle), runtime versions, reply-length limits, replies cut off at the limit,
failed calls that were later answered, and the first and last reply dates (UTC).
For the locally run model it also asks the local Ollama server for the model build details.

Usage: python -I scripts/run_metadata.py        Writes results/run_metadata.json
"""
import collections
import io
import json
import sys
from pathlib import Path

import requests

sys.path.insert(0, str(Path(__file__).resolve().parent))
import metrics as M  # noqa: E402

sys.stdout = io.TextIOWrapper(sys.stdout.buffer, encoding="utf-8")
ROOT = Path(__file__).resolve().parents[1]
man = json.loads((ROOT / "run_manifest.json").read_text(encoding="utf-8"))
sets = json.loads((ROOT / man["sets_file"]).read_text(encoding="utf-8"))


def version_key(v):
    return [int(x) for x in v.split()[-1].split(".")]


out, seen_files = {}, set()
for r in man["runs"]:
    if r["stage"] == "pilot":  # a pilot shares its file with the full run
        continue
    path = ROOT / r["out"]
    if not path.exists() or (r["model"], r["out"]) in seen_files:
        continue
    seen_files.add((r["model"], r["out"]))
    used = M.load_run(path, sets[r["set"]])  # the record the scorer uses for each question
    all_recs = M.read_jsonl(path)
    d = out.setdefault(r["model"], {
        "provider": r["provider"], "replies_used": 0, "hosts": collections.Counter(),
        "runtimes": set(), "max_tokens": set(), "cut_off_at_limit": 0, "failed_calls_recorded": 0,
        "failed_calls_never_answered": 0, "first_reply_utc": None, "last_reply_utc": None, "served_models": set(),
        "last_reply_utc_complete_forced": None, "last_reply_utc_complete_idk": None})
    complete = len([x for x in used.values() if not x.get("error")]) == len(sets[r["set"]])
    kind_key = "last_reply_utc_complete_" + ("idk" if "idk_" in r["name"] else "forced")
    for rec in used.values():
        if rec.get("error"):
            d["failed_calls_never_answered"] += 1
            continue
        d["replies_used"] += 1
        d["hosts"][rec.get("host") or "laptop"] += 1
        if rec.get("runtime"):
            d["runtimes"].add(rec["runtime"])
        if rec.get("max_tokens") is not None:
            d["max_tokens"].add(rec["max_tokens"])
        if rec.get("served_model"):
            d["served_models"].add(rec["served_model"])
        if rec.get("done_reason") == "length":
            d["cut_off_at_limit"] += 1
        t = rec["timestamp"][:10]
        d["first_reply_utc"] = min(d["first_reply_utc"] or t, t)
        d["last_reply_utc"] = max(d["last_reply_utc"] or t, t)
        if complete:  # dates of complete runs only: unfinished runs are not cited (LOG D104)
            d[kind_key] = max(d[kind_key] or t, t)
    d["failed_calls_recorded"] += sum(1 for rec in all_recs if rec.get("error"))

for model, d in out.items():
    rt = sorted(d["runtimes"], key=version_key)
    d["runtimes"] = rt
    d["runtime_lowest"], d["runtime_highest"] = (rt[0], rt[-1]) if rt else (None, None)
    d["max_tokens"] = sorted(d["max_tokens"])
    d["served_models"] = sorted(d["served_models"])
    d["hosts"] = dict(d["hosts"])
    if d["provider"] == "ollama":
        try:
            s = requests.post("http://127.0.0.1:11434/api/show", json={"model": model}, timeout=20).json()
            tags = requests.get("http://127.0.0.1:11434/api/tags", timeout=20).json()["models"]
            digest = next((m["digest"] for m in tags if m["name"] == model), None)
            d["local_build"] = {"digest": digest, "digest_short": digest[:12] if digest else None,
                                **{k: s.get("details", {}).get(k) for k in
                                   ("format", "family", "parameter_size", "quantization_level")}}
        except Exception as e:  # the server may be off; the rest of the file is still valid
            d["local_build"] = {"error": f"{type(e).__name__}: {e}"[:200]}

(ROOT / "results" / "run_metadata.json").write_text(json.dumps(out, indent=1), encoding="utf-8")
print(json.dumps(out, indent=1))
