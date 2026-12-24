"""Stage 8 (automated, LOG D106): profile of confident wrong answers, computed from the run files.

Replaces the planned manual categorisation (the author's review sheet was not filled in).
For every complete forced-answer run of the five main models (Llama 3.1 8B, Gemma 3 12B,
Qwen 3.8 27B and gpt-oss-20b run by us, gpt-oss-120b through the API):

  - wrong answers, and those with stated confidence >= 90 ("confident wrong"), per set;
  - on the paired set, for each confident wrong Bangla answer, what the same model answered
    to the same question in English: right, wrong with the same letter, wrong with another
    letter, or no usable answer.

Usage: python -I scripts/error_profile.py
Writes results/stage8_error_profile.json
"""
import io
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import metrics as M  # noqa: E402

sys.stdout = io.TextIOWrapper(sys.stdout.buffer, encoding="utf-8")
ROOT = Path(__file__).resolve().parents[1]
MAIN = {"llama3.1:8b": "Local", "gemma3:12b": "KGemma", "qwen3.8:27b": "KQwen",
        "gpt-oss:20b": "KOss", "openai/gpt-oss-120b": "OssL"}
THR = 90

man = json.loads((ROOT / "run_manifest.json").read_text(encoding="utf-8"))
sets = json.loads((ROOT / man["sets_file"]).read_text(encoding="utf-8"))

runs = {}
for r in man["runs"]:
    if r["stage"] != "full" or ":conf_" not in r["name"] or r["model"] not in MAIN:
        continue
    dataset = r["name"].split(":")[1]
    planned = sets[r["set"]]
    recs = M.load_run(ROOT / r["out"], planned)
    runs[(r["model"], dataset)] = (recs, len(planned))

out = {"criterion": f"forced-answer prompt, wrong answer, stated confidence >= {THR}",
       "models": {}}
for model, pre in MAIN.items():
    m = {"prefix": pre, "sets": {}}
    for ds in ("banglamedqa", "paired_bn", "paired_en"):
        if (model, ds) not in runs:
            continue
        recs, n_planned = runs[(model, ds)]
        complete = len(recs) == n_planned
        answered = [x for x in recs.values() if x["parsed_answer"] in M.LETTERS]
        wrong = [x for x in answered if x["parsed_answer"] != x["gold"]]
        conf_wrong = [x for x in wrong
                      if x["parsed_confidence"] is not None and x["parsed_confidence"] >= THR]
        m["sets"][ds] = {"complete": complete, "planned": n_planned, "answered": len(answered),
                         "wrong": len(wrong), "confident_wrong": len(conf_wrong),
                         "confident_wrong_pct_of_wrong":
                             round(100 * len(conf_wrong) / len(wrong), 1) if wrong else None}
    if (model, "paired_bn") in runs and (model, "paired_en") in runs:
        bn, _ = runs[(model, "paired_bn")]
        en, _ = runs[(model, "paired_en")]
        c = {"en_right": 0, "en_wrong_same_letter": 0, "en_wrong_other_letter": 0, "en_no_answer": 0}
        for i, x in bn.items():
            if not (x["parsed_answer"] in M.LETTERS and x["parsed_answer"] != x["gold"]
                    and x["parsed_confidence"] is not None and x["parsed_confidence"] >= THR):
                continue
            e = en.get(i)
            if e is None or e["parsed_answer"] not in M.LETTERS:
                c["en_no_answer"] += 1
            elif e["parsed_answer"] == e["gold"]:
                c["en_right"] += 1
            elif e["parsed_answer"] == x["parsed_answer"]:
                c["en_wrong_same_letter"] += 1
            else:
                c["en_wrong_other_letter"] += 1
        n = sum(c.values())
        c["n"] = n
        for k in ("en_right", "en_wrong_same_letter", "en_wrong_other_letter", "en_no_answer"):
            c[k + "_pct"] = round(100 * c[k] / n, 1) if n else None
        m["paired_bn_confident_wrong_vs_en"] = c
    out["models"][model] = m

# pooled over the five models
tot = {"n": 0, "en_right": 0, "en_wrong_same_letter": 0, "en_wrong_other_letter": 0, "en_no_answer": 0}
for m in out["models"].values():
    c = m.get("paired_bn_confident_wrong_vs_en")
    if c:
        for k in tot:
            tot[k] += c[k]
for k in ("en_right", "en_wrong_same_letter", "en_wrong_other_letter", "en_no_answer"):
    tot[k + "_pct"] = round(100 * tot[k] / tot["n"], 1) if tot["n"] else None
out["pooled_paired_bn_confident_wrong_vs_en"] = tot

(ROOT / "results" / "stage8_error_profile.json").write_text(
    json.dumps(out, indent=1, ensure_ascii=False), encoding="utf-8")
print(json.dumps(out, indent=1, ensure_ascii=False))
