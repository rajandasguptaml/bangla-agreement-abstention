"""Export the forced-answer replies of the five models on the paired questions to one flat table.

Reads the companion calibration study's files read-only (default D:/bangla-med-calibration):
its code/run_manifest.json, the analysis sets it names, and the run files under code/.
Writes data/answers.csv with one row per (question, model, language):

    id, model, lang, answer, gold, conf, tokprob

answer is "A".."D" or "" (parse failure); conf is the stated confidence 0-100 or empty;
tokprob is the probability of the chosen letter among A-D, or empty when the model's
token probabilities were not recorded (API runs) or the answer letter cannot be located.

The record kept for a question is the first one without an error, as in the calibration
study (its metrics.load_run), and the token-probability rule is the one of its
score_tokprob.token_probability; both are reproduced here so this repository stands alone.

Usage: python -I code/export_answers.py [--calib-root D:/bangla-med-calibration] [--out data/answers.csv]
"""
import argparse
import csv
import json
import math
import sys
from pathlib import Path

LETTERS = ("A", "B", "C", "D")
BN_LETTER = {"ক": "A", "খ": "B", "গ": "C", "ঘ": "D"}
MODELS = ("llama3.1:8b", "gemma3:12b", "qwen3.8:27b", "gpt-oss:20b", "openai/gpt-oss-120b")
PROMPTS = {"paired_bn": ("bn", "conf_bn_v1"), "paired_en": ("en", "conf_en_v1")}
SECOND_RUN = {"llama3.1:8b": "tokprob__{ds}__{prompt}__llama3.1-8b.jsonl"}
FIELDS = ["id", "model", "lang", "answer", "gold", "conf", "tokprob"]


def read_jsonl(path):
    with open(path, encoding="utf-8") as f:
        return [json.loads(line) for line in f if line.strip()]


def first_valid(path, ids):
    """id -> first record without an error, for the wanted ids."""
    ids, out = set(ids), {}
    for rec in read_jsonl(path):
        if rec["id"] in ids and not rec.get("error") and rec["id"] not in out:
            out[rec["id"]] = rec
    return out


def _letter(token):
    t = token.strip().strip('"').strip("'").strip()
    t = BN_LETTER.get(t, t.upper() if len(t) == 1 else t)
    return t if t in LETTERS else None


def token_probability(rec):
    """Probability of the chosen letter among A-D at the last 'answer' key, or None."""
    toks = rec.get("logprobs") or []
    pos = None
    for i, (token, _, _) in enumerate(toks):
        if "answer" in token.lower():
            for j in range(i + 1, min(i + 5, len(toks))):
                if _letter(toks[j][0]) == rec.get("parsed_answer"):
                    pos = j
                    break
    if pos is None:
        return None
    mass = dict.fromkeys(LETTERS, 0.0)
    for t, lp in toks[pos][2]:
        if _letter(t):
            mass[_letter(t)] += math.exp(lp)
    total = sum(mass.values())
    if total <= 0 or mass[rec["parsed_answer"]] <= 0:
        return None
    return mass[rec["parsed_answer"]] / total


def export(calib_root, out):
    """Write the table to `out` and return its rows. Refuses incomplete runs."""
    code = Path(calib_root) / "code"
    man = json.loads((code / "run_manifest.json").read_text(encoding="utf-8"))
    sets = json.loads((code / man["sets_file"]).read_text(encoding="utf-8"))
    rows = []
    for r in man["runs"]:
        parts = r["name"].split(":")
        if r["stage"] != "full" or r["model"] not in MODELS or len(parts) < 3 or parts[1] not in PROMPTS:
            continue
        lang, prompt = PROMPTS[parts[1]]
        if parts[2] != prompt:
            continue
        ids = sets[r["set"]]
        recs = first_valid(code / r["out"], ids)
        # Llama 3.1 8B: token probabilities come from a separate second run of the same prompt
        # (calibration study, score_tokprob.py); used only where its answer equals the main run's.
        second = {}
        if r["model"] in SECOND_RUN:
            f = code / "runs" / SECOND_RUN[r["model"]].format(ds=parts[1], prompt=prompt)
            if f.exists():
                second = first_valid(f, ids)
        if len(recs) != len(ids):
            sys.exit(f"incomplete run {r['out']}: {len(recs)} of {len(ids)} questions")
        for i in ids:
            x = recs[i]
            ans = x.get("parsed_answer") if x.get("parsed_answer") in LETTERS else ""
            conf = x.get("parsed_confidence") if ans else None
            src = x
            if r["model"] in SECOND_RUN:
                y = second.get(i)
                src = y if (y is not None and y.get("parsed_answer") == ans) else {}
            tp = token_probability(src) if ans and src else None
            rows.append({"id": i, "model": r["model"], "lang": lang, "answer": ans, "gold": x["gold"],
                         "conf": "" if conf is None else conf, "tokprob": "" if tp is None else round(tp, 6)})
    found = {(row["model"], row["lang"]) for row in rows}
    want = {(m, lang) for m in MODELS for lang in ("bn", "en")}
    if found != want:
        sys.exit(f"missing runs: {sorted(want - found)}")
    out = Path(out)
    out.parent.mkdir(parents=True, exist_ok=True)
    with open(out, "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=FIELDS)
        w.writeheader()
        w.writerows(rows)
    return rows


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--calib-root", default="D:/bangla-med-calibration")
    ap.add_argument("--out", default=str(Path(__file__).resolve().parents[1] / "data" / "answers.csv"))
    a = ap.parse_args()
    rows = export(a.calib_root, a.out)
    print(f"wrote {a.out}: {len(rows)} rows")
