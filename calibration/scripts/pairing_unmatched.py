"""Stage 2 diagnostic: for every unmatched Bangla item, show the evidence for each
plausible English candidate (embedding top-5, and the Train rows that lie between
the nearest verified neighbours). Read-only.

Usage: python -I scripts/pairing_unmatched.py <processed_dir> <mmedbench_extracted_dir> <cache_dir>
"""
import io
import json
import re
import sys
from collections import Counter
from pathlib import Path

sys.stdout = io.TextIOWrapper(sys.stdout.buffer, encoding="utf-8")
proc, ext, cache = Path(sys.argv[1]), Path(sys.argv[2]), Path(sys.argv[3])
BN_DIGITS = str.maketrans("০১২৩৪৫৬৭৮৯", "0123456789")
NUM = re.compile(r"\d+(?:\.\d+)?")


def numbers(text):
    t = text.translate(BN_DIGITS)
    t = re.sub(r"(?<=\d),(?=\d{3}\b)", "", t)
    return Counter(str(float(x)) for x in NUM.findall(t))


def jaccard(a, b):
    union = sum((a | b).values())
    return sum((a & b).values()) / union if union else 0.0


def read_jsonl(p):
    return [json.loads(l) for l in Path(p).read_text(encoding="utf-8").splitlines() if l.strip()]


bn = read_jsonl(proc / "banglammedbench.jsonl")
en = {s: read_jsonl(ext / "MMedBench" / s / "English.jsonl") for s in ["Test", "Train"]}
pairs = read_jsonl(proc / "pairs_mmedbench.jsonl")
nb = {r["id"]: r["neighbours"] for r in read_jsonl(cache / "neighbours_e5small.jsonl")}
sig_bn = lambda r: numbers(r["question"] + " " + " ".join(r[x] for x in "ABCD"))
sig_en = lambda r: numbers(r["question"] + " " + " ".join(r["options"][x] for x in "ABCD"))

used = {(p["split"], p["index"]): p["id"] for p in pairs if p["status"] == "verified"}
for i, p in enumerate(pairs):
    if p["status"] == "verified":
        continue
    prev = next((pairs[k] for k in range(i - 1, -1, -1) if pairs[k]["status"] == "verified" and pairs[k]["split"] == "Train"), None)
    nxt = next((pairs[k] for k in range(i + 1, len(pairs)) if pairs[k]["status"] == "verified" and pairs[k]["split"] == "Train"), None)
    lo = prev["index"] if prev else -1
    hi = nxt["index"] if nxt else lo + 6
    bn_gap = (int(nxt["id"][4:]) if nxt else len(pairs) + 1) - (int(prev["id"][4:]) if prev else 0) - 1
    r = bn[i]
    s = sig_bn(r)
    print(f"{r['id']} gold={r['gold_raw']!r} nums={sum(s.values())} | reason: {p['reason']}")
    print(f"   between verified {prev['id'] if prev else None}->Train:{lo} and {nxt['id'] if nxt else None}->Train:{hi}"
          f" | unmatched Bangla rows in gap: {bn_gap} | English Train rows in gap: {hi - lo - 1}")
    seen = set()
    for n in nb[r["id"]]:
        e = en[n["split"]][n["index"]]
        seen.add((n["split"], n["index"]))
        print(f"      top5 {n['split']}:{n['index']} sim={n['sim']} letter={'Y' if r['gold'] == e['answer_idx'] else 'N'}"
              f" J={jaccard(s, sig_en(e)):.2f} already_paired_to={used.get((n['split'], n['index']))}")
    for j in range(lo + 1, hi):
        e = en["Train"][j]
        tag = "(also top5)" if ("Train", j) in seen else ""
        print(f"      gap  Train:{j} letter={'Y' if r['gold'] == e['answer_idx'] else 'N'} J={jaccard(s, sig_en(e)):.2f} {tag}")
