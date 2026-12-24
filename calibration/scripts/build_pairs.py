"""Stage 2: decide Bangla <-> English pairs for the translated set and write them.

Candidate for each Bangla item = its top-1 embedding neighbour over the whole
English MMedBench (Test + Train, 11,451 items). A candidate becomes a pair only
if independent evidence confirms it:

  verified  : gold letters agree AND (numbers agree OR the candidate is adjacent
              in the source file to the candidate of the previous/next Bangla row)
  gap fill  : second pass for rows whose top-1 failed; see "pass 2" below
  unmatched : anything else. Never paired, listed for manual review.

"numbers agree" = the Bangla item has >= 3 numbers and the multiset Jaccard with
the English item's numbers is >= 0.6 (Bangla digits converted to Latin).

Usage: python -I scripts/build_pairs.py <processed_dir> <mmedbench_extracted_dir> <cache_dir>
"""
import csv
import io
import json
import random
import re
import sys
from collections import Counter
from pathlib import Path

sys.stdout = io.TextIOWrapper(sys.stdout.buffer, encoding="utf-8")
proc, ext, cache = Path(sys.argv[1]), Path(sys.argv[2]), Path(sys.argv[3])
BN_DIGITS = str.maketrans("০১২৩৪৫৬৭৮৯", "0123456789")
NUM = re.compile(r"\d+(?:\.\d+)?")
MIN_NUMS, MIN_J = 3, 0.6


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
nb = {r["id"]: r["neighbours"] for r in read_jsonl(cache / "neighbours_e5small.jsonl")}
sig_bn = lambda r: numbers(r["question"] + " " + " ".join(r[x] for x in "ABCD"))
sig_en = lambda r: numbers(r["question"] + " " + " ".join(r["options"][x] for x in "ABCD"))

cands = []
for r in bn:
    top = nb[r["id"]]
    c = top[0]
    e = en[c["split"]][c["index"]]
    nb_sig = sig_bn(r)
    cands.append({
        "id": r["id"], "split": c["split"], "index": c["index"], "sim": c["sim"],
        "margin": round(c["sim"] - top[1]["sim"], 4),
        "letters_agree": r["gold"] is not None and r["gold"] == e["answer_idx"],
        "bn_gold": r["gold"], "en_gold": e["answer_idx"],
        "n_numbers_bn": sum(nb_sig.values()),
        "number_jaccard": round(jaccard(nb_sig, sig_en(e)), 3),
    })
for i, c in enumerate(cands):
    c["numbers_agree"] = c["n_numbers_bn"] >= MIN_NUMS and c["number_jaccard"] >= MIN_J
    prev_ok = i > 0 and cands[i - 1]["split"] == c["split"] and cands[i - 1]["index"] == c["index"] - 1
    next_ok = i + 1 < len(cands) and cands[i + 1]["split"] == c["split"] and cands[i + 1]["index"] == c["index"] + 1
    c["adjacent_in_source"] = prev_ok or next_ok
    c["status"] = "verified" if c["letters_agree"] and (c["numbers_agree"] or c["adjacent_in_source"]) else "unmatched"

# one English item must not be claimed by two verified Bangla items
claims = Counter((c["split"], c["index"]) for c in cands if c["status"] == "verified")
for c in cands:
    if c["status"] == "verified" and claims[(c["split"], c["index"])] > 1:
        c["status"] = "unmatched"
        c["reason"] = "english item claimed by more than one Bangla item"
for c in cands:
    if c["status"] == "unmatched" and "reason" not in c:
        why = []
        if not c["letters_agree"]:
            why.append("gold letters differ" if c["bn_gold"] else "Bangla gold missing")
        if not (c["numbers_agree"] or c["adjacent_in_source"]):
            why.append("no number or adjacency confirmation")
        c["reason"] = "; ".join(why)

# ---- pass 2: gap fill -------------------------------------------------------
# The embedding top-1 is sometimes wrong. If the Bangla rows directly before and
# after an unmatched row are verified against Train rows a and a+2, exactly one
# English row (a+1) lies between them. It is accepted only if the gold letters
# agree AND (number Jaccard >= 0.6 OR it is among the row's embedding top-5).
import numpy as np  # noqa: E402

bn_emb = np.load(cache / "bn_e5small.npy")
en_emb = np.load(cache / "en_pool_e5small.npy")
POOL_OFFSET = {"Test": 0, "Train": len(en["Test"])}
pass1 = [c["status"] == "verified" for c in cands]
taken = {(c["split"], c["index"]) for c in cands if c["status"] == "verified"}
for i, c in enumerate(cands):
    c["method"] = "top1" if c["status"] == "verified" else None
    if c["status"] == "verified" or i == 0 or i + 1 >= len(cands):
        continue
    p, n = cands[i - 1], cands[i + 1]
    if not (pass1[i - 1] and pass1[i + 1] and p["split"] == n["split"] == "Train" and n["index"] - p["index"] == 2):
        continue
    g = p["index"] + 1
    if ("Train", g) in taken:
        continue
    e, b = en["Train"][g], bn[i]
    s = sig_bn(b)
    j = jaccard(s, sig_en(e))
    in_top5 = any(x["split"] == "Train" and x["index"] == g for x in nb[b["id"]])
    letters = b["gold"] is not None and b["gold"] == e["answer_idx"]
    if letters and (j >= MIN_J or in_top5):
        c["rejected_top1"] = {"split": c["split"], "index": c["index"], "sim": c["sim"]}
        c.update({
            "split": "Train", "index": g,
            "sim": round(float(bn_emb[i] @ en_emb[POOL_OFFSET["Train"] + g]), 4), "margin": None,
            "letters_agree": True, "en_gold": e["answer_idx"], "number_jaccard": round(j, 3),
            "numbers_agree": j >= MIN_J, "in_top5": in_top5, "adjacent_in_source": True,
            "status": "verified", "method": "gap_fill",
        })
        c.pop("reason", None)
        taken.add(("Train", g))

# ---- second translations ----------------------------------------------------
# An unmatched row whose top-1 has matching numbers but is already paired to
# another Bangla row is a second translation of the same English question.
owner = {(c["split"], c["index"]): c["id"] for c in cands if c["status"] == "verified"}
for c in cands:
    if c["status"] != "verified" and c["numbers_agree"] and (c["split"], c["index"]) in owner:
        c["probable_second_translation_of"] = owner[(c["split"], c["index"])]
        c["reason"] = "second translation of an English question already paired to " + owner[(c["split"], c["index"])]

# ---- English questions that are themselves duplicated in MMedBench ------------
txt_owner = {}
for c in cands:
    if c["status"] != "verified":
        continue
    e = en[c["split"]][c["index"]]
    key = " ".join(e["question"].split())
    if key in txt_owner:
        c["english_duplicate_of"] = txt_owner[key]
    else:
        txt_owner[key] = c["id"]

# ---- order check on the final verified Train pairs ----------------------------
seq = [c["index"] for c in cands if c["status"] == "verified" and c["split"] == "Train"]
order_violations = sum(b <= a for a, b in zip(seq, seq[1:]))
steps = Counter(b - a for a, b in zip(seq, seq[1:]))

# option-order diagnostic on verified pairs: numbers inside each option, letter by letter
opt_checked = opt_mismatch = 0
mism_ids = []
for r, c in zip(bn, cands):
    if c["status"] != "verified":
        continue
    e = en[c["split"]][c["index"]]
    bad = False
    for x in "ABCD":
        ne, nbn = numbers(e["options"][x]), numbers(r[x])
        if ne and nbn:
            opt_checked += 1
            if ne != nbn:
                opt_mismatch += 1
                bad = True
    if bad:
        mism_ids.append(r["id"])

with open(proc / "pairs_mmedbench.jsonl", "w", encoding="utf-8", newline="\n") as f:
    for c in cands:
        f.write(json.dumps(c, ensure_ascii=False) + "\n")
by_id = {r["id"]: r for r in bn}
with open(proc / "mmedbench_en_paired.jsonl", "w", encoding="utf-8", newline="\n") as f:
    for c in cands:
        if c["status"] != "verified":
            continue
        e = en[c["split"]][c["index"]]
        b = by_id[c["id"]]
        f.write(json.dumps({
            "id": c["id"], "question": e["question"],
            "A": e["options"]["A"], "B": e["options"]["B"], "C": e["options"]["C"], "D": e["options"]["D"],
            "gold": e["answer_idx"], "en_split": c["split"], "en_index": c["index"],
            "usmle_step": e.get("meta_info"),
            "bangla_usable": b["usable"], "bangla_flags": b["flags"],
        }, ensure_ascii=False) + "\n")

ver = [c for c in cands if c["status"] == "verified"]
unm = [c for c in cands if c["status"] != "verified"]
usable_pairs = [c for c in ver if by_id[c["id"]]["usable"]]
report = {
    "embedding_model": "intfloat/multilingual-e5-small",
    "english_pool": {s: len(v) for s, v in en.items()},
    "bangla_rows": len(bn),
    "verified_pairs": len(ver),
    "verified_pairs_with_usable_bangla_item": len(usable_pairs),
    "unmatched": len(unm),
    "verified_by_source_split": dict(Counter(c["split"] for c in ver)),
    "usable_pairs_by_source_split": dict(Counter(c["split"] for c in usable_pairs)),
    "verified_by_method": dict(Counter(c["method"] for c in ver)),
    "verified_evidence": {
        "letters+numbers+adjacency": sum(c["numbers_agree"] and c["adjacent_in_source"] for c in ver),
        "letters+numbers_only": sum(c["numbers_agree"] and not c["adjacent_in_source"] for c in ver),
        "letters+adjacency_only": sum(c["adjacent_in_source"] and not c["numbers_agree"] for c in ver),
    },
    "gap_fill_detail": {
        "numbers_and_top5": sum(c["method"] == "gap_fill" and c["numbers_agree"] and c["in_top5"] for c in ver),
        "numbers_only": sum(c["method"] == "gap_fill" and c["numbers_agree"] and not c["in_top5"] for c in ver),
        "top5_only": sum(c["method"] == "gap_fill" and not c["numbers_agree"] and c["in_top5"] for c in ver),
    },
    "train_order_check": {"verified_train_pairs": len(seq), "order_violations": order_violations,
                          "index_step_counts": {str(k): v for k, v in sorted(steps.items())}},
    "second_translations": {c["id"]: c["probable_second_translation_of"] for c in cands if "probable_second_translation_of" in c},
    "english_duplicates_within_verified": {c["id"]: c["english_duplicate_of"] for c in cands if "english_duplicate_of" in c},
    "unmatched_reasons": dict(Counter(c["reason"] for c in unm)),
    "unmatched_ids": {c["id"]: c["reason"] for c in unm},
    "option_order_check": {"options_with_numbers_compared": opt_checked, "mismatching": opt_mismatch, "ids": mism_ids},
    "min_sim_verified": min(c["sim"] for c in ver),
}
for x in mism_ids:
    b, c = by_id[x], next(c for c in cands if c["id"] == x)
    e = en[c["split"]][c["index"]]
    print("OPTION NUMBER MISMATCH", x, "| bn:", [b[k] for k in "ABCD"], "| en:", [e["options"][k] for k in "ABCD"])
(proc / "stage2_pairing_report.json").write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")

# spot-check sheet: every unmatched row, every gap-filled row, every option-number mismatch,
# plus 40 random pairs verified through the embedding top-1
random.seed(20261123)
sample = ({c["id"] for c in unm} | set(mism_ids) | {c["id"] for c in ver if c["method"] == "gap_fill"}
          | {c["id"] for c in random.sample([c for c in ver if c["method"] == "top1"], 40)})
with open(proc / "pairing_spotcheck.csv", "w", encoding="utf-8-sig", newline="") as f:
    w = csv.writer(f)
    w.writerow(["id", "status", "reason", "en_source", "sim", "bn_gold", "en_gold", "bn_question", "en_question",
                "bn_A", "en_A", "bn_B", "en_B", "bn_C", "en_C", "bn_D", "en_D", "your_verdict"])
    for c in cands:
        if c["id"] not in sample:
            continue
        b, e = by_id[c["id"]], en[c["split"]][c["index"]]
        row = [c["id"], c["status"] + ("/" + c["method"] if c["method"] else ""), c.get("reason", ""),
               f"{c['split']}:{c['index']}", c["sim"], b["gold_raw"], e["answer_idx"],
               b["question"], e["question"]]
        for x in "ABCD":
            row += [b[x], e["options"][x]]
        w.writerow(row + [""])
print(json.dumps(report, ensure_ascii=False, indent=2))
print("spot-check rows:", len(sample))
