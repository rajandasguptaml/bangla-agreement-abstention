"""Stage 2 exploration: is BanglaMMedBench row i the translation of English MMedBench Test row i?

Uses only language-independent evidence: gold letter, numbers, Latin-script tokens.
Read-only; prints diagnostics.

Usage: python -I scripts/pairing_explore.py <processed_dir> <mmedbench_extracted_dir>
"""
import io
import json
import re
import sys
from collections import Counter
from pathlib import Path

sys.stdout = io.TextIOWrapper(sys.stdout.buffer, encoding="utf-8")
proc, ext = Path(sys.argv[1]), Path(sys.argv[2])
BN_DIGITS = str.maketrans("০১২৩৪৫৬৭৮৯", "0123456789")
NUM = re.compile(r"\d+(?:\.\d+)?")


def numbers(text):
    t = text.translate(BN_DIGITS)
    t = re.sub(r"(?<=\d),(?=\d{3}\b)", "", t)
    return Counter(str(float(x)) for x in NUM.findall(t))


def jaccard(a, b):
    if not a and not b:
        return None
    inter = sum((a & b).values())
    union = sum((a | b).values())
    return inter / union


def full_text(q, opts):
    return q + " || " + " | ".join(opts)


bn = [json.loads(l) for l in (proc / "banglammedbench.jsonl").read_text(encoding="utf-8").splitlines()]
en = [json.loads(l) for l in (ext / "MMedBench" / "Test" / "English.jsonl").read_text(encoding="utf-8").splitlines()]
print("bangla rows:", len(bn), "| english test rows:", len(en))

bn_num = [numbers(full_text(r["question"], [r[x] for x in "ABCD"])) for r in bn]
en_num = [numbers(full_text(r["question"], [r["options"][x] for x in "ABCD"])) for r in en]

# 1. positional hypothesis
agree = [bn[i]["gold_raw"].strip() == en[i]["answer_idx"] for i in range(len(bn))]
print("positional gold-letter agreement:", sum(agree), "/", len(bn))
print("   positions where letters disagree:", [(bn[i]["id"], bn[i]["gold_raw"], en[i]["answer_idx"]) for i in range(len(bn)) if not agree[i]][:30])
jac = [jaccard(bn_num[i], en_num[i]) for i in range(len(bn))]
have = [j for j in jac if j is not None]
print("positional number-Jaccard: items with numbers on either side:", len(have),
      "| ==1.0:", sum(j == 1.0 for j in have), "| >=0.8:", sum(j >= 0.8 for j in have),
      "| >=0.5:", sum(j >= 0.5 for j in have), "| <0.5:", sum(j < 0.5 for j in have))
print("   items with no numbers on both sides:", sum(j is None for j in jac))

# 2. shifted hypotheses, as a control: agreement should collapse to chance (~25%) off the diagonal
for shift in [-2, -1, 1, 2, 50]:
    idx = [(i, i + shift) for i in range(len(bn)) if 0 <= i + shift < len(en)]
    a = sum(bn[i]["gold_raw"].strip() == en[j]["answer_idx"] for i, j in idx)
    js = [jaccard(bn_num[i], en_num[j]) for i, j in idx]
    js = [x for x in js if x is not None]
    print(f"control shift {shift:+d}: letter agreement {a}/{len(idx)} | mean number-Jaccard {sum(js)/len(js):.3f}")
print(f"diagonal mean number-Jaccard {sum(have)/len(have):.3f}")

# 3. global search: for each Bangla item, which English test row has the best number overlap?
best_is_diag, ties, off = 0, 0, []
for i in range(len(bn)):
    if sum(bn_num[i].values()) < 3:
        continue
    scores = [(jaccard(bn_num[i], en_num[j]) or 0.0, j) for j in range(len(en))]
    scores.sort(reverse=True)
    (s1, j1), (s2, j2) = scores[0], scores[1]
    if j1 == i and s1 > s2:
        best_is_diag += 1
    elif s1 == s2 and i in (j1, j2):
        ties += 1
    else:
        off.append((bn[i]["id"], i, j1, round(s1, 2), round(jac[i] or 0, 2)))
print("global search over items with >=3 numbers: unique best match is same position:", best_is_diag,
      "| tie including same position:", ties, "| best match elsewhere:", len(off))
for o in off[:20]:
    print("   id, pos, best_en_pos, best_score, diag_score:", o)

# 4. lowest-evidence positional pairs
print("--- 12 lowest positional number-Jaccard pairs ---")
order = sorted((j, i) for i, j in enumerate(jac) if j is not None)[:12]
for j, i in order:
    print(f"{bn[i]['id']} jaccard={j:.2f} letters bn/en={bn[i]['gold_raw']!r}/{en[i]['answer_idx']!r}")
    print("   bn nums:", sorted(bn_num[i].elements(), key=float)[:25])
    print("   en nums:", sorted(en_num[i].elements(), key=float)[:25])
