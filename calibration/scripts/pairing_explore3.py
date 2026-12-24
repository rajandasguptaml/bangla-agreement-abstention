"""Stage 2 exploration, part 3: offset structure of the Bangla -> English Train alignment.
Read-only; prints diagnostics.

Usage: python -I scripts/pairing_explore3.py <processed_dir> <mmedbench_extracted_dir>
"""
import io
import json
import re
import sys
from collections import Counter, defaultdict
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
    union = sum((a | b).values())
    return sum((a & b).values()) / union if union else 0.0


def load(split):
    return [json.loads(l) for l in (ext / "MMedBench" / split / "English.jsonl").read_text(encoding="utf-8").splitlines()]


bn = [json.loads(l) for l in (proc / "banglammedbench.jsonl").read_text(encoding="utf-8").splitlines()]
test, train = load("Test"), load("Train")
sig = lambda q, o: numbers(q + " " + " ".join(o))
bn_num = [sig(r["question"], [r[x] for x in "ABCD"]) for r in bn]
tr_num = [sig(r["question"], [r["options"][x] for x in "ABCD"]) for r in train]
te_num = [sig(r["question"], [r["options"][x] for x in "ABCD"]) for r in test]

# For every Bangla position, which offsets d (bn pos i <-> Train[i-d]) are supported?
print("letter agreement and mean number-Jaccard for Train offsets d (pair = bn[i], Train[i-d]):")
for d in range(0, 16):
    idx = [(i, i - d) for i in range(len(bn)) if 0 <= i - d < len(train)]
    a = sum(bn[i]["gold_raw"].strip() == train[j]["answer_idx"] for i, j in idx)
    mj = sum(jaccard(bn_num[i], tr_num[j]) for i, j in idx) / len(idx)
    print(f"   d={d:2d}: letters {a}/{len(idx)}  meanJ={mj:.3f}")

# Best offset per position by numeric evidence in a window
print("per-position best offset among d in 0..15 where J>=0.6 (run-length encoded):")
runs, cur = [], None
for i in range(len(bn)):
    best = max(((jaccard(bn_num[i], tr_num[i - d]), d) for d in range(0, 16) if 0 <= i - d < len(train)), default=(0, None))
    lab = best[1] if best[0] >= 0.6 else None
    if lab is None:
        continue
    if cur and cur[0] == lab:
        cur[2] = i
        cur[3] += 1
    else:
        cur = [lab, i, i, 1]
        runs.append(cur)
for lab, a, b, n in runs:
    print(f"   offset {lab}: bangla positions {a}..{b} ({n} numeric anchors)")

print("first 14 Bangla rows vs Test rows 0..13 (letter, J):")
for i in range(14):
    print(f"   pos {i} {bn[i]['id']}: bn_gold={bn[i]['gold_raw']!r} test_gold={test[i]['answer_idx']!r} J_test={jaccard(bn_num[i], te_num[i]):.2f}"
          + (f" | Train[{i-7}] gold={train[i-7]['answer_idx']!r} J={jaccard(bn_num[i], tr_num[i-7]):.2f}" if i >= 7 else ""))
print("tail: last Bangla positions vs Train under the last run's offset")
lab = runs[-1][0]
for i in range(len(bn) - 5, len(bn)):
    print(f"   pos {i}: bn_gold={bn[i]['gold_raw']!r} Train[{i-lab}] gold={train[i-lab]['answer_idx']!r} J={jaccard(bn_num[i], tr_num[i-lab]):.2f}")
