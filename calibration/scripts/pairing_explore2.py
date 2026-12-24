"""Stage 2 exploration, part 2: search the whole English MMedBench (Test + Train)
for each Bangla item using number signatures, and look for an ordering pattern.
Read-only; prints diagnostics.

Usage: python -I scripts/pairing_explore2.py <processed_dir> <mmedbench_extracted_dir>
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


bn = [json.loads(l) for l in (proc / "banglammedbench.jsonl").read_text(encoding="utf-8").splitlines()]
pool = []
for split in ["Test", "Train"]:
    rows = [json.loads(l) for l in (ext / "MMedBench" / split / "English.jsonl").read_text(encoding="utf-8").splitlines()]
    for k, r in enumerate(rows):
        pool.append((split, k, r))
print("bangla:", len(bn), "| english pool:", len(pool))

bn_num = [numbers(r["question"] + " " + " ".join(r[x] for x in "ABCD")) for r in bn]
en_num = [numbers(r["question"] + " " + " ".join(r["options"][x] for x in "ABCD")) for _, _, r in pool]

# inverted index on numbers to keep the search fast
inv = defaultdict(set)
for j, c in enumerate(en_num):
    for n in c:
        inv[n].add(j)

results = []
for i, r in enumerate(bn):
    n_i = sum(bn_num[i].values())
    cand = set()
    for n in bn_num[i]:
        cand |= inv.get(n, set())
    scored = sorted(((jaccard(bn_num[i], en_num[j]), j) for j in cand), reverse=True)[:3]
    results.append((i, n_i, scored))

bins = Counter()
conf = []
for i, n_i, scored in results:
    if not scored:
        bins["no candidate (no numbers)"] += 1
        continue
    s1, j1 = scored[0]
    s2 = scored[1][0] if len(scored) > 1 else 0.0
    letter = bn[i]["gold_raw"].strip() == pool[j1][2]["answer_idx"]
    if n_i >= 4 and s1 >= 0.8 and s1 - s2 >= 0.3:
        bins["strong numeric match (>=4 numbers, J>=0.8, margin>=0.3)"] += 1
        bins["   of which gold letter agrees"] += letter
        conf.append((i, j1, letter))
    elif s1 >= 0.5 and s1 - s2 >= 0.2:
        bins["moderate numeric match"] += 1
        bins["   moderate: gold letter agrees"] += letter
    else:
        bins["weak/ambiguous"] += 1
for k, v in bins.items():
    print(f"{k}: {v}")

print("--- source split of strong matches ---")
print(Counter(pool[j][0] for _, j, _ in conf))
print("--- sequence of strong matches (bangla pos -> split:index), first 60 ---")
print(" ".join(f"{i}->{pool[j][0][:2]}:{pool[j][1]}" for i, j, _ in conf[:60]))
print("--- strong matches whose gold letter DISAGREES (first 15) ---")
for i, j, letter in [c for c in conf if not c[2]][:15]:
    e = pool[j][2]
    print(f"{bn[i]['id']} bn_gold={bn[i]['gold_raw']!r} en={pool[j][0]}:{pool[j][1]} en_gold={e['answer_idx']!r}")
    print("   bn opts:", [bn[i][x][:28] for x in "ABCD"])
    print("   en opts:", [e["options"][x][:28] for x in "ABCD"])
