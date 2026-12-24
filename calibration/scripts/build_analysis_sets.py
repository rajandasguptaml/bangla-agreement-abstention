"""Write the id lists every later stage must use, so set membership is defined once.

Usage: python -I scripts/build_analysis_sets.py <processed_dir>
"""
import io
import json
import sys
from pathlib import Path

sys.stdout = io.TextIOWrapper(sys.stdout.buffer, encoding="utf-8")
proc = Path(sys.argv[1])
read = lambda n: [json.loads(l) for l in (proc / n).read_text(encoding="utf-8").splitlines() if l.strip()]

med, mmb, pairs = read("banglamedqa.jsonl"), read("banglammedbench.jsonl"), read("pairs_mmedbench.jsonl")
blocking = lambda r: set(r["flags"]) - {"explanation_missing", "duplicate_of_earlier_row"}
verified = {p["id"] for p in pairs if p["status"] == "verified"}
second = {p["id"] for p in pairs if "probable_second_translation_of" in p}

sets = {
    # main BanglaMedQA set: scorable and deduplicated (author decision, checkpoint 1)
    "banglamedqa_main": [r["id"] for r in med if r["usable"]],
    # only for comparison with the base paper in stage 3: scorable, repeats kept
    "banglamedqa_scorable_with_repeats": [r["id"] for r in med if not blocking(r)],
    # translated set: scorable, second translations of the same English question removed
    "banglammedbench_main": [r["id"] for r in mmb if r["usable"] and r["id"] not in second],
    # Bangla-English paired set: scorable Bangla item with a verified English original
    "paired_bn_en": [r["id"] for r in mmb if r["usable"] and r["id"] in verified],
}
assert set(sets["paired_bn_en"]) <= set(sets["banglammedbench_main"])
# stage 4 pilot samples: fixed seed, drawn once, kept in file order
import random  # noqa: E402

rnd = random.Random(20261124)
pick = lambda ids, k: (lambda chosen: [i for i in ids if i in chosen])(set(rnd.sample(ids, k)))
sets["pilot_banglamedqa_100"] = pick(sets["banglamedqa_main"], 100)
sets["pilot_paired_50"] = pick(sets["paired_bn_en"], 50)
(proc / "analysis_sets.json").write_text(json.dumps(sets, indent=1), encoding="utf-8")
for k, v in sets.items():
    print(f"{k}: {len(v)}")
print("in banglammedbench_main but not paired:", sorted(set(sets["banglammedbench_main"]) - set(sets["paired_bn_en"])))
print("scorable translated rows excluded as second translations:", sorted(r["id"] for r in mmb if r["usable"] and r["id"] in second))

# show the three gap-filled pairs that were confirmed without number agreement
en = {json.loads(l)["id"]: json.loads(l) for l in (proc / "mmedbench_en_paired.jsonl").read_text(encoding="utf-8").splitlines()}
by = {r["id"]: r for r in mmb}
for p in pairs:
    if p.get("method") == "gap_fill" and not p["numbers_agree"]:
        b, e = by[p["id"]], en[p["id"]]
        print("-" * 60)
        print(p["id"], "-> Train:", p["index"], "| gold bn/en:", b["gold"], e["gold"], "| sim:", p["sim"])
        print("  bn:", b["question"][:230])
        print("  en:", e["question"][:230])
        print("  bn opts:", [b[x][:30] for x in "ABCD"])
        print("  en opts:", [e[x][:30] for x in "ABCD"])
