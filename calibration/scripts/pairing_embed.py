"""Stage 2: embed every Bangla translated item and every English MMedBench item
(Test + Train) with a multilingual sentence encoder, and store the top-5 English
neighbours of each Bangla item. Evidence only; the pairing decision is made in
build_pairs.py.

Usage: python scripts/pairing_embed.py <processed_dir> <mmedbench_extracted_dir> <cache_dir>
"""
import io
import json
import sys
import time
from pathlib import Path

import numpy as np
from sentence_transformers import SentenceTransformer

sys.stdout = io.TextIOWrapper(sys.stdout.buffer, encoding="utf-8", line_buffering=True)
proc, ext, cache = Path(sys.argv[1]), Path(sys.argv[2]), Path(sys.argv[3])
cache.mkdir(parents=True, exist_ok=True)
MODEL = "intfloat/multilingual-e5-small"
MODEL_REV = None  # resolved revision is printed and stored below

bn = [json.loads(l) for l in (proc / "banglammedbench.jsonl").read_text(encoding="utf-8").splitlines()]
pool = []
for split in ["Test", "Train"]:
    rows = [json.loads(l) for l in (ext / "MMedBench" / split / "English.jsonl").read_text(encoding="utf-8").splitlines()]
    pool += [(split, k, r) for k, r in enumerate(rows)]

fmt = lambda q, o: "query: " + q + " " + " ; ".join(o)
bn_text = [fmt(r["question"], [r[x] for x in "ABCD"]) for r in bn]
en_text = [fmt(r["question"], [r["options"][x] for x in "ABCD"]) for _, _, r in pool]

model = SentenceTransformer(MODEL, device="cpu")
model.max_seq_length = 512
t0 = time.time()
bn_emb = model.encode(bn_text, batch_size=16, normalize_embeddings=True, show_progress_bar=False)
print(f"bangla encoded: {bn_emb.shape} in {time.time()-t0:.0f}s")
en_path = cache / "en_pool_e5small.npy"
if en_path.exists() and np.load(en_path).shape[0] == len(en_text):
    en_emb = np.load(en_path)
    print("english pool loaded from cache")
else:
    t0 = time.time()
    order = np.argsort([len(t) for t in en_text])  # length-sorted batches are much faster
    en_emb = np.zeros((len(en_text), bn_emb.shape[1]), dtype=np.float32)
    B = 32
    for s in range(0, len(order), B):
        idx = order[s:s + B]
        en_emb[idx] = model.encode([en_text[i] for i in idx], batch_size=B, normalize_embeddings=True, show_progress_bar=False)
        if (s // B) % 60 == 0:
            print(f"   english {s}/{len(order)}  {time.time()-t0:.0f}s")
    np.save(en_path, en_emb)
np.save(cache / "bn_e5small.npy", bn_emb)

sim = bn_emb @ en_emb.T
top = np.argsort(-sim, axis=1)[:, :5]
with open(cache / "neighbours_e5small.jsonl", "w", encoding="utf-8", newline="\n") as f:
    for i, r in enumerate(bn):
        f.write(json.dumps({
            "id": r["id"],
            "neighbours": [{"split": pool[j][0], "index": pool[j][1], "sim": round(float(sim[i, j]), 4)} for j in top[i]],
        }) + "\n")
print("model:", MODEL, "| pool:", len(pool), "| written:", cache / "neighbours_e5small.jsonl")
m = sim[np.arange(len(bn)), top[:, 0]] - sim[np.arange(len(bn)), top[:, 1]]
print("top1 sim quartiles:", np.round(np.quantile(sim[np.arange(len(bn)), top[:, 0]], [0, .05, .25, .5, .75, 1]), 3).tolist())
print("top1-top2 margin quartiles:", np.round(np.quantile(m, [0, .05, .25, .5, .75, 1]), 3).tolist())
