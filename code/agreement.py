"""Agreement selectors on the per-answer table (named agreement.py: 'selectors' is a standard-library module).

wide(df): one row per question, columns ans_<model>_<lang>, conf_<model>_<lang>, tok_<model>_<lang>, gold.
same_model(w, model): answer when the model's Bangla and English answers agree (S1).
plurality(w, models, langs, rank): agreement score = number of voters giving the plurality answer
    (S2 Bangla, S3 English, S4 all ten voters). An empty answer (parse failure) never votes, so two
    failures never agree. Ties go to the answer of the voter earliest in `rank`.
correct(answer, gold): an empty answer is wrong.
"""
from collections import Counter

import numpy as np
import pandas as pd


def wide(df):
    df = df.copy()
    df["conf"] = pd.to_numeric(df["conf"], errors="coerce")
    df["tokprob"] = pd.to_numeric(df["tokprob"], errors="coerce")
    df["answer"] = df["answer"].fillna("").astype(str)
    out = pd.DataFrame(index=pd.Index(sorted(df["id"].unique()), name="id"))
    out["gold"] = df.groupby("id")["gold"].first()
    for (m, lg), g in df.groupby(["model", "lang"]):
        g = g.set_index("id")
        out[f"ans_{m}_{lg}"] = g["answer"]
        out[f"conf_{m}_{lg}"] = g["conf"]
        out[f"tok_{m}_{lg}"] = g["tokprob"]
    return out


def correct(answer, gold):
    answer, gold = np.asarray(answer, object), np.asarray(gold, object)
    return (answer != "") & (answer == gold)


def same_model(w, model):
    bn, en = w[f"ans_{model}_bn"].to_numpy(object), w[f"ans_{model}_en"].to_numpy(object)
    answered = (bn != "") & (bn == en)
    return answered, np.where(answered, bn, "")


def plurality(w, models, langs, rank):
    """Return (score: int array, answer: str array)."""
    voters = [(m, lg) for lg in langs for m in models]
    order = {m: i for i, m in enumerate(rank)}
    cols = [w[f"ans_{m}_{lg}"].to_numpy(object) for m, lg in voters]
    score, answer = np.zeros(len(w), int), np.full(len(w), "", object)
    for q in range(len(w)):
        votes = [(c[q], m) for c, (m, _) in zip(cols, voters) if c[q] != ""]
        if not votes:
            continue
        counts = Counter(a for a, _ in votes)
        top = max(counts.values())
        tied = {a for a, n in counts.items() if n == top}
        best = min((order.get(m, len(order)), a) for a, m in votes if a in tied)[1]
        answer[q], score[q] = best, top
    return score, answer
