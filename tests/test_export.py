import csv
import json
import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "code"))
import export_answers as E  # noqa: E402

IDS = ["q1", "q2"]


def make_root(tmp_path, drop=None, bad=None):
    code = tmp_path / "code"
    (code / "runs").mkdir(parents=True)
    (code / "sets.json").write_text(json.dumps({"paired": IDS}), encoding="utf-8")
    runs = []
    for m in E.MODELS:
        for ds, (lang, prompt) in E.PROMPTS.items():
            out = f"runs/{ds}_{m.replace('/', '_').replace(':', '_')}.jsonl"
            recs = []
            for i in IDS:
                if drop == (m, lang, i):
                    continue
                ans = None if bad == (m, lang, i) else "A"
                recs.append({"id": i, "gold": "A", "parsed_answer": ans, "parsed_confidence": 90.0,
                             "logprobs": [["answer", -0.1, []], ['":"', -0.1, []],
                                          ["A", -0.1, [["A", -0.1], ["B", -2.3]]]]})
            (code / out).write_text("\n".join(json.dumps(r) for r in recs), encoding="utf-8")
            runs.append({"stage": "full", "model": m, "set": "paired",
                         "name": f"full:{ds}:{prompt}:{m}", "out": out})
    (code / "run_manifest.json").write_text(json.dumps({"sets_file": "sets.json", "runs": runs}), encoding="utf-8")
    return tmp_path


def test_export_writes_one_row_per_question_model_language(tmp_path):
    rows = E.export(make_root(tmp_path), tmp_path / "a.csv")
    assert len(rows) == len(IDS) * len(E.MODELS) * 2
    with open(tmp_path / "a.csv", encoding="utf-8") as f:
        assert next(csv.reader(f)) == E.FIELDS


def test_export_counts_parse_failure_as_empty(tmp_path):
    rows = E.export(make_root(tmp_path, bad=("gemma3:12b", "bn", "q2")), tmp_path / "a.csv")
    r = [x for x in rows if x["model"] == "gemma3:12b" and x["lang"] == "bn" and x["id"] == "q2"][0]
    assert r["answer"] == "" and r["conf"] == "" and r["tokprob"] == ""


def test_export_token_probability_among_letters(tmp_path):
    rows = E.export(make_root(tmp_path), tmp_path / "a.csv")
    expected = 1 / (1 + pow(2.718281828459045, -2.2))
    g = [x for x in rows if x["model"] == "gemma3:12b"][0]
    assert g["tokprob"] == pytest.approx(expected, abs=1e-5)


def test_export_llama_token_probability_only_from_its_second_run(tmp_path):
    rows = E.export(make_root(tmp_path), tmp_path / "a.csv")
    assert all(x["tokprob"] == "" for x in rows if x["model"] == "llama3.1:8b")


def test_export_refuses_incomplete_run(tmp_path):
    with pytest.raises(SystemExit, match="incomplete run"):
        E.export(make_root(tmp_path, drop=("llama3.1:8b", "en", "q1")), tmp_path / "a.csv")
