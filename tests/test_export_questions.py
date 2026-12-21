import json
import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "code"))
import export_questions as Q  # noqa: E402


def item(i, lang):
    return {"id": i, "question": f"{lang} question {i}", "A": "a", "B": "b", "C": "c", "D": "d", "gold": "A"}


def make_root(tmp_path, en_ids=("q1", "q2")):
    proc = tmp_path / "code" / "data" / "processed"
    proc.mkdir(parents=True)
    (proc / "analysis_sets.json").write_text(json.dumps({"paired_bn_en": ["q1", "q2"]}), encoding="utf-8")
    (proc / "banglammedbench.jsonl").write_text(
        "\n".join(json.dumps(item(i, "bn")) for i in ("q1", "q2", "q3")), encoding="utf-8")
    (proc / "mmedbench_en_paired.jsonl").write_text(
        "\n".join(json.dumps(item(i, "en")) for i in en_ids), encoding="utf-8")
    return tmp_path


def test_export_keeps_both_languages_for_the_paired_set(tmp_path):
    out = Q.export_questions(make_root(tmp_path), tmp_path / "q.json")
    assert sorted(out) == ["q1", "q2"]  # q3 is not in the paired set
    assert out["q1"]["bn"]["question"] == "bn question q1"
    assert out["q1"]["en"] == {"question": "en question q1", "A": "a", "B": "b", "C": "c", "D": "d"}
    assert json.loads((tmp_path / "q.json").read_text(encoding="utf-8")) == out


def test_export_refuses_a_missing_english_item(tmp_path):
    with pytest.raises(SystemExit):
        Q.export_questions(make_root(tmp_path, en_ids=("q1",)), tmp_path / "q.json")
