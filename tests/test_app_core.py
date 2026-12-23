import datetime as dt
import json
import sys
from pathlib import Path

import numpy as np
import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "code"))
from app import core as C  # noqa: E402
import analyze  # noqa: E402

HAVE_DATA = (ROOT / "data" / "answers.csv").exists()
needs_data = pytest.mark.skipif(not HAVE_DATA, reason="data/answers.csv not present (git-ignored)")


@pytest.fixture(scope="module")
def study():
    return C.load_study(ROOT)


# ---------- recorded questions ----------

@needs_data
def test_app_levels_equal_the_paper_results(study):
    stored = json.loads((ROOT / "results" / "certified_primary.json").read_text())["selectors"]
    for key in C.RULES:
        for a in C.ALPHAS:
            r = analyze.certify(study.sel[key], study.cal, study.test, a)
            s = stored[key][str(a)]
            assert (r["certified"], r["level"]) == (s["certified"], s["level"]), (key, a)
            assert r["test_coverage"] == pytest.approx(s["test_coverage"])
            assert study.rules[key][str(a)]["level"] == s["level"]


@needs_data
def test_agreement_rule_answers_exactly_when_bangla_and_english_match(study):
    for i in study.test[:200]:
        d = C.decide(study, "S1_OssL", 0.10, i)
        bn = study.w.iloc[i]["ans_openai/gpt-oss-120b_bn"]
        en = study.w.iloc[i]["ans_openai/gpt-oss-120b_en"]
        assert d["certified"]
        assert d["answered"] == (bn != "" and bn == en)
        if d["answered"]:
            assert d["answer"] == bn and d["correct"] == (bn == d["gold"])


@needs_data
def test_uncertified_rule_abstains_everywhere(study):
    assert not study.rules["S2"]["0.05"]["certified"]
    assert not any(C.decide(study, "S2", 0.05, i)["answered"] for i in study.test)


@needs_data
def test_test_half_coverage_matches_the_paper(study):
    stored = json.loads((ROOT / "results" / "certified_primary.json").read_text())["selectors"]
    got = np.mean([C.decide(study, "S4", 0.05, i)["answered"] for i in study.test])
    assert got == pytest.approx(stored["S4"]["0.05"]["test_coverage"])


@needs_data
def test_voters_lists_ten_answers(study):
    v = C.voters(study, int(study.test[0]))
    assert len(v) == 10 and {x["lang"] for x in v} == {"bn", "en"}


# ---------- live questions ----------

def test_prompts_are_the_calibration_study_prompts():
    calib = Path("D:/bangla-med-calibration/code/prompts")
    if not calib.exists():
        pytest.skip("calibration repository not present")
    for name in ("conf_bn_v1.json", "conf_en_v1.json"):
        assert (ROOT / "app" / "prompts" / name).read_bytes() == (calib / name).read_bytes()


@pytest.mark.parametrize("raw,expected", [
    ('{"answer": "B", "confidence": 80}', ("B", 80.0)),
    ('thinking... {"answer": "খ", "confidence": "৯০"}', ("B", 90.0)),
    ('{"answer": "E", "confidence": 80}', ("", 80.0)),
    ("no json here", ("", None)),
    ('{"answer": "A", "confidence": }', ("", None)),
    ('{"answer": "C", "confidence": 140}', ("C", None)),
])
def test_parse_reply(raw, expected):
    assert C.parse_reply(raw) == expected


ITEM = {"question": "প্রশ্ন", "A": "ক", "B": "খ", "C": "গ", "D": "ঘ"}
EN = {"question": "Question", "A": "a", "B": "b", "C": "c", "D": "d"}


def fake_chat(bn_reply, en_reply, translation=json.dumps(EN)):
    def chat(messages):
        text = messages[-1]["content"]
        if text.startswith(C.TRANSLATE_USER[:30]):
            return translation
        return bn_reply if "প্রশ্ন:" in text else en_reply
    return chat


def test_parse_translation_requires_all_fields():
    assert C.parse_translation("x " + json.dumps(EN) + " y") == EN
    assert C.parse_translation(json.dumps({"question": "q", "A": "a"})) is None
    assert C.parse_translation("not json") is None


def test_live_answers_on_agreement():
    r = C.ask_live(ITEM, fake_chat('{"answer": "C", "confidence": 70}', '{"answer": "C", "confidence": 90}'))
    assert r["answered"] and r["answer"] == "C" and r["en_item"] == EN
    assert r["bn"] == ("C", 70.0) and r["en"] == ("C", 90.0)


def test_live_abstains_on_disagreement_and_on_parse_failure():
    r = C.ask_live(ITEM, fake_chat('{"answer": "C", "confidence": 70}', '{"answer": "D", "confidence": 90}'))
    assert not r["answered"] and r["answer"] == ""
    r = C.ask_live(ITEM, fake_chat("garbage", "garbage"))
    assert not r["answered"]


def test_live_stops_on_a_bad_translation():
    with pytest.raises(C.TranslationError):
        C.ask_live(ITEM, fake_chat('{"answer": "C"}', '{"answer": "C"}', translation="sorry"))


def test_groq_chat_sends_the_study_settings():
    seen = {}

    class Resp:
        status_code = 200

        def raise_for_status(self):
            pass

        def json(self):
            return {"choices": [{"message": {"content": "ok"}}]}

    def post(url, headers, json, timeout):
        seen.update(url=url, body=json, auth=headers["Authorization"])
        return Resp()

    chat = C.groq_chat("secret", post=post)
    assert chat([{"role": "user", "content": "hi"}]) == "ok"
    assert seen["url"].endswith("/chat/completions")
    assert seen["body"]["model"] == "openai/gpt-oss-120b"
    assert (seen["body"]["temperature"], seen["body"]["seed"], seen["body"]["max_tokens"]) == (0.0, 0, 4096)


def test_daily_counter(tmp_path):
    day = [dt.date(2026, 12, 21)]
    c = C.DailyCounter(tmp_path / "count.json", limit=2, today=lambda: day[0])
    assert c.remaining() == 2
    c.charge()
    c.charge()
    assert c.remaining() == 0
    with pytest.raises(C.LimitReached):
        c.charge()
    day[0] = dt.date(2026, 12, 22)
    assert c.remaining() == 2


def test_groq_chat_reports_a_used_up_quota():
    class Resp:
        status_code = 429

        def raise_for_status(self):
            raise AssertionError("should not be reached")

    chat = C.groq_chat("secret", post=lambda url, headers, json, timeout: Resp())
    with pytest.raises(C.QuotaExceeded):
        chat([{"role": "user", "content": "hi"}])


# ---------- bring your own key ----------

def recording_chat(seen):
    def make(key, backend):
        seen.append((key, backend))
        return fake_chat('{"answer": "B", "confidence": 60}', '{"answer": "B", "confidence": 80}')
    return make


def test_visitor_key_is_used_and_not_charged(tmp_path):
    cnt, seen = C.DailyCounter(tmp_path / "c.json", limit=1), []
    r = C.live_session(ITEM, "  visitor-key ", "owner-key", cnt, make_chat=recording_chat(seen))
    assert seen == [("visitor-key", "groq")] and r["answered"] and r["own_key"]
    assert cnt.remaining() == 1 and not (tmp_path / "c.json").exists()


def test_owner_key_is_charged_and_capped(tmp_path):
    cnt, seen = C.DailyCounter(tmp_path / "c.json", limit=1), []
    r = C.live_session(ITEM, "", "owner-key", cnt, make_chat=recording_chat(seen))
    assert seen == [("owner-key", "hf")] and not r["own_key"] and cnt.remaining() == 0
    assert "owner-key" not in (tmp_path / "c.json").read_text()
    with pytest.raises(C.LimitReached):
        C.live_session(ITEM, None, "owner-key", cnt, make_chat=recording_chat(seen))
    # the cap does not apply to a visitor's own key
    assert C.live_session(ITEM, "visitor-key", "owner-key", cnt, make_chat=recording_chat(seen))["answered"]


def test_no_key_at_all(tmp_path):
    with pytest.raises(C.NoKey):
        C.live_session(ITEM, " ", "", C.DailyCounter(tmp_path / "c.json", limit=5))


def test_owner_keys_try_groq_first_then_hugging_face():
    assert C.owners_from_env({"HF_TOKEN": "h", "GROQ_API_KEY": "g"}) == [("g", "groq"), ("h", "hf")]
    assert C.owners_from_env({"GROQ_API_KEY": "g"}) == [("g", "groq")]
    assert C.owners_from_env({"HF_TOKEN": "h"}) == [("h", "hf")]
    assert C.owners_from_env({}) == []
    assert C.owners_from_env({"HF_TOKEN": "h", "GROQ_API_KEY": "g", "PROVIDER_ORDER": " hf , groq,hf"}) == \
        [("h", "hf"), ("g", "groq")]


def quota_on(dead):
    """make_chat whose backends in `dead` report their quota used up; records every (key, backend) asked."""
    seen = []

    def make(key, backend):
        seen.append((key, backend))
        if backend in dead:
            def chat(msgs):
                raise C.QuotaExceeded("used up")
            return chat
        return fake_chat('{"answer": "B", "confidence": 60}', '{"answer": "B", "confidence": 80}')
    return make, seen


def test_groq_quota_used_up_falls_back_to_hugging_face(tmp_path):
    cnt = C.DailyCounter(tmp_path / "c.json", limit=5)
    make, seen = quota_on({"groq"})
    r = C.live_session(ITEM, "", [("g", "groq"), ("h", "hf")], cnt, make_chat=make)
    assert seen == [("g", "groq"), ("h", "hf")] and r["answered"] and r["backend"] == "hf"
    assert cnt.remaining() == 4  # one question, charged once


def test_both_providers_used_up_is_reported_and_given_back(tmp_path):
    cnt = C.DailyCounter(tmp_path / "c.json", limit=5)
    make, seen = quota_on({"groq", "hf"})
    with pytest.raises(C.QuotaExceeded):
        C.live_session(ITEM, "", [("g", "groq"), ("h", "hf")], cnt, make_chat=make)
    assert len(seen) == 2 and cnt.remaining() == 5


def test_other_errors_do_not_fall_back(tmp_path):
    cnt, seen = C.DailyCounter(tmp_path / "c.json", limit=5), []

    def make(key, backend):
        seen.append(backend)

        def chat(msgs):
            raise ConnectionError("down")
        return chat
    with pytest.raises(ConnectionError):
        C.live_session(ITEM, "", [("g", "groq"), ("h", "hf")], cnt, make_chat=make)
    assert seen == ["groq"] and cnt.remaining() == 5


def test_visitor_hugging_face_token_goes_through_hugging_face(tmp_path):
    cnt, seen = C.DailyCounter(tmp_path / "c.json", limit=1), []
    r = C.live_session(ITEM, " hf_abc ", [("g", "groq")], cnt, make_chat=recording_chat(seen))
    assert seen == [("hf_abc", "hf")] and r["own_key"] and cnt.remaining() == 1


def test_hugging_face_backend_routes_to_gpt_oss_120b_on_groq():
    seen = {}

    class Resp:
        status_code = 200

        def raise_for_status(self):
            pass

        def json(self):
            return {"choices": [{"message": {"content": "ok"}}]}

    def post(url, headers, json, timeout):
        seen.update(url=url, model=json["model"])
        return Resp()

    C.chat_client("tok", "hf", post=post)([{"role": "user", "content": "hi"}])
    assert seen == {"url": "https://router.huggingface.co/v1/chat/completions", "model": "openai/gpt-oss-120b:groq"}


@pytest.mark.parametrize("status", [402, 429])
def test_used_up_credits_are_reported(status):
    class Resp:
        status_code = status

    with pytest.raises(C.QuotaExceeded):
        C.chat_client("tok", "hf", post=lambda url, headers, json, timeout: Resp())([{"role": "user", "content": "x"}])


# ---------- UI/UX pass (D8) ----------

def test_results_load_without_data_files(tmp_path):
    res = C.load_results(ROOT)
    assert C.n_test(res) == 501 and set(C.RULES) <= set(res["selectors"])
    with pytest.raises(FileNotFoundError):
        C.load_study(ROOT, data_dir=tmp_path)


def test_uses_marks_the_answers_each_rule_reads():
    assert C.uses("S4", "Gemma 3 12B", "en") and C.uses("S2", "Qwen 3.8 27B", "bn")
    assert not C.uses("S2", "Qwen 3.8 27B", "en") and not C.uses("S3", "gpt-oss-120b", "bn")
    assert C.uses("S1_OssL", "gpt-oss-120b", "en") and not C.uses("S1_OssL", "Llama 3.1 8B", "bn")
    assert C.uses("C_OssL", "gpt-oss-120b", "bn") and not C.uses("C_OssL", "gpt-oss-120b", "en")


def test_steps_are_reported_in_order():
    seen = []
    C.ask_live(ITEM, fake_chat('{"answer": "C"}', '{"answer": "C"}'), on_step=seen.append)
    assert seen == [0, 1, 2]


def test_failed_owner_question_is_given_back(tmp_path):
    cnt = C.DailyCounter(tmp_path / "c.json", limit=2)

    def broken(key, backend):
        def chat(msgs):
            raise ConnectionError("down")
        return chat
    with pytest.raises(ConnectionError):
        C.live_session(ITEM, "", "owner-key", cnt, make_chat=broken)
    assert cnt.remaining() == 2


def test_too_long_input_is_refused_before_any_call(tmp_path):
    calls = []
    item = {**ITEM, "question": "x" * (C.MAX_QUESTION_CHARS + 1)}
    with pytest.raises(C.InputTooLong):
        C.live_session(item, "", "owner-key", C.DailyCounter(tmp_path / "c.json", limit=2),
                       make_chat=lambda k, b: calls.append(k))
    assert calls == [] and not (tmp_path / "c.json").exists()


@pytest.mark.parametrize("text, expected", [
    ("প্রশ্ন?\nক) এক\nখ) দুই\nগ) তিন\nঘ) চার", {"question": "প্রশ্ন?", "A": "এক", "B": "দুই", "C": "তিন", "D": "চার"}),
    ("Which? A. one B. two (C) three D) four", {"question": "Which?", "A": "one", "B": "two", "C": "three", "D": "four"}),
    ("প্রশ্ন (ক) সহ? ক। এক খ। দুই গ। তিন ঘ। চার", {"question": "প্রশ্ন (ক) সহ?", "A": "এক", "B": "দুই", "C": "তিন", "D": "চার"}),
    ("no options here", None),
    ("Q? A) one B) two C) three", None),
    ("A) one B) two C) three D) four", None),  # no question text
])
def test_parse_pasted(text, expected):
    assert C.parse_pasted(text) == expected


def test_bn_digits():
    assert C.bn_digits("92.4% of 501") == "৯২.৪% of ৫০১"


def test_event_log_counts_without_text(tmp_path):
    log = C.EventLog(tmp_path / "e.json", today=lambda: dt.date(2026, 12, 22))
    log.add("asked")
    log.add("asked")
    log.add("error_Timeout")
    assert log.read() == {"2026-12-22": {"asked": 2, "error_Timeout": 1}}
