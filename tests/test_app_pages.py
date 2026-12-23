"""Smoke tests: every page renders with and without the recorded data, and the chat answers without a network
call when it can (missing options, no key). The live model call itself is covered in test_app_core.py."""
from pathlib import Path

import pytest

AppTest = pytest.importorskip("streamlit.testing.v1").AppTest
ROOT = Path(__file__).resolve().parents[1]
APP = str(ROOT / "app" / "streamlit_app.py")
HAVE_DATA = (ROOT / "data" / "answers.csv").exists()


@pytest.fixture
def env(monkeypatch, tmp_path):
    for k in ("HF_TOKEN", "GROQ_API_KEY", "ACCOUNTS", "CERTA_DATA_DIR", "CERTA_DEFAULT_PAGE"):
        monkeypatch.delenv(k, raising=False)
    monkeypatch.setenv("COUNTER_PATH", str(tmp_path / "count.json"))
    monkeypatch.setenv("EVENTS_PATH", str(tmp_path / "events.json"))
    return monkeypatch


def run(env, page):
    env.setenv("CERTA_DEFAULT_PAGE", page)
    at = AppTest.from_file(APP, default_timeout=90).run()
    assert not at.exception, [e.message for e in at.exception]
    return at


def text(at):
    return " ".join(m.value for m in at.markdown) + " " + " ".join(c.value for c in at.caption)


PAGES = ["home", "ask", "practise", "research"]


@pytest.mark.skipif(not HAVE_DATA, reason="needs data/answers.csv (git-ignored)")
@pytest.mark.parametrize("page", PAGES)
def test_pages_render_with_data(env, page):
    at = run(env, page)
    if page == "research":  # the replay explorer and its rule menu now live on the researchers' page
        assert at.selectbox[0].value == "S1_OssL"  # opens on the live rule, not the answer-everything vote
        assert "Same?" in text(at)
        at.selectbox[0].set_value("S4").run()
        at.segmented_control(key="lang").set_value("বাংলা").run()
        assert at.selectbox[0].value == "S4"  # the rule survives the language switch
        assert at.selectbox[0].format_func("S4") == "দশটি উত্তরের ভোট"
        assert "এক?" in text(at) and "৯.৮%" in text(at)  # Bangla header, Bangla digits, the above-target note


@pytest.mark.parametrize("page", PAGES)
def test_pages_render_without_data(env, tmp_path, page):
    env.setenv("CERTA_DATA_DIR", str(tmp_path))  # an empty folder: no answers.csv
    at = run(env, page)
    if page == "research":
        assert "not certified" in text(at) and "92.4%" in text(at)
        assert any("not included in this deployment" in i.value for i in at.info)


def test_home_shows_the_promise_from_the_results(env):
    at = run(env, "home")
    body = text(at)
    assert "4.8%" in body and "92.4%" in body and "501" in body  # S1_OssL at 10%, read from results
    assert "not medical advice" in body.lower()
    assert not at.selectbox  # no rule menu on the student pages


def test_home_in_bangla_uses_bangla_digits(env):
    env.setenv("CERTA_DEFAULT_PAGE", "home")
    at = AppTest.from_file(APP, default_timeout=90)
    at.session_state["_lang_next"] = "বাংলা"
    at.run()
    assert not at.exception and "৪.৮%" in text(at)


def test_chat_asks_for_options_and_needs_a_key(env, tmp_path):
    at = run(env, "ask")
    at.chat_input[0].set_value("just a question with no options").run()
    assert not at.exception and "four options" in text(at)
    at.chat_input[0].set_value("প্রশ্ন?\nক) এক\nখ) দুই\nগ) তিন\nঘ) চার").run()
    assert not at.exception
    assert any("Paste your own Groq key" in w.value for w in at.warning)
    assert not (tmp_path / "count.json").exists()  # nothing charged without a key


def test_example_button_fills_the_chat(env):
    at = run(env, "ask")
    next(b for b in at.button if b.label == "Try an example").click().run()
    assert not at.exception and "অগ্ন্যাশয়" in text(at)


def test_pending_language_is_applied_before_the_switch(env):
    # Sign-in and the profile store a saved language as pending; writing "lang" directly after the switch is drawn
    # raises in Streamlit. The app must move it into "lang" before drawing anything.
    env.setenv("CERTA_DEFAULT_PAGE", "how")
    at = AppTest.from_file(APP, default_timeout=90)
    at.session_state["_lang_next"] = "বাংলা"
    at.run()
    assert not at.exception, [e.message for e in at.exception]
    assert at.session_state["lang"] == "বাংলা"
    assert "_lang_next" not in at.session_state


def test_english_is_the_default_language(env):
    at = run(env, "how")
    assert at.segmented_control(key="lang").value == "English"


@pytest.mark.skipif(not HAVE_DATA, reason="needs data/answers.csv (git-ignored)")
def test_practise_round_flow(env):
    at = run(env, "practise")
    assert "1 / 10" in text(at)
    next(b for b in at.button if b.label == "A").click().run()
    assert not at.exception and "Correct answer" in text(at) and "You " in text(at)
    next(b for b in at.button if b.label == "Next card").click().run()
    assert "2 / 10" in text(at) and len(at.session_state["px_done"]) == 1
    deck, done = list(at.session_state["px_deck"]), list(at.session_state["px_done"])
    at.segmented_control(key="lang").set_value("বাংলা").run()  # switching language keeps the round
    assert not at.exception and "২ / ১০" in text(at)
    assert list(at.session_state["px_deck"]) == deck and list(at.session_state["px_done"]) == done


@pytest.mark.skipif(not HAVE_DATA, reason="needs data/answers.csv (git-ignored)")
def test_practise_ends_with_a_summary_and_a_new_round(env):
    at = run(env, "practise")
    for _ in range(10):
        next(b for b in at.button if b.label == "B").click().run()
        next(b for b in at.button if b.label == "Next card").click().run()
    assert not at.exception and "Round over" in text(at)
    old = list(at.session_state["px_deck"])
    next(b for b in at.button if b.label == "New round").click().run()
    assert "1 / 10" in text(at) and at.session_state["px_done"] == [] and list(at.session_state["px_deck"]) != old


def test_practise_without_question_text(env, tmp_path):
    env.setenv("CERTA_DATA_DIR", str(tmp_path))
    at = run(env, "practise")
    assert any("not included in this deployment" in i.value for i in at.info)
    assert not [b for b in at.button if b.label in ("A", "B", "C", "D")]


ITEM = {"question": "প্রশ্ন?", "A": "এক", "B": "দুই", "C": "তিন", "D": "চার"}


def ask_with_history(env, res):
    env.setenv("CERTA_DEFAULT_PAGE", "ask")
    at = AppTest.from_file(APP, default_timeout=90)
    at.session_state["chat"] = [{"role": "user", "text": "x", "item": ITEM},
                                {"role": "assistant", "kind": "answer", "item": ITEM, "res": res}]
    at.run()
    assert not at.exception, [e.message for e in at.exception]
    return " ".join(m.value for m in at.markdown)


def test_ask_has_no_warning_box_and_the_key_sits_in_settings(env):
    env.setenv("GROQ_API_KEY", "not-a-real-key")  # an owner key exists; nothing is sent on first render
    at = run(env, "ask")
    assert not at.warning
    assert "not medical advice" in text(at).lower()
    assert [i for i in at.text_input if i.label == "Groq API key or Hugging Face token"]


def test_ask_without_owner_key_shows_the_key_field_at_once(env):
    at = run(env, "ask")
    assert [i for i in at.text_input if i.label == "Groq API key or Hugging Face token"]
    assert "no model credits" in text(at)


def test_answer_split_shows_lanes_and_the_advice_line(env):
    body = ask_with_history(env, {"answered": False, "answer": None, "bn": ("A", None), "en": ("B", None),
                                  "en_item": ITEM})
    assert "cx-lanes split" in body and "Not medical advice" in body


def test_answer_agree_shows_the_option_text(env):
    body = ask_with_history(env, {"answered": True, "answer": "B", "bn": ("B", 90), "en": ("B", 80),
                                  "en_item": ITEM})
    assert "cx-lanes agree" in body and "দুই" in body


def test_used_up_free_questions_show_the_key_field_openly(env):
    env.setenv("GROQ_API_KEY", "not-a-real-key")
    env.setenv("CERTA_DEFAULT_PAGE", "ask")
    at = AppTest.from_file(APP, default_timeout=90)
    at.session_state["owner_used"] = 5  # this visit's free questions are used up
    at.run()
    assert not at.exception and "free questions are used up" in text(at)


def test_home_numbers_say_what_they_are_out_of_and_examples_are_illustrations(env):
    body = text(run(env, "home"))
    assert "of its answers were wrong" in body
    assert "Illustration" in body and "made up" in body
