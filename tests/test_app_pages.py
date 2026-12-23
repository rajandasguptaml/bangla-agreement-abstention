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


@pytest.mark.skipif(not HAVE_DATA, reason="needs data/answers.csv (git-ignored)")
@pytest.mark.parametrize("page", ["test", "ask", "how"])
def test_pages_render_with_data(env, page):
    at = run(env, page)
    if page == "test":
        assert at.selectbox[0].value == "S1_OssL"  # opens on the live rule, not the answer-everything vote
        assert "Same?" in text(at)
        at.selectbox[0].set_value("S4").run()
        at.segmented_control(key="lang").set_value("বাংলা").run()
        assert at.selectbox[0].value == "S4"  # the rule survives the language switch
        assert at.selectbox[0].format_func("S4") == "দশটি উত্তরের ভোট"
        assert "এক?" in text(at) and "৯.৮%" in text(at)  # Bangla header, Bangla digits, the above-target note


@pytest.mark.parametrize("page", ["test", "ask", "how"])
def test_pages_render_without_data(env, tmp_path, page):
    env.setenv("CERTA_DATA_DIR", str(tmp_path))  # an empty folder: no answers.csv
    at = run(env, page)
    if page == "test":
        assert any("not included in this deployment" in i.value for i in at.info)
    if page == "how":
        assert "not certified" in text(at) and "92.4%" in text(at)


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
