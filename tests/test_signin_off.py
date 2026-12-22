"""Sign-in is off unless ACCOUNTS=on: no sign-in button, no account text, no account file."""
import os
from pathlib import Path

import pytest

AppTest = pytest.importorskip("streamlit.testing.v1").AppTest
APP = str(Path(__file__).resolve().parents[1] / "app" / "streamlit_app.py")
DATA = Path(__file__).resolve().parents[1] / "data" / "answers.csv"


@pytest.mark.skipif(not DATA.exists(), reason="needs data/answers.csv (git-ignored)")
@pytest.mark.parametrize("value, shown", [(None, False), ("on", True)])
def test_signin_switch(tmp_path, monkeypatch, value, shown):
    for k in ("HF_TOKEN", "GROQ_API_KEY", "ACCOUNTS"):
        monkeypatch.delenv(k, raising=False)
    if value:
        monkeypatch.setenv("ACCOUNTS", value)
    acc = tmp_path / "accounts.json"
    monkeypatch.setenv("ACCOUNTS_PATH", str(acc))
    at = AppTest.from_file(APP, default_timeout=60).run()
    assert not at.exception
    assert ("Sign in" in [b.label for b in at.button]) is shown
    assert ("optional account" in " ".join(m.value for m in at.markdown)) is shown
    assert not acc.exists()
