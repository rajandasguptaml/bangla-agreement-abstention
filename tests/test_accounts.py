import json
import time

import pytest

import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "app"))
import accounts as A  # noqa: E402


def test_create_verify_and_no_plain_password(tmp_path):
    acc = A.Accounts(tmp_path / "a.json")
    u = acc.create("DrRahman", "correct horse", name="Ayesha Rahman", role="Doctor", specialty="Medicine")
    assert u["username"] == "drrahman" and "hash" not in u and "salt" not in u
    assert acc.verify("drrahman", "correct horse")["name"] == "Ayesha Rahman"
    assert acc.verify("drrahman", "wrong one!") is None
    raw = (tmp_path / "a.json").read_text(encoding="utf-8")
    assert "correct horse" not in raw


@pytest.mark.parametrize("name,pw,role", [("ab", "longenough", "Doctor"), ("good_name", "short", "Doctor"),
                                          ("good_name", "good_name", "Doctor"), ("good_name", "longenough", "Wizard")])
def test_bad_input_is_refused(tmp_path, name, pw, role):
    with pytest.raises(A.AccountError):
        A.Accounts(tmp_path / "a.json").create(name, pw, role=role)


def test_duplicate_and_lockout(tmp_path):
    acc = A.Accounts(tmp_path / "a.json")
    acc.create("nurse1", "password123", role="Nurse")
    with pytest.raises(A.AccountError):
        acc.create("Nurse1", "password456", role="Nurse")
    for _ in range(A.MAX_FAILURES):
        assert acc.verify("nurse1", "nope-nope") is None
    with pytest.raises(A.AccountError):
        acc.verify("nurse1", "password123")


def test_sessions_profile_password_and_delete(tmp_path):
    acc = A.Accounts(tmp_path / "a.json")
    acc.create("pharm", "password123", role="Pharmacist")
    tok = acc.new_session("pharm")
    assert acc.from_session(tok)["username"] == "pharm"
    assert tok not in (tmp_path / "a.json").read_text(encoding="utf-8")  # only the hash is stored
    assert acc.from_session(None) is None and acc.from_session(object()) is None
    assert acc.update("pharm", specialty="Oncology", prefs={"lang": "English"})["specialty"] == "Oncology"
    acc.change_password("pharm", "password123", "newpassword9")
    assert acc.from_session(tok) is None  # changing the password ends old sessions
    assert acc.verify("pharm", "newpassword9")
    tok2 = acc.new_session("pharm")
    acc.end_session(tok2)
    assert acc.from_session(tok2) is None
    acc.delete("pharm")
    assert acc.get("pharm") is None


def test_expired_session(tmp_path, monkeypatch):
    acc = A.Accounts(tmp_path / "a.json")
    acc.create("doc", "password123")
    tok = acc.new_session("doc")
    monkeypatch.setattr(time, "time", lambda: 10 ** 12)
    assert acc.from_session(tok) is None
