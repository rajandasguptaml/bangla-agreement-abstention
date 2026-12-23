"""Logic of the agreement abstention app. No Streamlit and no network here, so all of it is tested.

Recorded questions (tab 1): the selectors of code/analyze.py on data/answers.csv, the primary split of the
paper (seed 20261221, 500 calibration / 501 test questions), and the certified levels read from
results/certified_primary.json. Nothing the paper reports is recomputed differently here; a test checks that
the levels and test coverage agree with the stored results.

Live questions (tab 2): gpt-oss-120b on Groq translates a Bangla multiple-choice question to English, then
answers both versions with the calibration study's prompts (conf_bn_v1, conf_en_v1) and settings
(temperature 0, seed 0, 4,096 tokens). It answers when the two letters match (rule S1 for gpt-oss-120b,
certified at a 10% target on the test set) and abstains otherwise. Live questions and the translation step are
outside the guarantee.
"""
import datetime as dt
import json
import re
import sys
import threading
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "code"))
import agreement as A  # noqa: E402
import analyze  # noqa: E402

ALPHAS = analyze.ALPHAS
MODEL = "openai/gpt-oss-120b"
BASE_URL = "https://api.groq.com/openai/v1"
SETTINGS = {"temperature": 0.0, "seed": 0, "max_tokens": 4096}
LIVE_RULE, LIVE_ALPHA = "S1_OssL", 0.10

RULES = {
    "S4": ("Vote of all ten answers", "দশটি উত্তরের ভোট"),
    "S2": ("Vote of the five Bangla answers", "পাঁচটি বাংলা উত্তরের ভোট"),
    "S3": ("Vote of the five English answers", "পাঁচটি ইংরেজি উত্তরের ভোট"),
    "S1_OssL": ("gpt-oss-120b: Bangla and English answers agree", "gpt-oss-120b: বাংলা ও ইংরেজি উত্তর এক"),
    "C_OssL": ("gpt-oss-120b: confidence in Bangla", "gpt-oss-120b: বাংলায় আত্মবিশ্বাস"),
}
MODEL_NAMES = {"openai/gpt-oss-120b": "gpt-oss-120b", "qwen3.8:27b": "Qwen 3.8 27B", "gpt-oss:20b": "gpt-oss-20b",
               "gemma3:12b": "Gemma 3 12B", "llama3.1:8b": "Llama 3.1 8B"}


# ---------- recorded questions ----------

@dataclass
class Study:
    w: pd.DataFrame
    sel: dict
    cal: np.ndarray
    test: np.ndarray
    rules: dict
    questions: dict  # id -> {"bn": {...}, "en": {...}}; empty when data/questions.json is absent


def load_results(root=ROOT):
    """results/certified_primary.json: needs no data files, so it is there in every deployment."""
    return json.loads((Path(root) / "results" / "certified_primary.json").read_text())


def n_test(results):
    return int(results["n_questions"]) - int(results["n_calibration"])


def load_study(root=ROOT, data_dir=None):
    """Raises FileNotFoundError when data/answers.csv is absent (a deployment before the licence check)."""
    root = Path(root)
    data = Path(data_dir) if data_dir else root / "data"
    df = pd.read_csv(data / "answers.csv", keep_default_na=False, dtype={"answer": str})
    w = A.wide(df)
    sel = analyze.build_selectors(w)
    cal, test = analyze.split(len(w), np.random.default_rng(analyze.PRIMARY_SEED))
    rules = load_results(root)["selectors"]
    qf = data / "questions.json"
    questions = json.loads(qf.read_text(encoding="utf-8")) if qf.exists() else {}
    return Study(w, sel, cal, test, {k: rules[k] for k in RULES}, questions)


def rule_level(study, key, alpha):
    r = study.rules[key][str(alpha)]
    return r["certified"], r["level"]


def decide(study, key, alpha, i):
    """Decision of rule `key` at target `alpha` on question index i (row of study.w)."""
    s = study.sel[key]
    certified, level = rule_level(study, key, alpha)
    gold = study.w["gold"].iloc[i]
    score = None if s["kind"] == "fixed" else float(s["score"][i])
    if not certified:
        answered = False
    elif s["kind"] == "fixed":
        answered = bool(s["answered"][i])
    else:
        answered = bool(s["score"][i] >= level)
    answer = str(s["answer"][i]) if answered else ""
    return {"certified": certified, "level": level, "answered": answered, "answer": answer, "gold": gold,
            "correct": answered and answer == gold, "score": score}


# Which recorded answers each rule looks at: (model display name or None for all, languages).
USES = {"S4": (None, ("bn", "en")), "S2": (None, ("bn",)), "S3": (None, ("en",)),
        "S1_OssL": ("gpt-oss-120b", ("bn", "en")), "C_OssL": ("gpt-oss-120b", ("bn",))}


def uses(key, model, lang):
    m, langs = USES[key]
    return (m is None or m == model) and lang in langs


def voters(study, i):
    row = study.w.iloc[i]
    out = []
    for lang in ("bn", "en"):
        for m in analyze.MODELS:
            conf = row[f"conf_{m}_{lang}"]
            out.append({"model": MODEL_NAMES[m], "lang": lang, "answer": row[f"ans_{m}_{lang}"],
                        "conf": None if pd.isna(conf) else float(conf)})
    return out


# ---------- live questions ----------

PROMPTS = {lg: json.loads((Path(__file__).parent / "prompts" / f"conf_{lg}_v1.json").read_text(encoding="utf-8"))
           for lg in ("bn", "en")}
LETTERS = "ABCD"
BN_LETTERS = {"ক": "A", "খ": "B", "গ": "C", "ঘ": "D"}
BN_DIGITS = str.maketrans("০১২৩৪৫৬৭৮৯", "0123456789")
FIELDS = ("question", "A", "B", "C", "D")
TRANSLATE_SYSTEM = "You are a careful medical translator."
TRANSLATE_USER = ("Translate this Bangla multiple-choice medical question and its four options into English. "
                  "Keep every number, unit, drug name and medical term exact. Do not answer the question.\n\n"
                  "{payload}\n\nWrite only a JSON object with the keys \"question\", \"A\", \"B\", \"C\", \"D\" "
                  "and the English text as values, and nothing else.")


class TranslationError(RuntimeError):
    pass


class LimitReached(RuntimeError):
    pass


class QuotaExceeded(RuntimeError):
    """The provider refused with HTTP 429 (Groq's free tier allows 100 gpt-oss-120b requests a day per key)."""


def messages(prompt, item):
    fields = {k: str(item[k]).strip() for k in FIELDS}
    return [{"role": "system", "content": prompt["system"]},
            {"role": "user", "content": prompt["user"].format(**fields)}]


def parse_reply(raw):
    """(letter or "", confidence or None): the calibration study's JSON parser (run_model.parse)."""
    m = re.search(r"\{.*?\}", raw or "", flags=re.S)
    if not m:
        return "", None
    try:
        obj = json.loads(m.group(0))
    except json.JSONDecodeError:
        return "", None
    ans = str(obj.get("answer", "")).strip().upper()
    ans = BN_LETTERS.get(ans, ans)
    try:
        conf = float(str(obj.get("confidence")).translate(BN_DIGITS).rstrip("%"))
    except (TypeError, ValueError):
        conf = None
    if conf is not None and not 0 <= conf <= 100:
        conf = None
    return (ans if len(ans) == 1 and ans in LETTERS else ""), conf


def parse_translation(raw):
    m = re.search(r"\{.*\}", raw or "", flags=re.S)
    if not m:
        return None
    try:
        obj = json.loads(m.group(0))
    except json.JSONDecodeError:
        return None
    if not isinstance(obj, dict) or not all(isinstance(obj.get(k), str) and obj[k].strip() for k in FIELDS):
        return None
    return {k: obj[k].strip() for k in FIELDS}


MAX_QUESTION_CHARS, MAX_OPTION_CHARS = 1500, 300


class InputTooLong(ValueError):
    pass


def check_item(item):
    if len(item["question"]) > MAX_QUESTION_CHARS or any(len(item[k]) > MAX_OPTION_CHARS for k in LETTERS):
        raise InputTooLong(f"question over {MAX_QUESTION_CHARS} or an option over {MAX_OPTION_CHARS} characters")


def ask_live(item_bn, chat, on_step=None):
    """chat(messages) -> reply text. Returns the translation, both answers and the decision.
    on_step(i) is called before call i (0 translation, 1 Bangla answer, 2 English answer)."""
    step = on_step or (lambda i: None)
    check_item(item_bn)
    step(0)
    payload = json.dumps({k: str(item_bn[k]).strip() for k in FIELDS}, ensure_ascii=False, indent=1)
    raw = chat([{"role": "system", "content": TRANSLATE_SYSTEM},
                {"role": "user", "content": TRANSLATE_USER.format(payload=payload)}])
    en_item = parse_translation(raw)
    if en_item is None:
        raise TranslationError("the translation reply was not a JSON object with all five fields")
    step(1)
    bn = parse_reply(chat(messages(PROMPTS["bn"], item_bn)))
    step(2)
    en = parse_reply(chat(messages(PROMPTS["en"], en_item)))
    answered = bn[0] != "" and bn[0] == en[0]  # two parse failures never agree
    return {"en_item": en_item, "bn": bn, "en": en, "answered": answered, "answer": bn[0] if answered else ""}


# Two ways to reach the same model, gpt-oss-120b served by Groq. "groq": Groq directly (free tier: 100 requests a
# day per key). "hf": Hugging Face Inference Providers routed to Groq, paid from Hugging Face credits. The owner can
# set both; the app tries them in PROVIDER_ORDER (default Groq first, then Hugging Face when Groq's quota is used up).
BACKENDS = {"groq": (BASE_URL, MODEL), "hf": ("https://router.huggingface.co/v1", MODEL + ":groq")}
ENV_KEYS = {"groq": "GROQ_API_KEY", "hf": "HF_TOKEN"}


def chat_client(key, backend="groq", post=None, timeout=90):
    if post is None:
        import requests
        post = requests.post
    url, model = BACKENDS[backend]

    def chat(msgs):
        r = post(url + "/chat/completions", headers={"Authorization": f"Bearer {key}"},
                 json={"model": model, "messages": msgs, **SETTINGS}, timeout=timeout)
        if r.status_code in (402, 429):  # 402: Hugging Face credits used up; 429: request quota used up
            raise QuotaExceeded("the model provider's quota is used up")
        r.raise_for_status()
        return r.json()["choices"][0]["message"].get("content") or ""
    return chat


def groq_chat(key, post=None, timeout=90):
    return chat_client(key, "groq", post, timeout)


class NoKey(RuntimeError):
    pass


def owners_from_env(env):
    """The app owner's keys as [(key, backend), ...] in the order to try them: PROVIDER_ORDER (comma-separated,
    default "groq,hf"), keeping only the providers whose key is set (GROQ_API_KEY, HF_TOKEN)."""
    order = [b.strip().lower() for b in (env.get("PROVIDER_ORDER") or "groq,hf").split(",")]
    out = []
    for b in order:
        if b in ENV_KEYS and b not in [x[1] for x in out] and env.get(ENV_KEYS[b]):
            out.append((env[ENV_KEYS[b]], b))
    return out


def visitor_backend(key):
    """A visitor may paste a Hugging Face token (starts with hf_) or a Groq key; anything else is tried on Groq."""
    return "hf" if key.startswith("hf_") else "groq"


def live_session(item_bn, visitor_key, owners, counter, make_chat=chat_client, owner_backend="hf", on_step=None):
    """Ask with the visitor's own key if given (Groq key or Hugging Face token; not counted against the daily cap),
    otherwise with the owner's keys (counted once; given back if the question fails). The owner's providers are
    tried in order and the next one is used when one reports its quota used up. A key is only passed to the model
    call; it is never stored or returned. owners: [(key, backend), ...], or a single key string for owner_backend."""
    visitor_key = (visitor_key or "").strip()
    if isinstance(owners, str) or owners is None:
        owners = [(owners, owner_backend)] if owners else []
    check_item(item_bn)
    if visitor_key:
        res = ask_live(item_bn, make_chat(visitor_key, visitor_backend(visitor_key)), on_step)
        return {**res, "own_key": True}
    if not owners:
        raise NoKey("no key: paste your own Groq key or Hugging Face token")
    counter.charge()
    try:
        for i, (key, backend) in enumerate(owners):
            try:
                res = ask_live(item_bn, make_chat(key, backend), on_step)
            except QuotaExceeded:
                if i == len(owners) - 1:
                    raise
                continue
            return {**res, "own_key": False, "backend": backend}
    except Exception:
        counter.refund()
        raise


class DailyCounter:
    """Live questions per UTC day, kept in a small JSON file so restarts of the app do not reset it."""

    def __init__(self, path, limit, today=None):
        self.path, self.limit = Path(path), int(limit)
        self.today = today or (lambda: dt.datetime.now(dt.timezone.utc).date())
        self.lock = threading.Lock()

    def _count(self):
        try:
            d = json.loads(self.path.read_text())
        except (OSError, ValueError):
            return 0
        return d.get("count", 0) if d.get("date") == self.today().isoformat() else 0

    def remaining(self):
        return max(0, self.limit - self._count())

    def charge(self):
        with self.lock:
            n = self._count()
            if n >= self.limit:
                raise LimitReached(f"daily limit of {self.limit} live questions reached")
            self.path.parent.mkdir(parents=True, exist_ok=True)
            self.path.write_text(json.dumps({"date": self.today().isoformat(), "count": n + 1}))

    def refund(self):
        """Give one question back (the question failed before an answer)."""
        with self.lock:
            n = self._count()
            if n > 0:
                self.path.write_text(json.dumps({"date": self.today().isoformat(), "count": n - 1}))


class EventLog:
    """Counts per UTC day of what happened (asked, answered, held back, error types). Never the question
    text or a key. Keeps the last 60 days."""

    def __init__(self, path, today=None):
        self.path = Path(path)
        self.today = today or (lambda: dt.datetime.now(dt.timezone.utc).date())
        self.lock = threading.Lock()

    def read(self):
        try:
            return json.loads(self.path.read_text())
        except (OSError, ValueError):
            return {}

    def add(self, name):
        with self.lock:
            d = self.read()
            day = d.setdefault(self.today().isoformat(), {})
            day[name] = day.get(name, 0) + 1
            d = dict(sorted(d.items())[-60:])
            self.path.parent.mkdir(parents=True, exist_ok=True)
            self.path.write_text(json.dumps(d, sort_keys=True))


# ---------- input helpers ----------

_MARK = re.compile(r"(?:(?<=\s)|^)[(\[]?([কখগঘA-Da-d])\s*[).\]:।]\s*")
_ORDER = {"ক": "A", "খ": "B", "গ": "C", "ঘ": "D"}


def parse_pasted(text):
    """Split a pasted question with options marked A) B) C) D) or ক) খ) গ) ঘ) (also A. / (A) / ক।) into the
    five fields. Returns None unless all four options are found, in order, with text after each."""
    text = (text or "").strip()
    marks = [(m.start(), m.end(), _ORDER.get(m.group(1), m.group(1).upper())) for m in _MARK.finditer(text)]
    for i in range(len(marks) - 1, -1, -1):  # latest A that has B, C, D after it, in order
        if marks[i][2] != "A":
            continue
        seq, want = [marks[i]], "BCD"
        for mk in marks[i + 1:]:
            if want and mk[2] == want[0]:
                seq.append(mk)
                want = want[1:]
        if want:
            continue
        question = text[:seq[0][0]].strip()
        bounds = [m[1] for m in seq]
        ends = [m[0] for m in seq[1:]] + [len(text)]
        opts = {k: text[b:e].strip() for k, b, e in zip(LETTERS, bounds, ends)}
        if question and all(opts.values()):
            return {"question": question, **opts}
    return None


BN_DIGITS_OUT = str.maketrans("0123456789", "০১২৩৪৫৬৭৮৯")


def bn_digits(text):
    """Latin digits to Bangla digits (for numbers shown in the Bangla interface)."""
    return str(text).translate(BN_DIGITS_OUT)
