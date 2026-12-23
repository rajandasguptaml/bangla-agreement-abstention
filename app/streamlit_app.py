"""CERTA (Certified Error-Rate via Translation Agreement): a Bangla medical MCQ helper that answers only when its
Bangla and English answers agree. Students first, the evidence one click away.

Pages (top navigation; on phones also a row of links under the title): Home (the idea in one screen, with two
example answer lanes that merge or split), Ask (a chat: one message holds the question and its four options),
Practise (a 10-card game over the held-out test questions, with CERTA's recorded decisions), For researchers (the
three steps, the guarantee, every rule's results and a replay of every test question), and Account when sign-in is
on. Each page has one toolbar row (title, language, a ? guide, day/night). Motion is CSS only (app/visuals.py,
ui.css) and off for devices that ask for reduced motion. Sign-in (app/accounts.py) is off unless ACCOUNTS=on; questions and API keys are never stored.
Run (Streamlit 1.68): streamlit run app/streamlit_app.py
Environment: GROQ_API_KEY and/or HF_TOKEN (the owner's keys for gpt-oss-120b on Groq, directly or through Hugging
Face credits; tried in PROVIDER_ORDER, default "groq,hf", the next one when one's quota is used up); visitors can
paste their own Groq key or Hugging Face token instead (not counted, never stored). DAILY_LIMIT (live
questions per UTC day on the owner's credits, default 30), PER_VISITOR_LIMIT (per browser session, default 5),
COUNTER_PATH and EVENTS_PATH (day's count and daily event counts; default in the system temp folder, put them on
persistent storage such as /data on a Space to survive restarts), CERTA_DATA_DIR (folder with answers.csv and
questions.json; default data/; without answers.csv Practise and the researchers' replay explain that the recorded
questions are not included), ACCOUNTS (on to show sign-in and the Account page; default off), ACCOUNTS_PATH (account file,
used only when ACCOUNTS=on).
"""
import html
import os
import random
import sys
import tempfile
from pathlib import Path

import requests
import streamlit as st

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
sys.path.insert(0, str(Path(__file__).resolve().parent))
from app import core as C  # noqa: E402
from app import practise as P  # noqa: E402
from app import visuals as V  # noqa: E402
import shell as SH  # noqa: E402

APP_NAME = "CERTA"  # Certified Error-Rate via Translation Agreement
ACCOUNTS_ON = os.environ.get("ACCOUNTS", "off").strip().lower() in ("on", "1", "true", "yes")
PER_VISITOR = int(os.environ.get("PER_VISITOR_LIMIT", "5"))
HERE = Path(__file__).resolve().parent
LANGS = ["English", "বাংলা"]
DEFAULT_LANG = "English"  # every visitor starts in English; the switch in the toolbar turns the page to Bangla
SH.apply_pending_lang()  # a language saved at sign-in or on the profile, applied before the switch is drawn
st.set_page_config(page_title=APP_NAME, page_icon=str(HERE / "brand" / "icon_light.svg"), layout="wide",
                   initial_sidebar_state="collapsed")
SH.css(HERE / "ui.css")
BN = st.session_state.get("lang", DEFAULT_LANG) == "বাংলা"
esc = html.escape
SH._script(f"document.documentElement.lang='{'bn' if BN else 'en'}'")  # screen readers, hyphenation, fonts


def t(en, bn):
    return bn if BN else en


def num(x):
    """A number as shown in the current language (Bangla digits in the Bangla interface)."""
    return C.bn_digits(x) if BN else str(x)


def pct(x):
    return num(f"{x:.1%}")


@st.cache_resource
def study(data_dir):
    return C.load_study(data_dir=data_dir)


@st.cache_resource
def counter():
    path = os.environ.get("COUNTER_PATH") or str(Path(tempfile.gettempdir()) / "agreement_app_count.json")
    return C.DailyCounter(path, int(os.environ.get("DAILY_LIMIT", "30")))


@st.cache_resource
def events():
    return C.EventLog(os.environ.get("EVENTS_PATH") or str(Path(tempfile.gettempdir()) / "certa_events.json"))


RES = C.load_results()
RULES_RES = {k: RES["selectors"][k] for k in C.RULES}
N_TEST, N_CAL, N_ALL = C.n_test(RES), int(RES["n_calibration"]), int(RES["n_questions"])
try:
    S = study(os.environ.get("CERTA_DATA_DIR") or None)
except FileNotFoundError:  # a deployment without the recorded answers (licence check pending)
    S = None
BRAND = SH.Brand(APP_NAME, t("Answers only when Bangla and English agree", "বাংলা ও ইংরেজি মিললেই উত্তর"),
                 cookie=APP_NAME.lower() + "_session",
                 accounts_path=Path(os.environ.get("ACCOUNTS_PATH") or Path.home() / f".{APP_NAME.lower()}" / "accounts.json"),
                 page_paths=["", "ask", "practise", "research"] + (["account"] if ACCOUNTS_ON else []), t=t,
                 accounts_on=ACCOUNTS_ON)
PAGES = {}
GUARANTEE = ("With probability at least 90% over the choice of the 500 calibration questions, the error rate among "
             "the questions a rule answers is at most the chosen target.",
             "৫০০টি ক্যালিব্রেশন প্রশ্ন বাছাইয়ের ওপর অন্তত ৯০% সম্ভাবনায়, একটি নিয়ম যেসব প্রশ্নের উত্তর দেয় তাদের "
             "ভুলের হার নির্বাচিত লক্ষ্যের বেশি নয়।")
LIVE_NOTE = ("The guarantee does not cover this page. It was shown for exam questions like the test set, whose English "
             "versions were written by people; here the English version is a machine translation of your question.",
             "এই পাতায় নিশ্চয়তা প্রযোজ্য নয়। নিশ্চয়তা দেখানো হয়েছে পরীক্ষার প্রশ্নের মতো প্রশ্নের জন্য, যাদের ইংরেজি "
             "সংস্করণ মানুষের লেখা; এখানে ইংরেজি সংস্করণটি আপনার প্রশ্নের যন্ত্র-অনুবাদ।")
PRIVACY = ("A question you ask is sent to the model service to get the answers and is not saved by this app. A key "
           "you paste (Groq or Hugging Face) is used only for that call. The app keeps only daily counts (questions asked, answered, "
           "held back, errors), never the question or the key.",
           "আপনার প্রশ্ন উত্তরের জন্য মডেল পরিষেবায় পাঠানো হয় এবং এই অ্যাপ তা সংরক্ষণ করে না। আপনার দেওয়া কী "
           "(Groq বা Hugging Face) শুধু সেই কলেই ব্যবহার হয়। অ্যাপ শুধু দৈনিক গণনা রাখে (কতগুলো প্রশ্ন, উত্তর, বিরতি, ত্রুটি), প্রশ্ন বা কী নয়।")
ACCOUNT_NOTE = ("An optional account keeps only your username, name, role and language, with the password hashed.",
                "ঐচ্ছিক অ্যাকাউন্টে শুধু ইউজারনেম, নাম, ভূমিকা ও ভাষা থাকে; পাসওয়ার্ড হ্যাশ করে রাখা হয়।")
# Written for this demo (not from the dataset): insulin is made in the pancreas (B).
EXAMPLE = "মানবদেহে ইনসুলিন হরমোন কোন অঙ্গ থেকে নিঃসৃত হয়?\nক) যকৃৎ\nখ) অগ্ন্যাশয়\nগ) বৃক্ক\nঘ) প্লীহা"


def lang_switch():
    st.segmented_control("Language / ভাষা", LANGS, default=DEFAULT_LANG, required=True, key="lang",
                         persist_state="session", label_visibility="collapsed")


def header(title, subtitle="", guide=None, links=None):
    SH.header(BRAND, title, subtitle, account_page=PAGES.get("account"), extra=lang_switch, guide=guide, links=links)
    with st.container(key="mnav", horizontal=True, gap="small"):  # shown on phones only (ui.css)
        for p in PAGES.values():
            st.page_link(p)


def stats(*pairs):
    """Small figures in one row: pairs of (value, label)."""
    st.markdown('<div class="kv-row">' + "".join(f'<span class="kv"><b>{esc(v)}</b>{esc(k)}</span>' for v, k in pairs)
                + "</div>", unsafe_allow_html=True)


def rule_sentence(key, certified, level):
    if not certified:
        return t("No threshold could be certified at this target, so the rule abstains on every question.",
                 "এই লক্ষ্যে কোনো সীমা প্রত্যয়িত হয়নি, তাই নিয়মটি সব প্রশ্নে বিরত থাকে।")
    if key == "S1_OssL":
        return t("Answer when gpt-oss-120b gives the same letter in Bangla and in English.",
                 "gpt-oss-120b বাংলা ও ইংরেজিতে একই অক্ষর দিলে উত্তর দাও।")
    if key == "C_OssL":
        return t(f"Answer when gpt-oss-120b's stated confidence in Bangla is at least {level:g}.",
                 f"বাংলায় gpt-oss-120b-এর জানানো আত্মবিশ্বাস অন্তত {num(f'{level:g}')} হলে উত্তর দাও।")
    n = {"S4": 10, "S2": 5, "S3": 5}[key]
    if level <= 1:
        return t(f"Answer every question with the most common of the {n} answers (no abstention needed at this target).",
                 f"{num(n)}টি উত্তরের মধ্যে সবচেয়ে বেশি দেওয়া উত্তরটি দিয়ে সব প্রশ্নের উত্তর দাও (এই লক্ষ্যে বিরতির দরকার নেই)।")
    return t(f"Answer when at least {level:g} of the {n} answers are the same letter.",
             f"{num(n)}টি উত্তরের অন্তত {num(f'{level:g}')}টি একই অক্ষর হলে উত্তর দাও।")


def why(key, d, rows):
    """One line: this question's score against the rule's threshold."""
    if not d["certified"]:
        return ""
    if key == "S1_OssL":
        bn, en = (rows.get("gpt-oss-120b", {}).get(lg, (None, None))[0] or "—" for lg in ("bn", "en"))
        return (t(f"gpt-oss-120b: Bangla {bn}, English {en}. ", f"gpt-oss-120b: বাংলা {bn}, ইংরেজি {en}। ")
                + (t("Same, so it answers.", "এক, তাই উত্তর দেয়।") if d["answered"]
                   else t("Not the same, so it holds back.", "এক নয়, তাই বিরত থাকে।")))
    if d["score"] is None:
        return ""
    if key == "C_OssL":
        return t(f"Bangla confidence {d['score']:g}; the rule needs at least {d['level']:g}.",
                 "বাংলায় আত্মবিশ্বাস " + num(f"{d['score']:g}") + "; নিয়মের দরকার অন্তত " + num(f"{d['level']:g}") + "।")
    n = {"S4": 10, "S2": 5, "S3": 5}[key]
    if d["level"] <= 1:
        return t("At this target the rule answers every question.", "এই লক্ষ্যে নিয়মটি সব প্রশ্নের উত্তর দেয়।")
    return t(f"{d['score']:g} of the {n} answers agree; the rule needs at least {d['level']:g}.",
             num(f"{d['score']:g}") + f"টি উত্তর এক (মোট {num(n)}টির মধ্যে); নিয়মের দরকার অন্তত " + num(f"{d['level']:g}") + "টি।")


def show_item(item, gold=None, lang="en"):
    rows = "".join(
        f'<div class="ab-opt{" gold" if k == gold else ""}"><b>{k}</b><span>{esc(str(item[k]))}</span>'
        + (f'<em>{esc(t("correct", "সঠিক"))}</em>' if k == gold else "") + "</div>"
        for k in "ABCD")
    st.markdown(f'<div lang="{lang}"><div class="ab-q">{esc(str(item["question"]))}</div>{rows}</div>',
                unsafe_allow_html=True)


def label(text, extra=""):
    st.markdown(f'<div class="ab-label">{esc(text)}' + (f'<span class="ab-qid">{esc(extra)}</span>' if extra else "")
                + "</div>", unsafe_allow_html=True)


def verdict(kind, letter, big, sub=""):
    """The one loud element: the answer letter in a tile, and what it means."""
    st.markdown(f'<div class="ab-verdict {kind}" role="status"><div class="ab-letter">{esc(letter)}</div>'
                f'<div><div class="big">{big}</div>' + (f'<div class="sub">{sub}</div>' if sub else "")
                + "</div></div>", unsafe_allow_html=True)


def _shuffle():
    st.session_state.q = random.randint(1, N_TEST)


# ------------------------------------------------------------------ Home
# Two illustrations written for this page (not dataset questions, not recorded model replies): one where the
# Bangla and English answers agree, one where they differ.
HOME_EXAMPLES = [
    ("মানবদেহে ইনসুলিন হরমোন কোন অঙ্গ থেকে নিঃসৃত হয়?", "B", "B"),
    ("নবজাতকের স্বাভাবিক শ্বাসের হার মিনিটে কত?", "C", "B"),
]


def page_home():
    live = RULES_RES[C.LIVE_RULE][str(C.LIVE_ALPHA)]
    header(t("Home", "হোম"))
    st.markdown('<div class="cx-hero"><h1>' + esc(t(
        "A medical MCQ helper in Bangla that answers only when it is sure, and tells you when it isn't.",
        "বাংলায় চিকিৎসা বহুনির্বাচনী প্রশ্নের সহায়ক, যে নিশ্চিত হলেই উত্তর দেয়, আর নিশ্চিত না হলে তা জানায়।"))
        + "</h1><p>" + esc(t(
            "Ask in Bangla. CERTA answers the question in Bangla and in English, and gives an answer only when the "
            "two agree. When they differ, it says it is not sure.",
            "বাংলায় প্রশ্ন করুন। CERTA প্রশ্নটির উত্তর বাংলায় ও ইংরেজিতে দেয়, আর দুটি মিললেই কেবল উত্তর জানায়। "
            "না মিললে জানায় যে সে নিশ্চিত নয়।")) + "</p></div>", unsafe_allow_html=True)
    cols = st.columns(2, gap="medium")
    for col, (q, bn, en) in zip(cols, HOME_EXAMPLES):
        agree = bn == en
        result = (t(f"Answer: {bn}", f"উত্তর: {bn}") if agree
                  else t("Not sure: check your textbook", "নিশ্চিত নই: পাঠ্যবই দেখুন"))
        col.markdown(f'<div class="cx-ex"><div class="ab-label">{esc(t("Illustration (made up to show the idea)", "দৃষ্টান্ত (ধারণাটি বোঝাতে বানানো)"))}</div>'
                     f'<div class="q" lang="bn">{esc(q)}</div>'
                     + V.lanes(bn, en, t("Bangla", "বাংলা"), t("English", "ইংরেজি"), result) + "</div>",
                     unsafe_allow_html=True)
    with st.container(key="home_cta", horizontal=True, gap="small"):
        st.page_link(PAGES["ask"], label=t("Ask a question", "প্রশ্ন করুন"), icon=":material/chat:")
        st.page_link(PAGES["practise"], label=t("Practise", "অনুশীলন"), icon=":material/style:")
    st.markdown('<div class="cx-promise">'
                f'<div><b>{num("10%")}</b><span>{esc(t("the most it may be wrong among the exam questions it answers (with 90% confidence)", "পরীক্ষার যেসব প্রশ্নের উত্তর দেয় তার মধ্যে সর্বোচ্চ এতটা ভুল হতে পারে (৯০% আস্থায়)"))}</span></div>'
                f'<div><b>{pct(live["test_error"])}</b><span>{esc(t(f"of its answers were wrong, on {N_TEST} unseen exam questions", f"এর উত্তরগুলোর এতটা ভুল ছিল, {num(N_TEST)}টি না-দেখা পরীক্ষার প্রশ্নে"))}</span></div>'
                f'<div><b>{pct(live["test_coverage"])}</b><span>{esc(t("of those questions answered; the rest it held back", "সেই প্রশ্নগুলোর এতটার উত্তর দিয়েছে; বাকিগুলোতে বিরত ছিল"))}</span></div>'
                "</div>", unsafe_allow_html=True)
    st.markdown('<div class="cx-calm">' + esc(t(
        "Research demo, not medical advice. The promise covers exam questions like our test set, not questions you "
        "type yourself.",
        "গবেষণা ডেমো, চিকিৎসা-পরামর্শ নয়। এই প্রতিশ্রুতি আমাদের পরীক্ষার সেটের মতো প্রশ্নে প্রযোজ্য, আপনার নিজের "
        "লেখা প্রশ্নে নয়।")) + "</div>", unsafe_allow_html=True)
    st.page_link(PAGES["research"], label=t("For researchers: the method and every result", "গবেষকদের জন্য: পদ্ধতি ও সব ফল"),
                 icon=":material/menu_book:")


# ------------------------------------------------------------------ Practise
def _px_pool():
    """Test positions whose question text is in this deployment."""
    return [p for p in range(N_TEST) if S.w.index[int(S.test[p])] in S.questions]


def _px_new_round():
    st.session_state["px_deck"] = P.deal(_px_pool(), random.Random())
    st.session_state["px_pos"], st.session_state["px_done"], st.session_state["px_pick"] = 0, [], None


def _px_pick(letter):
    P.pick(st.session_state, letter)


def _px_next(card):
    P.advance(st.session_state, card)


def _px_card(pos):
    """The question, the live rule's recorded decision and the correct answer for one test position."""
    i = int(S.test[pos])
    d = C.decide(S, C.LIVE_RULE, C.LIVE_ALPHA, i)
    return S.questions[S.w.index[i]], d


def score_line(s):
    held = s["certa_held"]
    return ('<div class="cx-score">'
            f'<span>{esc(t("You", "আপনি"))} <b>{num(s["you"])}/{num(s["n"])}</b></span>'
            f'<span>CERTA {esc(t("answered", "উত্তর দিয়েছে"))} <b>{num(s["certa_answered"])}</b>, '
            f'{esc(t("right", "সঠিক"))} <b>{num(s["certa_right"])}</b></span>'
            f'<span>{esc(t("not sure", "নিশ্চিত নয়"))} <b>{num(held)}</b></span></div>')


def page_practise():
    header(t("Practise", "অনুশীলন"),
           t("Past exam questions as cards. Pick your answer, then see what CERTA decided and the correct answer.",
             "পুরোনো পরীক্ষার প্রশ্ন কার্ড হিসেবে। আপনার উত্তর বাছুন, তারপর দেখুন CERTA কী সিদ্ধান্ত নিয়েছে ও সঠিক উত্তর।"),
           guide=t(f"A round is {P.ROUND} cards drawn from the {N_TEST} held-out test questions. CERTA's decisions "
                   "were recorded in advance with the live rule (gpt-oss-120b, Bangla and English answers agree, "
                   "10% target). When CERTA says it is not sure, that is your cue to check the textbook.",
                   f"একটি রাউন্ডে {num(P.ROUND)}টি কার্ড, {num(N_TEST)}টি আলাদা রাখা পরীক্ষার প্রশ্ন থেকে। CERTA-র সিদ্ধান্ত "
                   "আগেই রেকর্ড করা, লাইভ নিয়মে (gpt-oss-120b, বাংলা ও ইংরেজি উত্তর এক, ১০% লক্ষ্য)। CERTA নিশ্চিত না "
                   "হলে সেটিই পাঠ্যবই দেখার সংকেত।"),
           links=[(PAGES["ask"], t("Ask your own question", "নিজের প্রশ্ন করুন"), ":material/chat:")])
    if S is None or not _px_pool():
        st.info(t("The past exam questions are not included in this deployment while the dataset licences are "
                  "checked. You can ask your own question, or see the results on the researchers' page.",
                  "ডেটাসেটের লাইসেন্স যাচাই চলায় এই সংস্করণে পুরোনো পরীক্ষার প্রশ্ন রাখা হয়নি। আপনি নিজের প্রশ্ন করতে "
                  "পারেন, অথবা গবেষকদের পাতায় ফল দেখতে পারেন।"), icon=":material/info:")
        st.page_link(PAGES["ask"], label=t("Ask a question", "প্রশ্ন করুন"), icon=":material/chat:")
        st.page_link(PAGES["research"], label=t("For researchers", "গবেষকদের জন্য"), icon=":material/menu_book:")
        return
    if "px_deck" not in st.session_state:
        _px_new_round()
    deck, pos, done = st.session_state["px_deck"], st.session_state["px_pos"], st.session_state["px_done"]

    if pos >= len(deck):  # the round is over
        s = P.tally(done)
        st.markdown("##### " + t("Round over", "রাউন্ড শেষ"))
        st.markdown(score_line(s), unsafe_allow_html=True)
        st.markdown(t(f"CERTA held back on {s['certa_held']} of {s['n']} cards. Those are the questions where "
                      "checking your textbook matters most.",
                      f"{num(s['n'])}টি কার্ডের {num(s['certa_held'])}টিতে CERTA বিরত ছিল। ঠিক এসব প্রশ্নেই পাঠ্যবই "
                      "দেখা সবচেয়ে জরুরি।"))
        st.button(t("New round", "নতুন রাউন্ড"), icon=":material/replay:", type="primary", on_click=_px_new_round)
        return

    q, d = _px_card(deck[pos])
    pick = st.session_state.get("px_pick")
    top, right = st.columns([3, 2], vertical_alignment="center")
    top.markdown(f'<div class="cx-pos">{esc(t("Card", "কার্ড"))} {num(pos + 1)} / {num(len(deck))}</div>',
                 unsafe_allow_html=True)
    shown = right.segmented_control(t("Show the question in", "প্রশ্নটি দেখান"), ["বাংলা", "English"], default="বাংলা",
                                    required=True, key="px_qlang", persist_state="session",
                                    label_visibility="collapsed")
    bn_shown = shown == "বাংলা"
    show_item(q["bn"] if bn_shown else q["en"], gold=d["gold"] if pick else None, lang="bn" if bn_shown else "en")
    with st.container(key="px_picks", horizontal=True, gap="small"):
        for k in "ABCD":
            st.button(k, key=f"px_{k}", on_click=_px_pick, args=(k,), disabled=bool(pick),
                      type="primary" if pick == k else "secondary")
    card = None
    if pick:
        card = {"pick": pick, "gold": d["gold"], "answered": bool(d["answered"]), "answer": d["answer"]}
        you_ok = pick == d["gold"]
        if d["answered"]:
            ok = d["answer"] == d["gold"]
            certa = (f'<span class="cx-mark {"ok" if ok else "bad"}">CERTA: '
                     + esc(t(f"answered {d['answer']}, ", f"উত্তর {d['answer']}, "))
                     + esc(t("right", "সঠিক") if ok else t("wrong", "ভুল")) + "</span>")
        else:
            certa = ('<span class="cx-mark held">CERTA: ' + esc(t("not sure, held back", "নিশ্চিত নয়, বিরত")) + "</span>")
        back = (f"<div>{certa}</div>"
                f'<div><span class="cx-mark {"ok" if you_ok else "bad"}">'
                + esc(t(f"You picked {pick}: ", f"আপনি বেছেছেন {pick}: ") + (t("right", "সঠিক") if you_ok else t("wrong", "ভুল")))
                + "</span></div>"
                + f"<div>{esc(t('Correct answer', 'সঠিক উত্তর'))}: <b>{esc(str(d['gold']))}</b></div>"
                + ("" if d["answered"] else f'<div class="cx-calm">{esc(t("When CERTA is not sure, check your textbook.", "CERTA নিশ্চিত না হলে পাঠ্যবই দেখুন।"))}</div>'))
        st.markdown(V.flip("", back), unsafe_allow_html=True)
        st.button(t("Next card", "পরের কার্ড"), icon=":material/arrow_forward:", type="primary",
                  key="px_next", on_click=_px_next, args=(card,))
    st.markdown(score_line(P.tally(done + ([card] if card else []))), unsafe_allow_html=True)


# ------------------------------------------------------------------ Explore the test questions (researchers' page)
def explore():
    """Replay the held-out questions under any rule and target: the evidence, for reviewers and researchers."""
    st.markdown("##### " + t("Explore the test questions", "পরীক্ষার প্রশ্নগুলো ঘুরে দেখুন"))
    st.caption(t(f"Pick a rule and a target error, then step through the {N_TEST} held-out questions. The tile shows "
                 "whether the rule answers and whether it is right; the table shows each model's Bangla and English "
                 "letters, with the ones the rule looks at highlighted.",
                 f"একটি নিয়ম ও লক্ষ্য ভুলের হার বাছুন, তারপর {num(N_TEST)}টি আলাদা রাখা প্রশ্ন দেখুন। টাইলে দেখায় নিয়মটি "
                 "উত্তর দেয় কিনা ও তা সঠিক কিনা; সারণিতে প্রতিটি মডেলের বাংলা ও ইংরেজি অক্ষর, নিয়মটি যেগুলো দেখে "
                 "সেগুলো চিহ্নিত।"))
    if S is None:
        st.info(t("The recorded test questions are not included in this deployment while the dataset licences are "
                  "checked. The results for every rule are in the table above, and you can ask your own question.",
                  "ডেটাসেটের লাইসেন্স যাচাই চলায় এই সংস্করণে রেকর্ড করা পরীক্ষার প্রশ্ন রাখা হয়নি। প্রতিটি নিয়মের ফল "
                  "ওপরের সারণিতে আছে, আর আপনি নিজের প্রশ্ন করতে পারেন।"), icon=":material/info:")
        return
    if "q" not in st.session_state:
        st.session_state.q = 1
    keys = list(C.RULES)
    with st.container(border=True):
        c1, c2, c3 = st.columns([4, 3, 3], vertical_alignment="bottom")
        # One widget per language (Streamlit keeps a widget's old option labels when only the language changes);
        # the chosen rule itself lives in session state, so it survives the switch and page changes.
        key = c1.selectbox(t("Rule", "নিয়ম"), keys, index=keys.index(st.session_state.get("rule_k", C.LIVE_RULE)),
                           format_func=lambda k: C.RULES[k][1 if BN else 0], key="rule_" + ("bn" if BN else "en"))
        st.session_state["rule_k"] = key
        alpha = c2.segmented_control(t("Target error", "লক্ষ্য ভুলের হার"), C.ALPHAS, default=0.10, required=True,
                                     format_func=lambda a: num(f"{a:.0%}"), key="alpha", persist_state="session",
                                     help=t(GUARANTEE[0], GUARANTEE[1]), width="stretch")
        with c3, st.container(horizontal=True, vertical_alignment="bottom", gap="small"):
            qn = st.number_input(t(f"Question (1-{N_TEST})", f"প্রশ্ন ({num(1)}-{num(N_TEST)})"), 1, N_TEST, key="q",
                                 persist_state="session")
            st.button(t("Random question", "এলোমেলো প্রশ্ন"), icon=":material/shuffle:", key="q_rand",
                      on_click=_shuffle, help=t("Random question", "এলোমেলো প্রশ্ন"))
        certified, level = C.rule_level(S, key, alpha)
        r = RULES_RES[key][str(alpha)]
        a, b = st.columns([3, 2], vertical_alignment="center")
        a.markdown(f'<div class="ab-rule">{esc(rule_sentence(key, certified, level))}</div>', unsafe_allow_html=True)
        with b:
            if certified:
                stats((pct(r["test_coverage"]), t("answered", "উত্তর দিয়েছে")),
                      (pct(r["test_error"]), t("of those wrong", "তার মধ্যে ভুল")))
        if certified and r["test_error"] > alpha:
            st.caption(t(f"On these {N_TEST} test questions the error came out at {r['test_error']:.1%}, above the "
                         f"{alpha:.0%} target. The guarantee is about the error rate on new questions, with 90% "
                         f"probability, so one set of {N_TEST} questions can land above it by chance. On all {N_ALL:,} "
                         f"questions this rule's error was {r['all_error']:.1%}.",
                         f"এই {num(N_TEST)}টি পরীক্ষার প্রশ্নে ভুল এসেছে {pct(r['test_error'])}, {num(f'{alpha:.0%}')} "
                         f"লক্ষ্যের বেশি। নিশ্চয়তাটি নতুন প্রশ্নে ভুলের হার নিয়ে, ৯০% সম্ভাবনায়; তাই {num(N_TEST)}টি "
                         f"প্রশ্নের একটি সেট দৈবক্রমে এর ওপরে যেতে পারে। সব {num(N_ALL)}টি প্রশ্নে এই নিয়মের ভুল ছিল "
                         f"{pct(r['all_error'])}।"))

    i = int(S.test[qn - 1])
    qid = S.w.index[i]
    d = C.decide(S, key, alpha, i)
    rows = {}
    for v in C.voters(S, i):
        rows.setdefault(v["model"], {})[v["lang"]] = (v["answer"], v["conf"])
    left, right = st.columns([3, 2], gap="large")
    q = S.questions.get(qid)
    with left:
        h1, h2 = st.columns([3, 2], vertical_alignment="center")
        with h1:
            label(t("Question", "প্রশ্ন"), str(qid))
        if q:
            shown = h2.segmented_control(t("Show the question in", "প্রশ্নটি দেখান"), ["বাংলা", "English"],
                                         default="বাংলা", required=True, key="qlang", persist_state="session",
                                         label_visibility="collapsed")
            show_item(q["bn"] if shown == "বাংলা" else q["en"], gold=d["gold"], lang="bn" if shown == "বাংলা" else "en")
        else:
            st.caption(t("Question text is not included in this deployment while the dataset licences are checked.",
                         "ডেটাসেটের লাইসেন্স যাচাই চলায় এই সংস্করণে প্রশ্নের লেখা রাখা হয়নি।"))
    with right:
        label(t("Decision", "সিদ্ধান্ত"))
        gold_txt = esc(t(f"Correct answer: {d['gold']}", f"সঠিক উত্তর: {d['gold']}"))
        if d["answered"]:
            verdict("ok" if d["correct"] else "bad", str(d["answer"]),
                    esc(t("Answered, correct", "উত্তর দিয়েছে, সঠিক") if d["correct"]
                        else t("Answered, wrong", "উত্তর দিয়েছে, ভুল")), gold_txt)
        else:
            verdict("abstain", "–", esc(t("Holds back", "বিরত")), gold_txt)
        reason = why(key, d, rows)
        if reason:
            st.markdown(f'<div class="ab-why">{esc(reason)}</div>', unsafe_allow_html=True)

        def cell(m, lg):
            a = rows[m].get(lg, (None, None))
            conf = f'<small>{num(f"{a[1]:g}")}</small>' if a[1] is not None else ""
            use = "use" if C.uses(key, m, lg) else "dim"
            return f'<td class="{use}"><span class="pill">{esc(a[0] or "—")}</span>{conf}</td>'
        body = ""
        for m, c in rows.items():
            bn, en = c.get("bn", (None, None)), c.get("en", (None, None))
            same = bool(bn[0]) and bn[0] == en[0]  # two unreadable replies never agree
            body += (f'<tr class="{"same" if same else ""}"><td>{esc(str(m))}</td>{cell(m, "bn")}{cell(m, "en")}'
                     f'<td class="eq">{"=" if same else "≠"}</td></tr>')
        st.markdown(f'<table class="ab-table"><thead><tr><th>{esc(t("Model", "মডেল"))}</th>'
                    f'<th>{esc(t("Bangla", "বাংলা"))}</th><th>{esc(t("English", "ইংরেজি"))}</th>'
                    f'<th>{esc(t("Same?", "এক?"))}</th></tr></thead><tbody>{body}</tbody></table>',
                    unsafe_allow_html=True)
        st.caption(t("Letter, with stated confidence (0-100). Bright: the answers this rule looks at. A dash: the reply "
                     "could not be read.",
                     f"অক্ষর, সঙ্গে জানানো আত্মবিশ্বাস ({num(0)}-{num(100)})। উজ্জ্বল: নিয়মটি যে উত্তরগুলো দেখে। ড্যাশ: "
                     "উত্তরটি পড়া যায়নি।"))


# ------------------------------------------------------------------ Ask a question (chat)
def _example():
    st.session_state["_pending"] = EXAMPLE


def _clear():
    st.session_state["chat"] = []


def user_bubble(msg):
    with st.chat_message("user"):
        if msg.get("item"):
            show_item(msg["item"], lang="bn")
        else:
            st.markdown(f'<div class="ab-raw" lang="bn">{esc(msg["text"])}</div>', unsafe_allow_html=True)


def bot_bubble(msg, play=False):
    """play: animate the lanes (only the newest answer, so older ones stay still when the chat is redrawn)."""
    with st.chat_message("assistant"):
        kind = msg["kind"]
        if kind == "answer":
            res, item = msg["res"], msg["item"]
            if res["answered"]:
                result = (t(f"Answer {res['answer']}: ", f"উত্তর {res['answer']}: ") + str(item[res["answer"]]))
            else:
                result = t("Not sure: the Bangla and English answers differ, or one could not be read. "
                           "Check your textbook.",
                           "নিশ্চিত নই: বাংলা ও ইংরেজি উত্তর আলাদা, অথবা একটি পড়া যায়নি। পাঠ্যবই দেখুন।")
            st.markdown(V.lanes(res["bn"][0], res["en"][0], t("Bangla", "বাংলা"), t("English", "ইংরেজি"), result,
                                play=play), unsafe_allow_html=True)
            st.markdown('<div class="cx-calm">' + esc(t(
                "Not medical advice. The guarantee does not cover questions you type yourself.",
                "চিকিৎসা-পরামর্শ নয়। আপনার নিজের লেখা প্রশ্নে নিশ্চয়তা প্রযোজ্য নয়।")) + "</div>",
                unsafe_allow_html=True)
            with st.expander(t("Machine translation used for the English answer", "ইংরেজি উত্তরের জন্য ব্যবহৃত যন্ত্র-অনুবাদ")):
                show_item(res["en_item"])
        elif kind == "need_options":
            st.markdown(t("I need the question **and its four options** in one message, marked ক) খ) গ) ঘ) or "
                          "A) B) C) D). For example:", "আমার দরকার প্রশ্ন **ও তার চারটি বিকল্প** এক বার্তায়, "
                          "ক) খ) গ) ঘ) অথবা A) B) C) D) দিয়ে চিহ্নিত। যেমন:"))
            st.code(EXAMPLE, language=None, wrap_lines=True)
        else:  # a notice: limits, quota, errors
            (st.error if msg.get("level") == "error" else st.warning)(msg["text"])


def welcome():
    with st.chat_message("assistant"):
        st.markdown(t("Send me a **Bangla multiple-choice question with its four options** (ক) খ) গ) ঘ) or A) B) C) D)). "
                      "I translate it to English, answer it in Bangla and in English, and give the answer only when the "
                      "two letters match. Otherwise I hold back.",
                      "আমাকে একটি **বাংলা বহুনির্বাচনী প্রশ্ন ও তার চারটি বিকল্প** পাঠান (ক) খ) গ) ঘ) অথবা A) B) C) D))। "
                      "আমি এটি ইংরেজিতে অনুবাদ করে বাংলা ও ইংরেজিতে উত্তর দিই, আর দুটি অক্ষর মিললেই কেবল উত্তর জানাই; "
                      "নইলে বিরত থাকি।"))


def answer(text, visitor_key, owners, cnt):
    """Handle one sent message; returns the assistant message to keep in the chat."""
    item = C.parse_pasted(text)
    if item is None:
        return {"kind": "need_options"}
    try:
        C.check_item(item)
    except C.InputTooLong:
        return {"kind": "notice", "text": t(
            f"That is too long: keep the question under {C.MAX_QUESTION_CHARS} characters and each option under "
            f"{C.MAX_OPTION_CHARS}.", f"এটি খুব লম্বা: প্রশ্ন {num(C.MAX_QUESTION_CHARS)} অক্ষরের এবং প্রতিটি বিকল্প "
            f"{num(C.MAX_OPTION_CHARS)} অক্ষরের মধ্যে রাখুন।")}
    own = bool((visitor_key or "").strip())
    if not own and owners and st.session_state.get("owner_used", 0) >= PER_VISITOR:
        return {"kind": "notice", "text": t(
            f"You have used your {PER_VISITOR} free questions in this visit. Paste your own Groq key or Hugging Face token to ask more.",
            f"এই ভিজিটে আপনার {num(PER_VISITOR)}টি বিনামূল্যের প্রশ্ন শেষ। আরও প্রশ্ন করতে নিজের Groq কী বা Hugging Face টোকেন দিন।")}
    steps = [t("Translating the question to English (1 of 3)", "প্রশ্নটি ইংরেজিতে অনুবাদ হচ্ছে (৩টির ১)"),
             t("Answering in Bangla (2 of 3)", "বাংলায় উত্তর দেওয়া হচ্ছে (৩টির ২)"),
             t("Answering in English (3 of 3)", "ইংরেজিতে উত্তর দেওয়া হচ্ছে (৩টির ৩)")]
    ev = events()
    ev.add("asked_own_key" if own else "asked_owner")
    with st.status(steps[0]) as status:
        try:
            res = C.live_session(item, visitor_key, owners, cnt,
                                 on_step=lambda i: status.update(label=steps[i]))
        except Exception as e:  # the key is never part of any message
            ev.add("error_" + type(e).__name__)
            status.update(label=t("Stopped", "থেমে গেছে"), state="error")
            if isinstance(e, C.NoKey):
                txt, lvl = t("Paste your own Groq key or Hugging Face token to ask.", "প্রশ্ন করতে নিজের Groq কী বা Hugging Face টোকেন দিন।"), "warn"
            elif isinstance(e, C.LimitReached):
                txt, lvl = t("Today's free live questions are used up. Paste your own Groq key or Hugging Face token, or try again tomorrow (UTC).",
                             "আজকের বিনামূল্যের লাইভ প্রশ্ন শেষ। নিজের Groq কী বা Hugging Face টোকেন দিন, অথবা আগামীকাল (UTC) আবার চেষ্টা করুন।"), "warn"
            elif isinstance(e, C.QuotaExceeded):
                txt, lvl = t("The model quota or credits are used up. Paste your own Groq key or Hugging Face token, or try again later.",
                             "মডেলের কোটা বা ক্রেডিট শেষ। নিজের Groq কী বা Hugging Face টোকেন দিন, অথবা পরে আবার চেষ্টা করুন।"), "warn"
            elif isinstance(e, C.TranslationError):
                txt, lvl = t("The translation could not be read, so the models were not asked. Please try again.",
                             "অনুবাদটি পড়া যায়নি, তাই মডেলকে জিজ্ঞাসা করা হয়নি। আবার চেষ্টা করুন।"), "error"
            elif isinstance(e, requests.exceptions.Timeout):
                txt, lvl = t("The model service took too long to reply. Please try again in a moment.",
                             "মডেল পরিষেবা উত্তর দিতে খুব দেরি করেছে। একটু পরে আবার চেষ্টা করুন।"), "error"
            else:
                txt, lvl = (t(f"The model service returned an error ({type(e).__name__}). Please try again later.",
                              f"মডেল পরিষেবা থেকে ত্রুটি এসেছে ({type(e).__name__})। পরে আবার চেষ্টা করুন।"), "error")
            return {"kind": "notice", "text": txt, "level": lvl}
        status.update(label=t("Done: three calls to gpt-oss-120b", "সম্পন্ন: gpt-oss-120b-এ তিনটি কল"), state="complete")
    ev.add("answered" if res["answered"] else "held_back")
    if not own:
        st.session_state["owner_used"] = st.session_state.get("owner_used", 0) + 1
    return {"kind": "answer", "item": item, "res": {k: res[k] for k in ("answered", "answer", "bn", "en", "en_item")}}


def page_ask():
    live = RULES_RES[C.LIVE_RULE][str(C.LIVE_ALPHA)]
    header(t("Ask a question", "প্রশ্ন করুন"),
           t("Send a Bangla multiple-choice question and see whether the model answers or holds back.",
             "একটি বাংলা বহুনির্বাচনী প্রশ্ন পাঠান; দেখুন মডেল উত্তর দেয় না বিরত থাকে।"),
           guide=t("1. Type or paste the question and its four options in **one message**, marked ক) খ) গ) ঘ) or "
                   "A) B) C) D). **Try an example** fills one in.\n"
                   "2. gpt-oss-120b translates the question to English and answers it in Bangla and in English "
                   "(three calls).\n"
                   "3. It gives an answer only when the two letters match; otherwise it holds back.\n\n"
                   f"On the {N_TEST} test questions this rule answered {live['test_coverage']:.1%} of questions with "
                   f"{live['test_error']:.1%} wrong (certified at a 10% target). " + LIVE_NOTE[0],
                   "১. প্রশ্ন ও তার চারটি বিকল্প **এক বার্তায়** লিখুন বা পেস্ট করুন, ক) খ) গ) ঘ) অথবা A) B) C) D) দিয়ে "
                   "চিহ্নিত। **উদাহরণ দেখুন** একটি পূরণ করে দেয়।\n"
                   "২. gpt-oss-120b প্রশ্নটি ইংরেজিতে অনুবাদ করে বাংলা ও ইংরেজিতে উত্তর দেয় (তিনটি কল)।\n"
                   "৩. দুটি অক্ষর মিললেই কেবল উত্তর দেয়; নইলে বিরত থাকে।\n\n"
                   f"{num(N_TEST)}টি পরীক্ষার প্রশ্নে এই নিয়ম {pct(live['test_coverage'])} প্রশ্নের উত্তর দিয়েছে, যার "
                   f"{pct(live['test_error'])} ভুল ({num('10%')} লক্ষ্যে প্রত্যয়িত)। " + LIVE_NOTE[1]),
           links=[(PAGES["practise"], t("Practise with past exam questions", "পুরোনো পরীক্ষার প্রশ্নে অনুশীলন"),
                   ":material/style:")])
    st.markdown('<div class="cx-calm">' + esc(t(
        "Research demo, not medical advice. The guarantee does not cover questions you type yourself.",
        "গবেষণা ডেমো, চিকিৎসা-পরামর্শ নয়। আপনার নিজের লেখা প্রশ্নে নিশ্চয়তা প্রযোজ্য নয়।")) + "</div>",
        unsafe_allow_html=True)

    owners = C.owners_from_env(os.environ)
    cnt = counter()
    key_help = t("A Groq key (free at console.groq.com) or a Hugging Face token (starts with hf_, from "
                 "huggingface.co/settings/tokens, paid from your Hugging Face credits). Used only to send this question "
                 "to gpt-oss-120b on Groq. It is not saved, logged or shown, it is gone when you close the page, and it "
                 "is not counted against the daily limit.",
                 "একটি Groq কী (console.groq.com থেকে বিনামূল্যে) অথবা একটি Hugging Face টোকেন (hf_ দিয়ে শুরু, "
                 "huggingface.co/settings/tokens থেকে, আপনার Hugging Face ক্রেডিট থেকে খরচ)। শুধু এই প্রশ্নটি Groq-এর "
                 "gpt-oss-120b-এ পাঠাতে ব্যবহার হয়। এটি সংরক্ষণ, লগ বা প্রদর্শন করা হয় না, পাতা বন্ধ করলে মুছে যায়, "
                 "এবং দৈনিক সীমায় গণনা হয় না।")
    def key_field():
        return st.text_input(t("Groq API key or Hugging Face token", "Groq API কী বা Hugging Face টোকেন"),
                             type="password", help=key_help, key="visitor_key")

    visitor_key = ""
    used_up = bool(owners) and min(cnt.remaining(), max(0, PER_VISITOR - st.session_state.get("owner_used", 0))) == 0
    with st.container(horizontal=True, vertical_alignment="center", gap="small"):
        st.button(t("Try an example", "উদাহরণ দেখুন"), icon=":material/lightbulb:", on_click=_example)
        st.button(t("Clear conversation", "কথোপকথন মুছুন"), icon=":material/delete_sweep:", on_click=_clear,
                  type="tertiary", disabled=not st.session_state.get("chat"))
        st.space("stretch")
        if owners:
            left = max(0, PER_VISITOR - st.session_state.get("owner_used", 0))
            stats((num(min(cnt.remaining(), left)), t("free questions left", "বিনামূল্যের প্রশ্ন বাকি")))
        if owners and not used_up:  # once they are used up the field is shown openly below instead
            with st.popover(t("Settings", "সেটিংস"), icon=":material/key:"):
                st.caption(t("Optional: use your own key instead of the free questions.",
                             "ঐচ্ছিক: বিনামূল্যের প্রশ্নের বদলে নিজের কী ব্যবহার করুন।"))
                visitor_key = key_field()
    if not owners or used_up:  # nothing to ask with until a key is pasted, so the field is not hidden
        with st.container(border=True):
            st.caption(t("This site has no model credits. Paste your own Groq key (free at console.groq.com) or "
                         "Hugging Face token to ask.",
                         "এই সাইটে কোনো মডেল-ক্রেডিট নেই। প্রশ্ন করতে নিজের Groq কী (console.groq.com থেকে বিনামূল্যে) "
                         "বা Hugging Face টোকেন দিন।") if not owners else
                       t("The free questions are used up. Paste your own Groq key (free at console.groq.com) or "
                         "Hugging Face token here to keep asking.",
                         "বিনামূল্যের প্রশ্ন শেষ। আরও প্রশ্ন করতে এখানে নিজের Groq কী (console.groq.com থেকে বিনামূল্যে) "
                         "বা Hugging Face টোকেন দিন।"))
            visitor_key = key_field()

    chat = st.session_state.setdefault("chat", [])
    if not chat:
        welcome()
    for n, msg in enumerate(chat):
        if msg["role"] == "user":
            user_bubble(msg)
        else:
            bot_bubble(msg, play=n == len(chat) - 1)
    sent = st.chat_input(t("Question with four options: ক) খ) গ) ঘ)", "প্রশ্ন ও চারটি বিকল্প: ক) খ) গ) ঘ)"),
                         max_chars=C.MAX_QUESTION_CHARS + 4 * C.MAX_OPTION_CHARS + 40)
    sent = sent or st.session_state.pop("_pending", None)
    if sent and sent.strip():
        msg = {"role": "user", "text": sent.strip(), "item": C.parse_pasted(sent)}
        chat.append(msg)
        user_bubble(msg)
        with st.chat_message("assistant"):
            reply = answer(sent, visitor_key, owners, cnt)
        chat.append({"role": "assistant", **reply})
        st.rerun()  # redraw the whole chat from history (the clear button and the counter update too)


# ------------------------------------------------------------------ For researchers
def results_table():
    head = "".join(f"<th>{num(f'{a:.0%}')}</th>" for a in C.ALPHAS)
    body = ""
    for k in C.RULES:
        cells = ""
        for a in C.ALPHAS:
            r = RULES_RES[k][str(a)]
            cells += (f'<td><b>{pct(r["test_coverage"])}</b> {esc(t("answered", "উত্তর"))}<br>'
                      f'<small>{pct(r["test_error"])} {esc(t("wrong", "ভুল"))}</small></td>' if r["certified"]
                      else f'<td class="dim"><small>{esc(t("not certified", "প্রত্যয়িত নয়"))}</small></td>')
        body += f"<tr><td>{esc(C.RULES[k][1 if BN else 0])}</td>{cells}</tr>"
    st.markdown(f'<div class="ab-scroll"><table class="ab-table ab-results"><thead><tr><th>{esc(t("Rule", "নিয়ম"))}</th>'
                f"{head}</tr></thead><tbody>{body}</tbody></table></div>", unsafe_allow_html=True)
    st.caption(t(f"Columns: target error. Share of the {N_TEST} test questions answered, and the share of those that "
                 f"were wrong; thresholds chosen on the {N_CAL} calibration questions (results/certified_primary.json). "
                 "A few cells are slightly above their target on this one test set: the guarantee is about the error "
                 "rate on new questions, with 90% probability, so a single set of questions can land above it by chance.",
                 f"কলাম: লক্ষ্য ভুলের হার। {num(N_TEST)}টি পরীক্ষার প্রশ্নের কত অংশের উত্তর দিয়েছে, আর তার কত অংশ ভুল; "
                 f"সীমা বাছা হয়েছে {num(N_CAL)}টি ক্যালিব্রেশন প্রশ্নে (results/certified_primary.json)। এই একটি পরীক্ষার "
                 "সেটে কয়েকটি ঘর লক্ষ্যের সামান্য ওপরে: নিশ্চয়তাটি নতুন প্রশ্নে ভুলের হার নিয়ে, ৯০% সম্ভাবনায়, তাই "
                 "একটি প্রশ্নের সেট দৈবক্রমে এর ওপরে যেতে পারে।"))


def page_research():
    header(t("For researchers", "গবেষকদের জন্য"), t("The method, the guarantee, every rule's results, and the test questions.",
                                                   "পদ্ধতি, নিশ্চয়তা, প্রতিটি নিয়মের ফল ও পরীক্ষার প্রশ্ন।"),
           guide=t("Three steps, the guarantee, the five rules and their results on the test questions, the limits, "
                   "a replay of every test question, and what the app keeps.",
                   "তিনটি ধাপ, নিশ্চয়তা, পাঁচটি নিয়ম ও পরীক্ষার প্রশ্নে তাদের ফল, সীমা, প্রতিটি পরীক্ষার প্রশ্নের "
                   "পুনরাবৃত্তি, আর অ্যাপ কী রাখে।"),
           links=[(PAGES["ask"], t("Ask your own question", "নিজের প্রশ্ন করুন"), ":material/chat:"),
                  (PAGES["practise"], t("Practise", "অনুশীলন"), ":material/style:")])
    st.markdown(V.steps([
        (t("Translate", "অনুবাদ"), t("Each Bangla question also has an English version.",
                                    "প্রতিটি বাংলা প্রশ্নের একটি ইংরেজি সংস্করণও থাকে।")),
        (t("Compare", "তুলনা"), t("The model answers both; a rule scores how much the answers agree.",
                                 "মডেল দুটিরই উত্তর দেয়; একটি নিয়ম মাপে উত্তরগুলো কতটা মেলে।")),
        (t("Certify", "প্রত্যয়ন"), t(f"A threshold chosen on {N_CAL} calibration questions caps the error rate.",
                                     f"{num(N_CAL)}টি ক্যালিব্রেশন প্রশ্নে বাছা একটি সীমা ভুলের হার বেঁধে দেয়।"))]),
                unsafe_allow_html=True)
    c1, c2, c3 = st.columns(3, gap="medium")
    with c1.container(border=True, height="stretch"):
        st.markdown("##### " + t("The guarantee", "নিশ্চয়তা"))
        st.markdown(t(GUARANTEE[0], GUARANTEE[1]))
        st.caption(t(f"A rule answers only when its score (how many answers agree, or the model's stated confidence) "
                     f"reaches a threshold chosen on {N_CAL} calibration questions. The replay below measures it on "
                     f"{N_TEST} separate questions.",
                     f"একটি নিয়ম কেবল তখনই উত্তর দেয় যখন তার মান (কতগুলো উত্তর মেলে, বা মডেলের জানানো আত্মবিশ্বাস) "
                     f"{num(N_CAL)}টি ক্যালিব্রেশন প্রশ্নে বাছা একটি সীমা ছোঁয়। নিচের পুনরাবৃত্তি এটি আলাদা {num(N_TEST)}টি প্রশ্নে মাপে।"))
    with c2.container(border=True, height="stretch"):
        st.markdown("##### " + t("The rules", "নিয়মগুলো"))
        st.markdown("\n".join(f"- {esc(C.RULES[k][1 if BN else 0])}" for k in C.RULES))
    with c3.container(border=True, height="stretch"):
        st.markdown("##### " + t("Limits", "সীমা"))
        st.markdown(t("- Covers exam questions like the test set, with English versions written by people; not your own "
                      "questions on the Ask page (machine translation).\n- About the share of wrong answers among "
                      "answered questions, not any single answer.\n- Research demo, not a clinical tool.",
                      "- পরীক্ষার প্রশ্নের মতো প্রশ্নে প্রযোজ্য, যাদের ইংরেজি সংস্করণ মানুষের লেখা; প্রশ্ন করুন পাতায় "
                      "আপনার নিজের প্রশ্নে নয় (যন্ত্র-অনুবাদ)।\n- উত্তর দেওয়া প্রশ্নের মধ্যে ভুলের অনুপাত নিয়ে, কোনো "
                      "একক উত্তর নিয়ে নয়।\n- এটি গবেষণা ডেমো, চিকিৎসার সরঞ্জাম নয়।"))
    with st.container(border=True):
        st.markdown("##### " + t("Results on the test questions", "পরীক্ষার প্রশ্নে ফল"))
        results_table()
    with st.container(border=True):
        explore()
    p1, p2 = st.columns(2, gap="medium")
    with p1.container(border=True, height="stretch"):
        st.markdown("##### " + t("Privacy", "গোপনীয়তা"))
        st.markdown(t(*PRIVACY) + ((" " + t(*ACCOUNT_NOTE)) if ACCOUNTS_ON else ""))
    with p2.container(border=True, height="stretch"):
        st.markdown("##### " + t("The paper", "গবেষণাপত্র"))
        st.markdown(t("Companion to a paper in preparation on certified abstention for Bangla medical multiple-choice "
                      "questions. The code and the citation will be linked here when the paper is out.",
                      "বাংলা চিকিৎসা বহুনির্বাচনী প্রশ্নে প্রত্যয়িত বিরতি বিষয়ক প্রস্তুতিতে থাকা একটি গবেষণাপত্রের সঙ্গী। "
                      "গবেষণাপত্র প্রকাশিত হলে কোড ও উদ্ধৃতির লিংক এখানে দেওয়া হবে।"))


def page_account():
    signed = SH.current_user(BRAND) is not None
    header(t("Account", "অ্যাকাউন্ট"), t("Your profile, password and sign-in.", "আপনার প্রোফাইল, পাসওয়ার্ড ও সাইন ইন।")
           if signed else t("Optional. Sign in to keep your name, role and language.",
                            "ঐচ্ছিক। নাম, ভূমিকা ও ভাষা মনে রাখতে সাইন ইন করুন।"))
    SH.account_page(BRAND, lang_options=LANGS)


def sidebar():
    with st.sidebar:
        st.markdown(f'<div class="sb-h">{esc(t("About", "পরিচিতি"))}</div>', unsafe_allow_html=True)
        st.markdown(t(f"{APP_NAME} answers a Bangla medical multiple-choice question only when the answers agree, and "
                      "otherwise holds back. Companion to a paper in preparation.",
                      f"{APP_NAME} একটি বাংলা চিকিৎসা বহুনির্বাচনী প্রশ্নের উত্তর দেয় কেবল উত্তরগুলো মিললে, নইলে "
                      "বিরত থাকে। প্রস্তুতিতে থাকা একটি গবেষণাপত্রের সঙ্গী।"))
        st.markdown(f'<div class="sb-h">{esc(t("Privacy", "গোপনীয়তা"))}</div>', unsafe_allow_html=True)
        st.markdown(t(*PRIVACY) + ((" " + t(*ACCOUNT_NOTE)) if ACCOUNTS_ON else ""))
        st.markdown(f'<div class="sb-h">{esc(t("Test set", "পরীক্ষার সেট"))}</div>', unsafe_allow_html=True)
        st.markdown(t(f"{N_TEST} held-out questions, each asked in Bangla and in English.",
                      f"{num(N_TEST)}টি আলাদা রাখা প্রশ্ন, প্রতিটি বাংলা ও ইংরেজিতে জিজ্ঞাসা করা।"))


mode = "dark" if st.context.theme.type == "dark" else "light"
st.logo(str(HERE / "brand" / f"logo_{mode}.svg"), size="large", icon_image=str(HERE / "brand" / f"logo_{mode}.svg"))
sidebar()
START = os.environ.get("CERTA_DEFAULT_PAGE", "home")  # tests open other pages first; visitors land on home
for _key, _fn, _title, _icon, _path in [
        ("home", page_home, t("Home", "হোম"), ":material/home:", "home"),
        ("ask", page_ask, t("Ask", "প্রশ্ন করুন"), ":material/chat:", "ask"),
        ("practise", page_practise, t("Practise", "অনুশীলন"), ":material/style:", "practise"),
        ("research", page_research, t("For researchers", "গবেষকদের জন্য"), ":material/menu_book:", "research")]:
    PAGES[_key] = st.Page(_fn, title=_title, icon=_icon, url_path=_path, default=START == _key)
if ACCOUNTS_ON:
    PAGES["account"] = st.Page(page_account, title=t("Account", "অ্যাকাউন্ট"), icon=":material/account_circle:",
                               url_path="account")
st.navigation(list(PAGES.values()), position="top").run()
SH.footer(BRAND, [
    esc(t("Research demo, not a clinical tool. Questions and API keys are not saved.",
          "গবেষণা ডেমো, চিকিৎসার সরঞ্জাম নয়। প্রশ্ন ও API কী সংরক্ষণ করা হয় না।")),
    esc(t("Companion to the paper on certified abstention for Bangla medical questions (in preparation).",
          "বাংলা চিকিৎসা প্রশ্নে প্রত্যয়িত বিরতি বিষয়ক গবেষণাপত্রের সঙ্গী অ্যাপ (প্রস্তুতিতে)।")),
    esc(t("Recorded questions: BanglaMedQA (licence being confirmed) and MMedBench (CC BY-NC 4.0); the question "
          "text is released only after the licence check. Bangla font: Noto Sans Bengali (SIL Open Font License 1.1).",
          "রেকর্ড করা প্রশ্ন: BanglaMedQA (লাইসেন্স যাচাই চলছে) ও MMedBench (CC BY-NC 4.0); লাইসেন্স যাচাইয়ের পরেই "
          "প্রশ্নের লেখা প্রকাশ করা হবে। বাংলা ফন্ট: Noto Sans Bengali (SIL Open Font License 1.1)।"))])
