"""CERTA (Certified Error-Rate via Translation Agreement): recorded test questions, and a live Bangla question
through gpt-oss-120b.

Pages (top navigation): Test questions, Ask a question, How it works, and Account when sign-in is on. Each page
has one toolbar row (title, language, a ? guide, day/night); longer explanations live in the guide and on How it
works. Sign-in (app/accounts.py) is off unless ACCOUNTS=on; questions and API keys are never stored.
Run (Streamlit 1.68): streamlit run app/streamlit_app.py
Environment: HF_TOKEN (default: live questions paid from the owner's Hugging Face credits) or GROQ_API_KEY
(owner's Groq key); visitors can paste their own Groq key instead (not counted, never stored). DAILY_LIMIT (live questions per UTC day,
default 30), COUNTER_PATH (file holding the day's count; default in the system temp folder), ACCOUNTS (on to
show sign-in and the Account page; default off), ACCOUNTS_PATH (account file, used only when ACCOUNTS=on).
"""
import html
import os
import random
import sys
import tempfile
from pathlib import Path

import streamlit as st

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
sys.path.insert(0, str(Path(__file__).resolve().parent))
from app import core as C  # noqa: E402
import shell as SH  # noqa: E402

APP_NAME = "CERTA"  # Certified Error-Rate via Translation Agreement
ACCOUNTS_ON = os.environ.get("ACCOUNTS", "off").strip().lower() in ("on", "1", "true", "yes")
HERE = Path(__file__).resolve().parent
LANGS = ["English", "বাংলা"]
st.set_page_config(page_title=APP_NAME, page_icon=str(HERE / "brand" / "icon_light.svg"), layout="wide",
                   initial_sidebar_state="collapsed")
SH.css(HERE / "ui.css")
BN = st.session_state.get("lang", "English") == "বাংলা"
esc = html.escape


def t(en, bn):
    return bn if BN else en


@st.cache_resource
def study():
    return C.load_study()


@st.cache_resource
def counter():
    path = os.environ.get("COUNTER_PATH") or str(Path(tempfile.gettempdir()) / "agreement_app_count.json")
    return C.DailyCounter(path, int(os.environ.get("DAILY_LIMIT", "30")))


S = study()
N_TEST = len(S.test)
BRAND = SH.Brand(APP_NAME, t("Answers only when Bangla and English agree", "বাংলা ও ইংরেজি মিললেই উত্তর"),
                 cookie=APP_NAME.lower() + "_session",
                 accounts_path=Path(os.environ.get("ACCOUNTS_PATH") or Path.home() / f".{APP_NAME.lower()}" / "accounts.json"),
                 page_paths=["", "test", "ask", "how"] + (["account"] if ACCOUNTS_ON else []), t=t,
                 accounts_on=ACCOUNTS_ON)
PAGES = {}
GUARANTEE = ("With probability at least 90% over the choice of the 500 calibration questions, the error rate among "
             "the questions a rule answers is at most the chosen target.",
             "৫০০টি ক্যালিব্রেশন প্রশ্ন বাছাইয়ের ওপর অন্তত ৯০% সম্ভাবনায়, একটি নিয়ম যেসব প্রশ্নের উত্তর দেয় তাদের "
             "ভুলের হার নির্বাচিত লক্ষ্যের বেশি নয়।")


def lang_switch():
    st.segmented_control("Language / ভাষা", LANGS, default="English", required=True, key="lang", persist_state="session",
                         label_visibility="collapsed")


def header(title, subtitle="", guide=None, links=None):
    SH.header(BRAND, title, subtitle, account_page=PAGES.get("account"), extra=lang_switch, guide=guide, links=links)


def banner():
    st.warning(t("Research demo, not a clinical tool. Do not use it for diagnosis, treatment or any medical decision.",
             "এটি একটি গবেষণা ডেমো, চিকিৎসার সরঞ্জাম নয়। রোগনির্ণয়, চিকিৎসা বা কোনো চিকিৎসা-সিদ্ধান্তে এটি ব্যবহার করবেন না।"),
           icon=":material/warning:")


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
                 f"বাংলায় gpt-oss-120b-এর জানানো আত্মবিশ্বাস অন্তত {level:g} হলে উত্তর দাও।")
    n = {"S4": 10, "S2": 5, "S3": 5}[key]
    if level <= 1:
        return t(f"Answer every question with the most common of the {n} answers (no abstention needed at this target).",
                 f"{n}টি উত্তরের মধ্যে সবচেয়ে বেশি দেওয়া উত্তরটি দিয়ে সব প্রশ্নের উত্তর দাও (এই লক্ষ্যে বিরতির দরকার নেই)।")
    return t(f"Answer when at least {level:g} of the {n} answers are the same letter.",
             f"{n}টি উত্তরের অন্তত {level:g}টি একই অক্ষর হলে উত্তর দাও।")


def show_item(item, gold=None):
    rows = "".join(
        f'<div class="ab-opt{" gold" if k == gold else ""}"><b>{k}</b><span>{esc(str(item[k]))}</span>'
        + (f'<em>{esc(t("correct", "সঠিক"))}</em>' if k == gold else "") + "</div>"
        for k in "ABCD")
    st.markdown(f'<div class="ab-q">{esc(str(item["question"]))}</div>{rows}', unsafe_allow_html=True)


def label(text, extra=""):
    st.markdown(f'<div class="ab-label">{esc(text)}' + (f'<span class="ab-qid">{esc(extra)}</span>' if extra else "")
                + "</div>", unsafe_allow_html=True)


def verdict(kind, letter, big, sub=""):
    """The one loud element: the answer letter in a tile, and what it means."""
    st.markdown(f'<div class="ab-verdict {kind}" role="status"><div class="ab-letter">{esc(letter)}</div>'
                f'<div><div class="big">{big}</div>' + (f'<div class="sub">{sub}</div>' if sub else "")
                + "</div></div>", unsafe_allow_html=True)


def agree_strip(bn, en):
    """bn, en: (letter or None, confidence or None)."""
    def chip(name, a):
        conf = f'<div class="conf">{esc(t("confidence", "আত্মবিশ্বাস"))} {a[1]:g}</div>' if a[1] is not None else ""
        return (f'<div class="ab-chip"><div class="lang">{esc(name)}</div><div class="ans">{esc(a[0] or "—")}</div>'
                f"{conf}</div>")
    same = bool(bn[0]) and bn[0] == en[0]  # two unreadable replies never agree
    sign = (f'<div class="ab-eq{" same" if same else ""}" aria-label="{esc(t("same", "এক") if same else t("different", "আলাদা"))}">'
            f'{"=" if same else "≠"}</div>')
    st.markdown(f'<div class="ab-agree">{chip(t("Bangla", "বাংলা"), bn)}{sign}{chip(t("English", "ইংরেজি"), en)}</div>',
                unsafe_allow_html=True)


def _step(d):
    st.session_state.q = (int(st.session_state.get("q", 1)) - 1 + d) % N_TEST + 1


def _shuffle():
    st.session_state.q = random.randint(1, N_TEST)


def page_test():
    header(t("Test questions", "পরীক্ষার প্রশ্ন"),
           t(f"Replay the {N_TEST} held-out questions and see when a rule answers or holds back.",
             f"{N_TEST}টি আলাদা রাখা প্রশ্ন আবার চালান; দেখুন কখন একটি নিয়ম উত্তর দেয় আর কখন বিরত থাকে।"),
           guide=t("1. Pick a **rule** and a **target error**.\n"
                   "2. Step through the questions with **‹ ›**, or shuffle.\n"
                   "3. The tile shows whether the rule answers and whether it is right; the table shows each model's "
                   "Bangla and English letters.\n\n" + GUARANTEE[0],
                   "১. একটি **নিয়ম** ও **লক্ষ্য ভুলের হার** বাছুন।\n"
                   "২. **‹ ›** দিয়ে প্রশ্নগুলো দেখুন, অথবা এলোমেলো করুন।\n"
                   "৩. টাইলে দেখায় নিয়মটি উত্তর দেয় কিনা ও তা সঠিক কিনা; সারণিতে প্রতিটি মডেলের বাংলা ও ইংরেজি অক্ষর।\n\n"
                   + GUARANTEE[1]),
           links=[(PAGES["ask"], t("Ask your own question", "নিজের প্রশ্ন করুন"), ":material/chat:"),
                  (PAGES["how"], t("How the guarantee works", "নিশ্চয়তা কীভাবে কাজ করে"), ":material/menu_book:")])
    banner()
    if "q" not in st.session_state:
        st.session_state.q = 1
    with st.container(border=True):
        c1, c2, c3 = st.columns([4, 3, 4], vertical_alignment="bottom")
        key = c1.selectbox(t("Rule", "নিয়ম"), list(C.RULES), format_func=lambda k: C.RULES[k][1 if BN else 0],
                           key="rule", persist_state="session")
        alpha = c2.segmented_control(t("Target error", "লক্ষ্য ভুলের হার"), C.ALPHAS, default=0.10, required=True,
                                     format_func=lambda a: f"{a:.0%}", key="alpha", persist_state="session",
                                     help=t(GUARANTEE[0], GUARANTEE[1]), width="stretch")
        with c3:
            n1, n2, n3, n4 = st.columns([1, 2.2, 1, 1], vertical_alignment="bottom", gap="small")
            n1.button("", icon=":material/chevron_left:", key="q_prev", on_click=_step, args=(-1,), width="stretch",
                      help=t("Previous question", "আগের প্রশ্ন"))
            qn = n2.number_input(t(f"Question (1-{N_TEST})", f"প্রশ্ন (১-{N_TEST})"), 1, N_TEST, key="q",
                                 persist_state="session")
            n3.button("", icon=":material/chevron_right:", key="q_next", on_click=_step, args=(1,), width="stretch",
                      help=t("Next question", "পরের প্রশ্ন"))
            n4.button("", icon=":material/shuffle:", key="q_rand", on_click=_shuffle, width="stretch",
                      help=t("Random question", "এলোমেলো প্রশ্ন"))
        certified, level = C.rule_level(S, key, alpha)
        r = S.rules[key][str(alpha)]
        a, b = st.columns([3, 2], vertical_alignment="center")
        a.markdown(f'<div class="ab-rule">{esc(rule_sentence(key, certified, level))}</div>', unsafe_allow_html=True)
        with b:
            if certified:
                stats((f"{r['test_coverage']:.1%}", t("answered", "উত্তর দিয়েছে")),
                      (f"{r['test_error']:.1%}", t("of those wrong", "তার মধ্যে ভুল")))

    i = int(S.test[qn - 1])
    qid = S.w.index[i]
    d = C.decide(S, key, alpha, i)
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
            show_item(q["bn"] if shown == "বাংলা" else q["en"], gold=d["gold"])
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
        rows = {}
        for v in C.voters(S, i):
            rows.setdefault(v["model"], {})[v["lang"]] = (v["answer"], v["conf"])

        def pill(a):
            conf = f'<small>{a[1]:g}</small>' if a[1] is not None else ""
            return f'<span class="pill">{esc(a[0] or "—")}</span>{conf}'
        body = ""
        for m, c in rows.items():
            bn, en = c.get("bn", (None, None)), c.get("en", (None, None))
            same = bool(bn[0]) and bn[0] == en[0]  # two unreadable replies never agree
            body += (f'<tr class="{"same" if same else ""}"><td>{esc(str(m))}</td><td>{pill(bn)}</td><td>{pill(en)}</td>'
                     f'<td class="eq">{"=" if same else "≠"}</td></tr>')
        st.markdown(f'<table class="ab-table"><thead><tr><th>{esc(t("Model", "মডেল"))}</th>'
                    f'<th>{esc(t("Bangla", "বাংলা"))}</th><th>{esc(t("English", "ইংরেজি"))}</th>'
                    f'<th></th></tr></thead><tbody>{body}</tbody></table>', unsafe_allow_html=True)
        st.caption(t("Letter, with stated confidence (0-100). A dash: the reply could not be read.",
                     "অক্ষর, সঙ্গে জানানো আত্মবিশ্বাস (০-১০০)। ড্যাশ: উত্তরটি পড়া যায়নি।"))


def page_ask():
    live = S.rules[C.LIVE_RULE][str(C.LIVE_ALPHA)]
    header(t("Ask a question", "প্রশ্ন করুন"),
           t("Type a Bangla multiple-choice question and see whether the model answers or holds back.",
             "বাংলায় একটি বহুনির্বাচনী প্রশ্ন লিখুন; দেখুন মডেল উত্তর দেয় না বিরত থাকে।"),
           guide=t("1. Type the question and its four options in Bangla.\n"
                   "2. Press **Ask**. gpt-oss-120b translates the question to English and answers it in Bangla and "
                   "in English (three calls).\n"
                   "3. It gives an answer only when the two letters match; otherwise it holds back.\n\n"
                   f"On the {N_TEST} test questions this rule answered {live['test_coverage']:.1%} of questions with "
                   f"{live['test_error']:.1%} wrong (certified at a 10% target). That guarantee does not cover your "
                   "own questions.",
                   "১. বাংলায় প্রশ্ন ও তার চারটি বিকল্প লিখুন।\n"
                   "২. **জিজ্ঞাসা করুন** চাপুন। gpt-oss-120b প্রশ্নটি ইংরেজিতে অনুবাদ করে বাংলা ও ইংরেজিতে উত্তর দেয় "
                   "(তিনটি কল)।\n"
                   "৩. দুটি অক্ষর মিললেই কেবল উত্তর দেয়; নইলে বিরত থাকে।\n\n"
                   f"{N_TEST}টি পরীক্ষার প্রশ্নে এই নিয়ম {live['test_coverage']:.1%} প্রশ্নের উত্তর দিয়েছে, যার "
                   f"{live['test_error']:.1%} ভুল (১০% লক্ষ্যে প্রত্যয়িত)। আপনার নিজের প্রশ্নে এই নিশ্চয়তা প্রযোজ্য নয়।"),
           links=[(PAGES["test"], t("Replay the test questions", "পরীক্ষার প্রশ্ন দেখুন"), ":material/quiz:")])
    banner()
    st.error(t("The guarantee does not cover this tab. It was shown for exam questions like the test set, whose English "
               "versions were written by people; here the English version is a machine translation of your question.",
               "এই ট্যাবে নিশ্চয়তা প্রযোজ্য নয়। নিশ্চয়তা দেখানো হয়েছে পরীক্ষার প্রশ্নের মতো প্রশ্নের জন্য, যাদের ইংরেজি "
               "সংস্করণ মানুষের লেখা; এখানে ইংরেজি সংস্করণটি আপনার প্রশ্নের যন্ত্র-অনুবাদ।"), icon=":material/block:")

    owner_key, owner_backend = C.owner_from_env(os.environ)
    cnt = counter()
    if owner_key:
        stats((str(cnt.remaining()), t("free live questions left today", "আজ বাকি বিনামূল্যের লাইভ প্রশ্ন")))
    else:
        st.info(t("This site has no model credits. Paste your own Groq key below to ask (free at console.groq.com).",
                  "এই সাইটে কোনো মডেল-ক্রেডিট নেই। প্রশ্ন করতে নিচে নিজের Groq কী দিন (console.groq.com থেকে বিনামূল্যে)।"))

    key_help = t("Used only to send this question to gpt-oss-120b on Groq. It is not saved, logged or shown, and it is "
                 "gone when you close the page. Free at console.groq.com; not counted against the daily limit.",
                 "শুধু এই প্রশ্নটি Groq-এর gpt-oss-120b-এ পাঠাতে ব্যবহার হয়। এটি সংরক্ষণ, লগ বা প্রদর্শন করা হয় না; "
                 "পাতা বন্ধ করলে মুছে যায়। console.groq.com থেকে বিনামূল্যে; দৈনিক সীমায় গণনা হয় না।")
    with st.form("live", border=True):
        question = st.text_area(t("Question (Bangla)", "প্রশ্ন (বাংলায়)"), height=110,
                                placeholder=t("Type the question in Bangla", "প্রশ্নটি বাংলায় লিখুন"))
        cols = st.columns(2)
        opts = {k: cols[n % 2].text_input(t(f"Option {k}", f"বিকল্প {k}"), key=f"opt{k}") for n, k in enumerate("ABCD")}
        if owner_key:
            with st.expander(t("Use your own Groq key (optional)", "নিজের Groq কী ব্যবহার করুন (ঐচ্ছিক)")):
                visitor_key = st.text_input(t("Your Groq API key", "আপনার Groq API কী"), type="password", help=key_help)
        else:
            visitor_key = st.text_input(t("Your Groq API key", "আপনার Groq API কী"), type="password", help=key_help)
        go = st.form_submit_button(t("Ask", "জিজ্ঞাসা করুন"), type="primary", icon=":material/send:")

    if go:
        item = {"question": question.strip(), **{k: v.strip() for k, v in opts.items()}}
        if not all(item.values()):
            st.warning(t("Fill in the question and all four options.", "প্রশ্ন ও চারটি বিকল্পই পূরণ করুন।"))
        else:
            try:
                with st.spinner(t("Asking gpt-oss-120b (three calls)...", "gpt-oss-120b-কে জিজ্ঞাসা করা হচ্ছে (তিনটি কল)...")):
                    res = C.live_session(item, visitor_key, owner_key, cnt, owner_backend=owner_backend or "hf")
            except C.NoKey:
                st.warning(t("Paste your own Groq key to ask.", "প্রশ্ন করতে নিজের Groq কী দিন।"))
            except C.LimitReached:
                st.warning(t("Today's free live questions are used up. Paste your own Groq key, or try again tomorrow (UTC).",
                             "আজকের বিনামূল্যের লাইভ প্রশ্ন শেষ। নিজের Groq কী দিন, অথবা আগামীকাল (UTC) আবার চেষ্টা করুন।"))
            except C.QuotaExceeded:
                st.warning(t("The model quota or credits are used up. Paste your own Groq key, or try again later.",
                             "মডেলের কোটা বা ক্রেডিট শেষ। নিজের Groq কী দিন, অথবা পরে আবার চেষ্টা করুন।"))
            except C.TranslationError:
                st.error(t("The translation could not be read, so the models were not asked. Please try again.",
                           "অনুবাদটি পড়া যায়নি, তাই মডেলকে জিজ্ঞাসা করা হয়নি। আবার চেষ্টা করুন।"))
            except Exception as e:  # network or provider error; the key is never part of the message
                st.error(t(f"The model service returned an error ({type(e).__name__}). Please try again later.",
                           f"মডেল পরিষেবা থেকে ত্রুটি এসেছে ({type(e).__name__})। পরে আবার চেষ্টা করুন।"))
            else:
                if res["answered"]:
                    verdict("answered", str(res["answer"]), esc(t("Answers: Bangla and English agree",
                                                                "উত্তর দিয়েছে: বাংলা ও ইংরেজি উত্তর এক")))
                else:
                    verdict("abstain", "–", esc(t("Holds back", "বিরত")),
                            esc(t("The Bangla and English answers differ, or one could not be read.",
                                  "বাংলা ও ইংরেজি উত্তর আলাদা, অথবা একটি পড়া যায়নি।")))
                agree_strip(res["bn"], res["en"])
                with st.expander(t("Machine translation used for the English answer", "ইংরেজি উত্তরের জন্য ব্যবহৃত যন্ত্র-অনুবাদ")):
                    show_item(res["en_item"])


def page_how():
    header(t("How it works", "কীভাবে কাজ করে"), t("The rules, the guarantee and its limits.",
                                                 "নিয়মগুলো, নিশ্চয়তা ও তার সীমা।"))
    c1, c2, c3 = st.columns(3, gap="medium")
    with c1.container(border=True, height="stretch"):
        st.markdown("##### " + t("The guarantee", "নিশ্চয়তা"))
        st.markdown(t(GUARANTEE[0], GUARANTEE[1]))
        st.caption(t("A rule answers only when its score (how many answers agree, or the model's stated confidence) "
                     "reaches a threshold chosen on 500 calibration questions. The Test questions page measures it on "
                     "501 separate questions.",
                     "একটি নিয়ম কেবল তখনই উত্তর দেয় যখন তার মান (কতগুলো উত্তর মেলে, বা মডেলের জানানো আত্মবিশ্বাস) "
                     "৫০০টি ক্যালিব্রেশন প্রশ্নে বাছা একটি সীমা ছোঁয়। পরীক্ষার প্রশ্ন পাতা এটি আলাদা ৫০১টি প্রশ্নে মাপে।"))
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
        privacy = (t("A question you ask is sent to the model service to get the answers and is not saved by this "
                     "app. A Groq key you paste is used only for that call.",
                     "আপনার প্রশ্ন উত্তরের জন্য মডেল পরিষেবায় পাঠানো হয় এবং এই অ্যাপ তা সংরক্ষণ করে না। আপনার দেওয়া "
                     "Groq কী শুধু সেই কলেই ব্যবহার হয়।"))
        if ACCOUNTS_ON:
            privacy += " " + t("An optional account keeps only your username, name, role and language, with the "
                               "password hashed.",
                               "ঐচ্ছিক অ্যাকাউন্টে শুধু ইউজারনেম, নাম, ভূমিকা ও ভাষা থাকে; পাসওয়ার্ড হ্যাশ করে রাখা হয়।")
        st.markdown(privacy)
        st.markdown(f'<div class="sb-h">{esc(t("Test set", "পরীক্ষার সেট"))}</div>', unsafe_allow_html=True)
        st.markdown(t(f"{N_TEST} held-out questions, each asked in Bangla and in English.",
                      f"{N_TEST}টি আলাদা রাখা প্রশ্ন, প্রতিটি বাংলা ও ইংরেজিতে জিজ্ঞাসা করা।"))


mode = "dark" if st.context.theme.type == "dark" else "light"
st.logo(str(HERE / "brand" / f"logo_{mode}.svg"), size="large", icon_image=str(HERE / "brand" / f"logo_{mode}.svg"))
sidebar()
PAGES["test"] = st.Page(page_test, title=t("Test questions", "পরীক্ষার প্রশ্ন"), icon=":material/quiz:",
                        url_path="test", default=True)
PAGES["ask"] = st.Page(page_ask, title=t("Ask a question", "প্রশ্ন করুন"), icon=":material/chat:", url_path="ask")
PAGES["how"] = st.Page(page_how, title=t("How it works", "কীভাবে কাজ করে"), icon=":material/menu_book:", url_path="how")
if ACCOUNTS_ON:
    PAGES["account"] = st.Page(page_account, title=t("Account", "অ্যাকাউন্ট"), icon=":material/account_circle:",
                               url_path="account")
st.navigation(list(PAGES.values()), position="top").run()
SH.footer(BRAND, [
    esc(t("Research demo, not a clinical tool.", "গবেষণা ডেমো, চিকিৎসার সরঞ্জাম নয়।")),
    esc(t("Companion to the paper on certified abstention for Bangla medical questions (in preparation).",
          "বাংলা চিকিৎসা প্রশ্নে প্রত্যয়িত বিরতি বিষয়ক গবেষণাপত্রের সঙ্গী অ্যাপ (প্রস্তুতিতে)।"))])
