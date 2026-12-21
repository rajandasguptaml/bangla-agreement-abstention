"""Agreement abstention app: recorded test questions, and a live Bangla question through gpt-oss-120b.

Run: streamlit run app/streamlit_app.py
Environment: HF_TOKEN (default: live questions paid from the owner's Hugging Face credits) or GROQ_API_KEY
(owner's Groq key); visitors can paste their own Groq key instead (not counted, never stored). DAILY_LIMIT (live questions per UTC day,
default 30), COUNTER_PATH (file holding the day's count; default in the system temp folder).
"""
import os
import random
import sys
import tempfile
from pathlib import Path

import streamlit as st

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from app import core as C  # noqa: E402

st.set_page_config(page_title="Answer or abstain", page_icon="⚖️", layout="wide")

lang = st.sidebar.radio("Language / ভাষা", ["English", "বাংলা"], horizontal=True)
BN = lang == "বাংলা"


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

st.title(t("Answer or abstain: agreement checks for Bangla medical questions",
           "উত্তর দেবে, না বিরত থাকবে: বাংলা চিকিৎসা প্রশ্নে উত্তরের মিল যাচাই"))
st.warning(t("Research demo, not a clinical tool. Do not use it for diagnosis, treatment or any medical decision.",
             "এটি একটি গবেষণা ডেমো, চিকিৎসার সরঞ্জাম নয়। রোগনির্ণয়, চিকিৎসা বা কোনো চিকিৎসা-সিদ্ধান্তে এটি ব্যবহার করবেন না।"),
           icon="⚠️")
st.caption(t("Companion to the paper on certified abstention for Bangla medical questions (in preparation). "
             "The guarantee: with probability at least 90% over the choice of the 500 calibration questions, "
             "the error rate among the questions a rule answers is at most the chosen target.",
             "বাংলা চিকিৎসা প্রশ্নে প্রত্যয়িত বিরতি বিষয়ক গবেষণাপত্রের সঙ্গী অ্যাপ (প্রস্তুতিতে)। নিশ্চয়তা: ৫০০টি "
             "ক্যালিব্রেশন প্রশ্ন বাছাইয়ের ওপর অন্তত ৯০% সম্ভাবনায়, একটি নিয়ম যেসব প্রশ্নের উত্তর দেয় তাদের ভুলের হার "
             "নির্বাচিত লক্ষ্যের বেশি নয়।"))

tab1, tab2 = st.tabs([t("Test questions", "পরীক্ষার প্রশ্ন"), t("Your question", "আপনার প্রশ্ন")])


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


def show_item(item):
    st.markdown(f"**{item['question']}**")
    st.markdown("\n".join(f"- **{k}.** {item[k]}" for k in "ABCD"))


with tab1:
    c1, c2, c3 = st.columns([3, 2, 2])
    key = c1.selectbox(t("Rule", "নিয়ম"), list(C.RULES), format_func=lambda k: C.RULES[k][1 if BN else 0])
    alpha = c2.select_slider(t("Target error", "লক্ষ্য ভুলের হার"), options=C.ALPHAS, value=0.10,
                             format_func=lambda a: f"{a:.0%}")
    if "q" not in st.session_state:
        st.session_state.q = 1
    if c3.button(t("Random question", "এলোমেলো প্রশ্ন")):
        st.session_state.q = random.randint(1, N_TEST)
    qn = c3.number_input(t(f"Test question (1-{N_TEST})", f"পরীক্ষার প্রশ্ন (১-{N_TEST})"), 1, N_TEST, key="q")

    certified, level = C.rule_level(S, key, alpha)
    st.info(rule_sentence(key, certified, level))
    r = S.rules[key][str(alpha)]
    if certified:
        err = r["test_error"]
        st.caption(t(f"On the {N_TEST} held-out test questions this rule answered {r['test_coverage']:.1%}, "
                     f"and {err:.1%} of those answers were wrong.",
                     f"{N_TEST}টি আলাদা রাখা পরীক্ষার প্রশ্নে নিয়মটি {r['test_coverage']:.1%} প্রশ্নের উত্তর দিয়েছে, "
                     f"যার {err:.1%} ভুল।"))

    i = int(S.test[qn - 1])
    qid = S.w.index[i]
    d = C.decide(S, key, alpha, i)
    left, right = st.columns(2)
    q = S.questions.get(qid)
    with left:
        st.subheader(t("Question", "প্রশ্ন") + f" · {qid}")
        if q:
            show_item(q["bn"])
            with st.expander(t("English version", "ইংরেজি সংস্করণ")):
                show_item(q["en"])
        else:
            st.caption(t("Question text is not included in this deployment while the dataset licences are checked.",
                         "ডেটাসেটের লাইসেন্স যাচাই চলায় এই সংস্করণে প্রশ্নের লেখা রাখা হয়নি।"))
    with right:
        st.subheader(t("Decision", "সিদ্ধান্ত"))
        if d["answered"]:
            verdict = t("correct", "সঠিক") if d["correct"] else t("wrong", "ভুল")
            (st.success if d["correct"] else st.error)(
                t(f"Answers **{d['answer']}**, which is {verdict}.", f"উত্তর **{d['answer']}**, যা {verdict}।"))
        else:
            st.warning(t("Abstains: no answer is given.", "বিরত: কোনো উত্তর দেওয়া হয়নি।"))
        st.caption(t(f"Correct answer: {d['gold']}", f"সঠিক উত্তর: {d['gold']}"))
        rows = {}
        for v in C.voters(S, i):
            cell = (v["answer"] or "—") + (f" ({v['conf']:g})" if v["conf"] is not None else "")
            rows.setdefault(v["model"], {})[t("Bangla", "বাংলা") if v["lang"] == "bn" else t("English", "ইংরেজি")] = cell
        st.table([{t("Model", "মডেল"): m, **c} for m, c in rows.items()])
        st.caption(t("Letter given, with stated confidence (0-100). A dash means the reply could not be read.",
                     "দেওয়া অক্ষর, বন্ধনীতে জানানো আত্মবিশ্বাস (০-১০০)। ড্যাশ মানে উত্তরটি পড়া যায়নি।"))

with tab2:
    live = S.rules[C.LIVE_RULE][str(C.LIVE_ALPHA)]
    st.markdown(t(
        f"gpt-oss-120b translates your question to English, answers it in Bangla and in English, and gives an answer "
        f"only when the two letters match. On the {N_TEST} test questions this rule answered {live['test_coverage']:.1%} "
        f"of questions with {live['test_error']:.1%} wrong (certified at a 10% target).",
        f"gpt-oss-120b আপনার প্রশ্ন ইংরেজিতে অনুবাদ করে, বাংলা ও ইংরেজি দুই ভাষায় উত্তর দেয়, এবং দুটি অক্ষর মিললেই "
        f"কেবল উত্তর দেয়। {N_TEST}টি পরীক্ষার প্রশ্নে এই নিয়ম {live['test_coverage']:.1%} প্রশ্নের উত্তর দিয়েছে, "
        f"যার {live['test_error']:.1%} ভুল (১০% লক্ষ্যে প্রত্যয়িত)।"))
    st.error(t("The guarantee does not cover this tab. It was shown for exam questions like the test set, whose English "
               "versions were written by people; here the English version is a machine translation of your question.",
               "এই ট্যাবে নিশ্চয়তা প্রযোজ্য নয়। নিশ্চয়তা দেখানো হয়েছে পরীক্ষার প্রশ্নের মতো প্রশ্নের জন্য, যাদের ইংরেজি "
               "সংস্করণ মানুষের লেখা; এখানে ইংরেজি সংস্করণটি আপনার প্রশ্নের যন্ত্র-অনুবাদ।"), icon="🚫")

    owner_key, owner_backend = C.owner_from_env(os.environ)
    cnt = counter()
    if owner_key:
        st.caption(t(f"Free live questions left today on this site's credits: {cnt.remaining()}. "
                     "Or paste your own Groq key below: it is not counted, and you can get one free at console.groq.com.",
                     f"এই সাইটের ক্রেডিটে আজ বাকি বিনামূল্যের লাইভ প্রশ্ন: {cnt.remaining()}। অথবা নিচে নিজের Groq কী দিন: "
                     "সেটি গণনা হবে না, console.groq.com থেকে বিনামূল্যে পাওয়া যায়।"))
    else:
        st.info(t("This site has no model credits. Paste your own Groq key below to ask (free at console.groq.com).",
                  "এই সাইটে কোনো মডেল-ক্রেডিট নেই। প্রশ্ন করতে নিচে নিজের Groq কী দিন (console.groq.com থেকে বিনামূল্যে)।"))

    with st.form("live"):
        question = st.text_area(t("Question (Bangla)", "প্রশ্ন (বাংলায়)"), height=120)
        cols = st.columns(2)
        opts = {k: cols[n % 2].text_input(t(f"Option {k}", f"বিকল্প {k}"), key=f"opt{k}") for n, k in enumerate("ABCD")}
        visitor_key = st.text_input(t("Your Groq API key (optional)", "আপনার Groq API কী (ঐচ্ছিক)"), type="password",
                                    help=t("Used only to send this question to gpt-oss-120b on Groq. It is not saved, "
                                           "logged or shown, and it is gone when you close the page.",
                                           "শুধু এই প্রশ্নটি Groq-এর gpt-oss-120b-এ পাঠাতে ব্যবহার হয়। এটি সংরক্ষণ, লগ বা "
                                           "প্রদর্শন করা হয় না; পাতা বন্ধ করলে মুছে যায়।"))
        go = st.form_submit_button(t("Ask", "জিজ্ঞাসা করুন"))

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
                    st.success(t(f"Answers **{res['answer']}** (Bangla and English agree).",
                                 f"উত্তর **{res['answer']}** (বাংলা ও ইংরেজি উত্তর এক)।"))
                else:
                    st.warning(t("Abstains: the Bangla and English answers differ, or one could not be read.",
                                 "বিরত: বাংলা ও ইংরেজি উত্তর আলাদা, অথবা একটি পড়া যায়নি।"))
                fmt = lambda a: (a[0] or "—") + (f" ({a[1]:g})" if a[1] is not None else "")  # noqa: E731
                st.table([{t("Language", "ভাষা"): t("Bangla", "বাংলা"), t("Answer (confidence)", "উত্তর (আত্মবিশ্বাস)"): fmt(res["bn"])},
                          {t("Language", "ভাষা"): t("English", "ইংরেজি"), t("Answer (confidence)", "উত্তর (আত্মবিশ্বাস)"): fmt(res["en"])}])
                with st.expander(t("Machine translation used for the English answer", "ইংরেজি উত্তরের জন্য ব্যবহৃত যন্ত্র-অনুবাদ")):
                    show_item(res["en_item"])
