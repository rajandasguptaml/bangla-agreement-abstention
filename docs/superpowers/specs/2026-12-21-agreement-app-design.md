# Agreement abstention app: short design

Approved by the author on 2026-12-21: "go with your recommendation, both tabs", then "yes use gpt-oss-120b agreement rule" for the live tab.

## Intent

A public, working version of paper 5's method that reviewers and readers can try. It is built next to the paper and does not change the paper (the paper stays analysis-only, D1).

## Goals

- Tab 1, "Test questions": replay one of the held-out test questions of the primary split. Show the question in Bangla and English, all ten recorded answers (five models, two languages), and the decision of the selected rule at the selected target error (5, 10, 15 or 20%): the certified threshold, answer or abstain, and the correct answer. Rules: vote of all ten, vote of the five Bangla answers, vote of the five English answers, gpt-oss-120b Bangla and English agree, gpt-oss-120b Bangla confidence. Every rule and level comes from results/certified_primary.json; the app recomputes nothing that the paper reports.
- Tab 2, "Your question": a Bangla multiple-choice question with four options. gpt-oss-120b on Groq translates it to English, then answers both versions with the paper's prompts (conf_bn_v1, conf_en_v1; temperature 0, seed 0, 4,096 tokens, as in the calibration study). It answers only when the two letters match (rule S1 for gpt-oss-120b, certified at a 10% target on the test set). Otherwise it abstains.
- Bangla and English interface labels.

## Non-goals and anti-goals

- No ten-model vote in the live tab: Groq serves only gpt-oss-120b in the form the paper used (checked 2026-12-21).
- No free-text questions: agreement is only defined for a chosen letter.
- The app must never present a live answer as covered by the guarantee: live questions, and the translation step, are outside it. It must never be presented as a clinical tool.

## Constraints

- Keys only as environment variables or Hugging Face secrets, added by the author. Never written to a file. Default live path: the owner's Hugging Face credits (HF_TOKEN), routed to gpt-oss-120b on Groq; a visitor may paste their own Groq key, which is not counted against the daily cap and is never stored (added 2026-12-21, D6).
- A daily cap on live questions (each one costs three calls), set by an environment variable.
- Question text: BanglaMedQA licence unclear, MMedBench CC BY-NC 4.0. The text is read from data/questions.json (git-ignored, built from the calibration repository). The public deployment waits until the licence is resolved; the app works without the file (tab 1 then shows IDs only).
- Deployment to Hugging Face only on the author's go-ahead.

## Approaches

- A (chosen): Streamlit app in this repository under app/, reusing code/agreement.py and code/analyze.py, deployable as a Hugging Face Space.
- B: separate repository for the app. Rejected: duplicates the selector code, and one repository per paper is the rule.
- C: static HTML page from exported decisions. Rejected: no live tab.

## Left to the builder

Layout details, wording of the banner (shown to the author before deployment), the translation prompt, the cap's default.
