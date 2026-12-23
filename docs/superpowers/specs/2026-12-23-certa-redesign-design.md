# CERTA redesign: students first, research one click away

Approved by the user on 2026-12-23 ("yes start the CERTA redesign"), from the proposal of 2026-12-22.

## Intent

CERTA today is a demo for the paper: rule codes, a number box, a "Same?" table, a key field. Its idea is simple and useful to Bangla medical students preparing for MCQ exams: **ask in Bangla; CERTA answers only when its Bangla and English reasoning agree, and tells you how often that still goes wrong.** The redesign puts that idea first for students, and moves the evidence for reviewers and researchers to one page one click away.

Who it serves, in order: (1) Bangla medical students practising MCQs, (2) reviewers and editors of the paper, (3) researchers on low-resource-language AI. It must never present itself as a tool for patients or clinical decisions.

## Goals

- A home page that explains the idea in one screen with a short animation: two lanes (Bangla, English) fill with a letter, then merge into a green answer or split into an amber "not sure".
- Ask: the existing chat, with the answer shown as the same two lanes merging or splitting.
- Practise (replaces Test questions): a card game over the held-out test questions.
- For researchers (replaces How it works): three animated steps, the full results table, the replay explorer with the rule menu, method in plain words, privacy, paper and code links.

## Non-goals

- No new model calls, prompts, rules, thresholds or numbers. Every figure comes from `results/certified_primary.json` or the recorded study, as today.
- No rebuild outside Streamlit, no custom web components (approach A).
- No deployment in this work; deploying still needs the user's go-ahead.

## Anti-goals (a failure even if it works)

- Any wording that makes the guarantee sound like it covers a visitor's own questions, a single answer, or medical advice.
- Animation that runs when the device asks for reduced motion, or that is longer than 0.6 s or decorative only.
- Losing what works now: the 88 tests' behaviours (provider fallback, refunds, limits, language fix, no-data mode, sign-in switch), the privacy promises, the licence footer.

## Constraints

- Streamlit 1.68, existing `app/shell.py` frame (header, language switch, day/night, footer), `app/ui.css`.
- English is the default language; Bangla interface uses Bangla digits (`num`, `pct`) as now.
- Deployments may lack `data/answers.csv` and `data/questions.json` (licence check pending). Every page must render without them, saying what is missing and where to go instead.
- Bangla wording drafted by Claude needs a native check (already on the user's list).

## Approaches considered

- **A. Streamlit with CSS/SVG animation (picked by the user).** Keeps the tests, the Hugging Face plan and the live-question code. Each click redraws the page, so motion is CSS keyframes that play when an element appears.
- B. Streamlit plus one custom component for lanes and cards: smoother, more code and a build step.
- C. Rebuild as a custom website: most polished, but a rebuild with new tests and a harder deploy.

## The design, as approved

### Pages and navigation

Top navigation, in this order: **Home** (default, url `/`), **Ask** (`/ask`), **Practise** (`/practise`), **For researchers** (`/research`), Account (only when `ACCOUNTS=on`). The old `/how` and `/test` URLs are dropped (the app is not deployed, so there are no outside links to keep).

### Home

- One line: "A medical MCQ helper in Bangla that answers only when it is sure, and tells you when it isn't."
- The lanes animation, looping slowly through two recorded-style examples written for the demo (one agree, one disagree), not dataset questions: question, Bangla lane fills with a letter, English lane fills, then merge (green "Answer: B") or split (amber "Not sure").
- Two big buttons: Ask, Practise. A small text link: For researchers.
- The promise line from results: "On exam questions like our test set, it is wrong at most 10% of the times it answers (with 90% confidence). Measured on 501 unseen questions: 4.8% wrong, answering 92 in 100." Numbers read from `RES` for `S1_OssL` at 0.10, never typed in.
- One calm line: research demo, not medical advice.

### Ask

- Chat, example button, clear button and free-question counter stay.
- The big warning box becomes one calm line under the title, plus "Not medical advice. The guarantee does not cover your own questions." on every answer.
- The answer shows the two lanes (Bangla letter, English letter) merging into a green tile with the option text, or splitting into an amber "Not sure: the Bangla and English answers differ. Check your textbook."
- The key field moves into a small **Settings** popover next to the buttons; when the site has no owner key the popover's label says a key is needed and the chat explains it, as now.

### Practise (replaces Test questions)

- A round is 10 cards drawn at random, without repeats, from the held-out test questions that have question text.
- Each card: the question (Bangla by default, a switch shows the English version) and four answer buttons A-D.
- After the student picks: the card flips (CSS) to show CERTA's recorded decision under the live rule (`S1_OssL`, 10% target): answered with letter, or "Not sure"; then the correct answer, and whether the student and CERTA were right.
- A running score: "You 7/10 · CERTA answered 6, all correct, held back 4".
- "Next card"; after card 10 a summary and "New round".
- One sentence teaching the point: CERTA holding back is the signal to check the textbook.
- Without question text (no data or no `questions.json`): an info message and links to Ask and For researchers.

### For researchers (replaces How it works)

- Three animated steps: translate, compare, certify, one sentence each.
- The guarantee in full (the current `GUARANTEE` text), the limits, the results table for every rule and target (current `results_table`).
- **Explore the test questions**: the current Test page body (rule menu, target, question number, random, decision tile, the per-model "Same?" table) moved here unchanged in behaviour.
- Privacy and the paper/code note.

### Keep, remove, change

| Keep | Remove from the student pages | Change |
|---|---|---|
| Chat, example, free-question counter | Rule menu and rule codes (now only on For researchers) | Warning box becomes one calm line, plus a not-medical-advice note on every answer |
| Language switch, day/night, Bangla font | Question-number box and shuffle (Practise deals cards) | Key field moves into a Settings popover |
| Licence footer, privacy note, no-data mode, per-visitor limit, refund on failure | "Same?" table (the lanes show it) | Numbers in Bangla digits in the Bangla interface, as now |

### Animation rules

0.3 to 0.6 s, CSS keyframes only, used only for lanes filling, merging or splitting, cards flipping, and the three steps. All animation off under `prefers-reduced-motion: reduce`. Colours: green for answered and correct, amber for not sure, red for wrong, matching the existing tile colours.

## Left to the builder

- Exact CSS class names, keyframe timings within the rules, layout widths for phones.
- Splitting `streamlit_app.py` into page modules if it grows past easy reading.

## Calls made by Claude (for the user to check)

- 10 cards per round; Practise uses only the live rule at 10%.
- Practise shows the Bangla question first even when the interface is English.
- The two home-page examples are written for the demo, not taken from the dataset (licence pending).
- `/test` and `/how` URLs are dropped rather than redirected.
- Builder check done by Claude reading the document as the builder, not by a separate reviewer, to save time.
