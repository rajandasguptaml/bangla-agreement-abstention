# Design: answer only when the languages agree (paper 5)

Approved by the author on 2026-12-21 ("go with your recommendations for both and start"): approach A (analysis only, no chat demo), working title and target journal as below.

## Intent

The companion calibration study (D:\bangla-med-calibration) found that large language models state almost the same confidence in Bangla as in English while answering less accurately in Bangla, so stated confidence cannot tell a user which Bangla answers to trust. This paper tests a different signal: agreement. Every paired question exists in Bangla and English, so a system can answer only when a model's Bangla and English answers agree, or when several models agree, and refer the user to a clinician otherwise. A Clopper-Pearson bound on a calibration set then guarantees, with probability at least 1 - delta, that the error rate among answered questions is at most the bound.

Working title: "Answer only when the languages agree: cross-lingual and cross-model abstention with a finite-sample error guarantee for Bangla medical question answering". Target: JMIR AI (alternative: Artificial Intelligence in Medicine). Author: Rajan Das Gupta (sole author unless the author adds co-authors).

## Goals

- Measure how well agreement selects correct answers, against stated confidence and token probability, for the five models.
- Certify abstention rules with a finite-sample error guarantee and report the coverage each rule keeps at each guaranteed error level.
- Report the Bangla abstention cost: how many more questions a Bangla-only system must refuse than an English one for the same guaranteed error rate, and how much of that cost translation-assisted agreement recovers.

## Non-goals

- No new model calls. Everything comes from the existing forced-answer runs.
- No chat demo (approach B was not chosen).
- No claim that an ensemble raises accuracy: the feasibility check showed majority voting did not beat the best single model.

## Anti-goals

- Choosing rules, thresholds or the error levels after looking at test results.
- Presenting the guarantee as valid for patients' questions: it covers the exam-question population only.

## Analysis plan, fixed before any result is computed (my calls, recorded here as the pre-specification)

- Data: forced-answer prompt (conf_bn_v1 / conf_en_v1), paired set of 1,001 questions, five models: Llama 3.1 8B, Gemma 3 12B, Qwen 3.8 27B (own run), gpt-oss-20b (own run), gpt-oss-120b (API). First valid record per question, as in the calibration study. A parse failure counts as a wrong answer and as a disagreement.
- Selectors, each giving an integer agreement score or a fixed yes/no rule:
  - S1 same model, Bangla answer = English answer (one fixed rule per model);
  - S2 number of the five models agreeing with the plurality answer in Bangla (score 1 to 5), answer = Bangla plurality;
  - S3 the same in English (reference, as if the question were asked in English);
  - S4 number of the ten voters (five models x two languages) agreeing with the plurality (score 1 to 10);
  - baselines on the same machinery: stated confidence of each model in Bangla, thresholds 50, 60, 70, 80, 90, 95, 100; token probability (four models we ran ourselves), thresholds 0.5, 0.6, 0.7, 0.8, 0.9, 0.95, 0.99.
  - Ties in the plurality are broken by the vote of the most accurate model on the calibration half; this uses calibration labels only.
- Guarantee: one-sided Clopper-Pearson at delta = 0.10. Fixed rules use Theorem 1; threshold choice uses the fixed-sequence procedure (Theorem 2b), testing from the strictest level down. Error levels reported: alpha = 0.05, 0.10, 0.15, 0.20.
- Protocol: primary = one fixed split, seed 20261221, 500 calibration and 501 test questions; summary = 1,000 random 500/501 splits, reporting median coverage and test error, the share of splits with a certified rule, and the share of splits where the chosen rule's error on all 1,001 questions exceeds alpha.
- Selection quality without the guarantee: AUROC of each score for correctness, and accuracy at matched coverage.
- Bangla abstention cost at each alpha: coverage(S3, English) - coverage(best Bangla-only selector among S2 and Bangla stated confidence); recovered by translation: coverage(S1 or S4) - coverage(best Bangla-only selector).
- Deployment settings named in the paper: Bangla-only (S2, Bangla confidence), translation-assisted (S1, S4), English reference (S3).

## Constraints

- Reads the calibration study's run files read-only; never writes there.
- Derived data released as question ids and per-model answer letters only after the licence check (BanglaMedQA card CC BY-SA 4.0, MMedBench CC BY-NC 4.0). Until then data/ is not committed.
- Standalone repository in the BRAINS style (one repo per paper). Every number in the paper comes from a file in results/ through generated macros.
- References: search queries and candidates for the author; no citation from memory.

## Approaches considered

- A (chosen): analysis only, about 2 weeks.
- B: A plus a Bangla chat demo that translates, asks both versions and answers on agreement; +1 week, limited to about 100 questions a day per model on Groq's free tier.
- C: pool the abstention-prompt runs as an extra signal; rejected because gpt-oss-120b has no abstention runs (paper 1, D103).

## Left to the builder

Code layout, test design, figure styling, LaTeX template choice.
