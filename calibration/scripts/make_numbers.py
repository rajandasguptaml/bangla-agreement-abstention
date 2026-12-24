"""Stage 10 support: turn result files into LaTeX macros, so no number is typed into the paper.

1. Copies the stage 1 and stage 2 reports from data/processed into results/ (every number in
   the paper must trace to results/).
2. Writes ../paper/generated/numbers.tex with one \\newcommand per number, each followed by a
   comment naming the file and key it came from.

Usage: python -I scripts/make_numbers.py
"""
import io
import json
import sys
from pathlib import Path

sys.stdout = io.TextIOWrapper(sys.stdout.buffer, encoding="utf-8")
ROOT = Path(__file__).resolve().parents[1]
RES, PROC = ROOT / "results", ROOT / "data" / "processed"
load = lambda p: json.loads(Path(p).read_text(encoding="utf-8"))

# ---- 1. audit and pairing reports into results/ ------------------------------------------
s1, s2, sets = load(PROC / "stage1_report.json"), load(PROC / "stage2_pairing_report.json"), load(PROC / "analysis_sets.json")
audit = {"source": "data/processed/stage1_report.json and analysis_sets.json", **s1,
         "analysis_set_sizes": {k: len(v) for k, v in sets.items()}}
(RES / "stage1_audit.json").write_text(json.dumps(audit, ensure_ascii=False, indent=1), encoding="utf-8")
(RES / "stage2_pairing.json").write_text(json.dumps({"source": "data/processed/stage2_pairing_report.json", **s2},
                                                    ensure_ascii=False, indent=1), encoding="utf-8")

# ---- 2. macros -----------------------------------------------------------------------------
macros = []


def add(name, value, src):
    assert name.isalpha(), name
    if isinstance(value, float):
        value = f"{value:.2f}"
    elif isinstance(value, int):
        value = f"{value:,}".replace(",", "{,}")
    macros.append((name, value, src))


a, bq, bm = "stage1_audit.json", audit["banglamedqa"], audit["banglammedbench"]
add("MedqaRawRows", bq["raw_rows"], f"{a}: banglamedqa.raw_rows")
add("MedqaDistinct", bq["distinct_items_question_plus_options"], f"{a}: banglamedqa.distinct_items_question_plus_options")
add("MedqaRepeatRows", bq["flag_counts"]["duplicate_of_earlier_row"], f"{a}: banglamedqa.flag_counts.duplicate_of_earlier_row")
add("MedqaUnscorable", len(bq["flagged_ids_blocking"]), f"{a}: len(banglamedqa.flagged_ids_blocking)")
add("MedqaScorableWithRepeats", bq["rows_scorable_duplicates_kept"], f"{a}: banglamedqa.rows_scorable_duplicates_kept")
add("MedqaMain", audit["analysis_set_sizes"]["banglamedqa_main"], f"{a}: analysis_set_sizes.banglamedqa_main")
add("MmbFileRows", bm["raw_file_rows"], f"{a}: banglammedbench.raw_file_rows")
add("MmbEmbeddedCopyRows", bm["rows_before_embedded_header_copy_of_banglamedqa"],
    f"{a}: banglammedbench.rows_before_embedded_header_copy_of_banglamedqa")
add("MmbRows", bm["raw_rows"], f"{a}: banglammedbench.raw_rows")
add("MmbUnscorable", len(bm["flagged_ids_blocking"]), f"{a}: len(banglammedbench.flagged_ids_blocking)")
add("MmbMain", audit["analysis_set_sizes"]["banglammedbench_main"], f"{a}: analysis_set_sizes.banglammedbench_main")
add("PairedMain", audit["analysis_set_sizes"]["paired_bn_en"], f"{a}: analysis_set_sizes.paired_bn_en")

p = "stage2_pairing.json"
add("EnPoolTest", s2["english_pool"]["Test"], f"{p}: english_pool.Test")
add("EnPoolTrain", s2["english_pool"]["Train"], f"{p}: english_pool.Train")
add("EnPool", s2["english_pool"]["Test"] + s2["english_pool"]["Train"], f"{p}: english_pool.Test + english_pool.Train")
add("PairsVerified", s2["verified_pairs"], f"{p}: verified_pairs")
add("PairsFromTrain", s2["verified_by_source_split"]["Train"], f"{p}: verified_by_source_split.Train")
add("PairsFromTest", s2["verified_by_source_split"]["Test"], f"{p}: verified_by_source_split.Test")
add("PairsTopOne", s2["verified_by_method"]["top1"], f"{p}: verified_by_method.top1")
add("PairsGapFill", s2["verified_by_method"]["gap_fill"], f"{p}: verified_by_method.gap_fill")
add("PairsUnmatched", s2["unmatched"], f"{p}: unmatched")
add("PairsOrderViolations", s2["train_order_check"]["order_violations"], f"{p}: train_order_check.order_violations")
add("PairsOptionChecks", s2["option_order_check"]["options_with_numbers_compared"], f"{p}: option_order_check.options_with_numbers_compared")

r3 = RES / "stage3_reproduction.json"
if r3.exists():
    d = load(r3)
    for key, pre in [("llama3.1:8b | stage3_zeroshot_bn__llama3.1-8b", "LocalZs"),
                     ("llama3.1:8b | stage3_zeroshot_bn__llama3.1-8b__cpu", "LocalZsRerun"),
                     ("openai/gpt-oss-120b | stage3_zeroshot_bn__gpt-oss-120b", "ApiZs")]:
        if key not in d:
            continue
        v, src = d[key], f"stage3_reproduction.json: [{key}]"
        add(pre + "Acc", v["main"]["accuracy_pct"], src + ".main.accuracy_pct")
        add(pre + "AccLo", v["main"]["ci95_pct"][0], src + ".main.ci95_pct[0]")
        add(pre + "AccHi", v["main"]["ci95_pct"][1], src + ".main.ci95_pct[1]")
        add(pre + "Correct", v["main"]["correct"], src + ".main.correct")
        add(pre + "AccRepeats", v["scorable_with_repeats"]["accuracy_pct"], src + ".scorable_with_repeats.accuracy_pct")
        add(pre + "ParseFail", v["main"]["parse_failures"], src + ".main.parse_failures")
        if "base_paper" in v:
            add(pre + "Base", v["base_paper"]["zero_shot_accuracy_pct"], src + ".base_paper.zero_shot_accuracy_pct")
r3b = RES / "stage3_run_agreement.json"
if r3b.exists():
    d = load(r3b)
    add("LocalRunsSame", d["same_answer"], "stage3_run_agreement.json: same_answer")
    add("LocalRunsCommon", d["n_common"], "stage3_run_agreement.json: n_common")
    add("LocalRunsAgreePct", d["agreement_pct"], "stage3_run_agreement.json: agreement_pct")

# ---- stage 6 results: one block of macros per COMPLETE run -------------------------------------
# Macro name = model prefix + question set (Mq BanglaMedQA, Pb translated Bangla, Pe English)
#            + prompt (F forced answer, K abstention allowed) + quantity.
MODEL_PREFIX = {"llama3.1:8b": "Local", "openai/gpt-oss-120b": "OssL", "openai/gpt-oss-20b": "OssS",
                "qwen/qwen3.8-27b": "Qwen",
                # open-weight models run by the authors on Kaggle (kaggle/models.json)
                "gpt-oss:20b": "KOss", "qwen3.8:27b": "KQwen", "gemma3:12b": "KGemma"}
pfmt = lambda p: "<0.001" if p < 0.001 else f"{p:.3f}"  # P values: never printed as 0.000
SET_PREFIX = {"banglamedqa": "Mq", "paired_bn": "Pb", "paired_en": "Pe"}
WORD = {"0": "Zero", "10": "Ten", "20": "Twenty", "30": "Thirty", "40": "Forty", "50": "Fifty",
        "60": "Sixty", "70": "Seventy", "80": "Eighty", "90": "Ninety", "100": "Hundred"}
dec = lambda x, k=3: f"{x:.{k}f}"
signed = lambda x: f"\\ensuremath{{{x:.2f}}}"  # typeset the minus sign properly
r6 = RES / "stage6_scores.json"
skipped = []
if r6.exists():
    for name, v in load(r6).items():
        if v["model"] not in MODEL_PREFIX or v["dataset"] not in SET_PREFIX:
            continue
        if not v["complete"]:
            skipped.append(name)
            continue
        pre = MODEL_PREFIX[v["model"]] + SET_PREFIX[v["dataset"]] + ("K" if v["allow_idk"] else "F")
        src = f"stage6_scores.json: [{name}]"
        add(pre + "N", v["n"], src + ".n")
        add(pre + "Acc", v["accuracy_pct"], src + ".accuracy_pct")
        add(pre + "AccLo", v["accuracy_ci95_pct"][0], src + ".accuracy_ci95_pct[0]")
        add(pre + "AccHi", v["accuracy_ci95_pct"][1], src + ".accuracy_ci95_pct[1]")
        add(pre + "ParseFail", v["parse_failures"], src + ".parse_failures")
        add(pre + "NCal", v["n_calibration"], src + ".n_calibration")
        add(pre + "AccCal", v["accuracy_on_calibration_set_pct"], src + ".accuracy_on_calibration_set_pct")
        add(pre + "Conf", v["mean_confidence_pct"], src + ".mean_confidence_pct")
        add(pre + "Ece", v["ece_pct"], src + ".ece_pct")
        add(pre + "EceLo", v["ece_ci95_pct"][0], src + ".ece_ci95_pct[0]")
        add(pre + "EceHi", v["ece_ci95_pct"][1], src + ".ece_ci95_pct[1]")
        add(pre + "Brier", dec(v["brier"]), src + ".brier")
        add(pre + "Auroc", dec(v["auroc"]), src + ".auroc")
        add(pre + "AurocLo", dec(v["auroc_ci95"][0]), src + ".auroc_ci95[0]")
        add(pre + "AurocHi", dec(v["auroc_ci95"][1]), src + ".auroc_ci95[1]")
        add(pre + "AccCovEighty", v["accuracy_at_coverage_pct"]["80"], src + ".accuracy_at_coverage_pct.80")
        add(pre + "AccCovFifty", v["accuracy_at_coverage_pct"]["50"], src + ".accuracy_at_coverage_pct.50")
        add(pre + "WrongHigh", v["wrong_with_confidence_90_plus"], src + ".wrong_with_confidence_90_plus")
        add(pre + "WrongHighPct", v["share_of_wrong_answers_with_confidence_90_plus_pct"],
            src + ".share_of_wrong_answers_with_confidence_90_plus_pct")
        cv = v["confidence_value_counts"]
        add(pre + "ConfDistinct", len(cv), src + ".len(confidence_value_counts)")
        if len(cv) <= 4 and all(k in WORD for k in cv):
            for k, n_ in cv.items():
                add(pre + "ConfAt" + WORD[k], n_, src + f".confidence_value_counts.{k}")
        if v["allow_idk"]:
            add(pre + "Abstain", v["abstention_rate_pct"], src + ".abstention_rate_pct")
            add(pre + "AccAnswered", v["accuracy_on_answered_pct"], src + ".accuracy_on_answered_pct")
            w = v.get("vs_forced_run", {})
            if "same_parsed_answer" in w:
                s = src + ".vs_forced_run"
                add(pre + "VsNCommon", w["n_common"], s + ".n_common")
                add(pre + "VsSame", w["same_parsed_answer"], s + ".same_parsed_answer")
                add(pre + "VsForcedOnly", w["correct_forced_only"], s + ".correct_forced_only")
                add(pre + "VsIdkOnly", w["correct_idk_only"], s + ".correct_idk_only")
                add(pre + "VsAccDiff", signed(w["accuracy_diff_idk_minus_forced_pts"]), s + ".accuracy_diff_idk_minus_forced_pts")
                add(pre + "VsAccDiffLo", signed(w["accuracy_diff_ci95_pts"][0]), s + ".accuracy_diff_ci95_pts[0]")
                add(pre + "VsAccDiffHi", signed(w["accuracy_diff_ci95_pts"][1]), s + ".accuracy_diff_ci95_pts[1]")
                add(pre + "VsMcNemarP", pfmt(w["mcnemar_exact_p"]), s + ".mcnemar_exact_p")
                add(pre + "VsNConf", w["n_both_confidences"], s + ".n_both_confidences")
                add(pre + "VsConfLower", w["confidence_lower_under_idk"], s + ".confidence_lower_under_idk")
                add(pre + "VsConfHigher", w["confidence_higher_under_idk"], s + ".confidence_higher_under_idk")
                add(pre + "VsConfEqual", w["confidence_equal"], s + ".confidence_equal")
                add(pre + "VsConfDiff", signed(w["mean_confidence_diff_idk_minus_forced_pts"]), s + ".mean_confidence_diff_idk_minus_forced_pts")
                add(pre + "VsConfDiffLo", signed(w["mean_confidence_diff_ci95_pts"][0]), s + ".mean_confidence_diff_ci95_pts[0]")
                add(pre + "VsConfDiffHi", signed(w["mean_confidence_diff_ci95_pts"][1]), s + ".mean_confidence_diff_ci95_pts[1]")

# ---- stage 7: Bangla vs English on the paired questions, one block per COMPLETE model ---------
# Macro name = model prefix + "Gap" + quantity. Differences are Bangla minus English.
r7 = RES / "stage7_language_gap.json"
if r7.exists():
    for tag, g in load(r7).items():
        if g.get("model") not in MODEL_PREFIX or "ece" not in g:
            continue
        if not g["complete"]:
            skipped.append(f"language gap: {tag}")
            continue
        pre, src = MODEL_PREFIX[g["model"]] + "Gap", f"stage7_language_gap.json: [{tag}]"
        acc = g["accuracy"]
        add(pre + "N", g["n_both_languages"], src + ".n_both_languages")
        add(pre + "ParseFailBn", g["parse_failures_bn"], src + ".parse_failures_bn")
        add(pre + "ParseFailEn", g["parse_failures_en"], src + ".parse_failures_en")
        add(pre + "AccBn", acc["bn_pct"], src + ".accuracy.bn_pct")
        add(pre + "AccEn", acc["en_pct"], src + ".accuracy.en_pct")
        add(pre + "AccDiff", signed(acc["diff_bn_minus_en_pts"]), src + ".accuracy.diff_bn_minus_en_pts")
        add(pre + "AccDiffLo", signed(acc["diff_ci95_pts"][0]), src + ".accuracy.diff_ci95_pts[0]")
        add(pre + "AccDiffHi", signed(acc["diff_ci95_pts"][1]), src + ".accuracy.diff_ci95_pts[1]")
        add(pre + "AccP", pfmt(acc["mcnemar_exact_p"]), src + ".accuracy.mcnemar_exact_p")
        add(pre + "BothCorrect", acc["both_correct"], src + ".accuracy.both_correct")
        add(pre + "BothWrong", acc["both_wrong"], src + ".accuracy.both_wrong")
        add(pre + "BnOnly", acc["correct_bn_only"], src + ".accuracy.correct_bn_only")
        add(pre + "EnOnly", acc["correct_en_only"], src + ".accuracy.correct_en_only")
        add(pre + "NCal", g["n_calibration_pairs"], src + ".n_calibration_pairs")
        for key, nm, fmt in [("ece", "Ece", None), ("mean_confidence", "Conf", None),
                             ("overconfidence", "Over", None), ("brier", "Brier", 3), ("auroc", "Auroc", 3)]:
            q = g[key]
            f_ = (lambda x: dec(x, fmt)) if fmt else (lambda x: x)
            fs = (lambda x: f"\\ensuremath{{{x:.{fmt}f}}}") if fmt else signed
            add(pre + nm + "Bn", f_(q["bn"]), src + f".{key}.bn")
            add(pre + nm + "En", f_(q["en"]), src + f".{key}.en")
            add(pre + nm + "Diff", fs(q["diff_bn_minus_en"]), src + f".{key}.diff_bn_minus_en")
            add(pre + nm + "DiffLo", fs(q["diff_ci95"][0]), src + f".{key}.diff_ci95[0]")
            add(pre + nm + "DiffHi", fs(q["diff_ci95"][1]), src + f".{key}.diff_ci95[1]")
        k = g["given_correct_in_english"]
        s = src + ".given_correct_in_english"
        add(pre + "KnownN", k["n"], s + ".n")
        add(pre + "KnownBnAcc", k["bn_accuracy_pct"], s + ".bn_accuracy_pct")
        add(pre + "KnownWrong", k["n_wrong_in_bn"], s + ".n_wrong_in_bn")
        if k["mean_bn_confidence_when_wrong_pct"] is not None:
            add(pre + "KnownWrongConf", k["mean_bn_confidence_when_wrong_pct"], s + ".mean_bn_confidence_when_wrong_pct")
            add(pre + "KnownWrongEnConf", k["mean_en_confidence_on_same_questions_pct"], s + ".mean_en_confidence_on_same_questions_pct")
        add(pre + "KnownWrongHigh", k["wrong_in_bn_with_confidence_90_plus"], s + ".wrong_in_bn_with_confidence_90_plus")
        sh = g["per_question_confidence_shift_bn_minus_en_pts"]
        s = src + ".per_question_confidence_shift_bn_minus_en_pts"
        add(pre + "ShiftMean", signed(sh["mean"]), s + ".mean")
        add(pre + "ShiftLower", sh["share_lower_in_bn_pct"], s + ".share_lower_in_bn_pct")
        add(pre + "ShiftEqual", sh["share_equal_pct"], s + ".share_equal_pct")
        add(pre + "ShiftHigher", sh["share_higher_in_bn_pct"], s + ".share_higher_in_bn_pct")
        ab = g.get("abstention")
        if ab:
            s = src + ".abstention"
            add(pre + "AbstN", ab["n_both_languages"], s + ".n_both_languages")
            add(pre + "AbstBn", ab["bn_rate_pct"], s + ".bn_rate_pct")
            add(pre + "AbstEn", ab["en_rate_pct"], s + ".en_rate_pct")
            add(pre + "AbstAccBn", ab["bn_accuracy_on_answered_pct"], s + ".bn_accuracy_on_answered_pct")
            add(pre + "AbstAccEn", ab["en_accuracy_on_answered_pct"], s + ".en_accuracy_on_answered_pct")

# ---- stage 6b: post hoc recalibration (complete forced-answer runs only) -----------------------
# Per run: run prefix + "Rec..." (isotonic, cross-validated), "ValEce" (one value per stated
# confidence), "RecConstBrier" (uninformative constant). Across languages: model prefix + "Xfer"
# + EnBn / BnEn / NatTr (native Bangla map applied to translated Bangla).
rr = RES / "stage6b_recalibration.json"
if rr.exists():
    d = load(rr)
    for name, v in d["runs"].items():
        if v["model"] not in MODEL_PREFIX or v["dataset"] not in SET_PREFIX:
            continue
        pre, src = MODEL_PREFIX[v["model"]] + SET_PREFIX[v["dataset"]] + "F", f"stage6b_recalibration.json: runs[{name}]"
        i = v["isotonic_cv"]
        add(pre + "RecConf", i["mean_confidence_pct"], src + ".isotonic_cv.mean_confidence_pct")
        add(pre + "RecEce", i["ece_pct"], src + ".isotonic_cv.ece_pct")
        add(pre + "RecEceLo", i["ece_ci95_pct"][0], src + ".isotonic_cv.ece_ci95_pct[0]")
        add(pre + "RecEceHi", i["ece_ci95_pct"][1], src + ".isotonic_cv.ece_ci95_pct[1]")
        add(pre + "RecBrier", dec(i["brier"]), src + ".isotonic_cv.brier")
        add(pre + "RecAuroc", dec(i["auroc"]), src + ".isotonic_cv.auroc")
        add(pre + "RecCovFifty", i["accuracy_at_coverage_50_pct"], src + ".isotonic_cv.accuracy_at_coverage_50_pct")
        add(pre + "ValEce", v["by_value_cv"]["ece_pct"], src + ".by_value_cv.ece_pct")
        add(pre + "RecConstBrier", dec(v["constant_cv"]["brier"]), src + ".constant_cv.brier")
    add("RecFolds", d["settings"]["folds"], "stage6b_recalibration.json: settings.folds")
    for tag, t in d["transfer"].items():
        if t.get("model") not in MODEL_PREFIX:
            continue
        for key, nm in (("en_to_bn", "EnBn"), ("bn_to_en", "BnEn"), ("native_bn_to_translated_bn", "NatTr")):
            if key not in t:
                continue
            pre, src = MODEL_PREFIX[t["model"]] + "Xfer" + nm, f"stage6b_recalibration.json: transfer[{tag}].{key}"
            x = t[key]["target_after_transfer"]
            add(pre + "Ece", x["ece_pct"], src + ".target_after_transfer.ece_pct")
            add(pre + "EceLo", x["ece_ci95_pct"][0], src + ".target_after_transfer.ece_ci95_pct[0]")
            add(pre + "EceHi", x["ece_ci95_pct"][1], src + ".target_after_transfer.ece_ci95_pct[1]")
            add(pre + "Conf", x["mean_confidence_pct"], src + ".target_after_transfer.mean_confidence_pct")
            add(pre + "Brier", dec(x["brier"]), src + ".target_after_transfer.brier")
            add(pre + "Acc", t[key]["target_accuracy_pct"], src + ".target_accuracy_pct")
            add(pre + "StatedEce", t[key]["target_stated"]["ece_pct"], src + ".target_stated.ece_pct")

# ---- stage 6c: token probability as a second confidence measure -------------------------------
# <Model>Tok + question set (Mq/Pb/Pe) + quantity; "St" = the confidence stated in the same replies.
# <Model>TokGap... = Bangla versus English on the paired questions. Only complete runs get macros.
# LocalTok... is the locally run model (a second run); KGemmaTok..., KOssTok... and KQwenTok... are
# the models run on Kaggle, whose token probabilities come from the same replies as the main runs
# (so they have no "Rep..." macros).
rt = RES / "stage6c_token_probability.json"


def tok_macros(d, base, srcbase, label=""):
    for key, sp in (("banglamedqa", "Mq"), ("paired_bn", "Pb"), ("paired_en", "Pe")):
        v = d.get(key)
        if not v:
            continue
        if not v["complete"]:
            skipped.append(f"token probability{label}: {key}")
            continue
        pre, src = base + sp, f"{srcbase}[{key}]"
        tp, st = v["token_probability"], v["stated_confidence_same_replies"]
        add(pre + "N", v["n_with_token_probability"], src + ".n_with_token_probability")
        add(pre + "Acc", v["accuracy_on_scored_replies_pct"], src + ".accuracy_on_scored_replies_pct")
        add(pre + "TopPct", v["chosen_letter_is_most_probable_pct"], src + ".chosen_letter_is_most_probable_pct")
        for q, nm in ((tp, ""), (st, "St")):
            s = src + (".token_probability" if nm == "" else ".stated_confidence_same_replies")
            add(pre + nm + "Mean", q["mean_pct"], s + ".mean_pct")
            add(pre + nm + "Ece", q["ece_pct"], s + ".ece_pct")
            add(pre + nm + "EceLo", q["ece_ci95_pct"][0], s + ".ece_ci95_pct[0]")
            add(pre + nm + "EceHi", q["ece_ci95_pct"][1], s + ".ece_ci95_pct[1]")
            add(pre + nm + "Brier", dec(q["brier"]), s + ".brier")
            add(pre + nm + "Auroc", dec(q["auroc"]), s + ".auroc")
            add(pre + nm + "AurocLo", dec(q["auroc_ci95"][0]), s + ".auroc_ci95[0]")
            add(pre + nm + "AurocHi", dec(q["auroc_ci95"][1]), s + ".auroc_ci95[1]")
            add(pre + nm + "CovFifty", q["accuracy_at_coverage_50_pct"], s + ".accuracy_at_coverage_50_pct")
        for k2, nm, three in (("token_minus_stated_auroc", "AurocDiff", True), ("token_minus_stated_ece_pts", "EceDiff", False),
                              ("token_minus_stated_brier", "BrierDiff", True)):
            x = v[k2]
            f_ = (lambda z: f"\\ensuremath{{{z:.3f}}}") if three else signed
            add(pre + nm, f_(x["diff"]), src + f".{k2}.diff")
            add(pre + nm + "Lo", f_(x["ci95"][0]), src + f".{k2}.ci95[0]")
            add(pre + nm + "Hi", f_(x["ci95"][1]), src + f".{k2}.ci95[1]")
        w = v["wrong_answers"]
        add(pre + "WrongN", w["n"], src + ".wrong_answers.n")
        add(pre + "WrongStHigh", w["with_stated_confidence_90_plus"], src + ".wrong_answers.with_stated_confidence_90_plus")
        add(pre + "WrongTokHigh", w["with_token_probability_90_plus"], src + ".wrong_answers.with_token_probability_90_plus")
        add(pre + "WrongTokMean", w["mean_token_probability_pct"], src + ".wrong_answers.mean_token_probability_pct")
        add(pre + "RightTokMean", v["correct_answers"]["mean_token_probability_pct"], src + ".correct_answers.mean_token_probability_pct")
        r_ = v.get("repeat_of_main_run")
        if r_:
            add(pre + "RepN", r_["n_common"], src + ".repeat_of_main_run.n_common")
            add(pre + "RepSame", r_["same_answer"], src + ".repeat_of_main_run.same_answer")
            add(pre + "RepSamePct", r_["same_answer_pct"], src + ".repeat_of_main_run.same_answer_pct")
    g = d.get("paired_language_gap")
    if g and g["complete"]:
        pre, src = base + "Gap", f"{srcbase}[paired_language_gap]"
        add(pre + "N", g["n_both_languages"], src + ".n_both_languages")
        for k2, nm, three in (("mean_token_probability", "Mean", False), ("ece", "Ece", False), ("auroc", "Auroc", True)):
            x = g[k2]
            plain = (lambda z: dec(z)) if three else (lambda z: z)
            sg = (lambda z: f"\\ensuremath{{{z:.3f}}}") if three else signed
            add(pre + nm + "Bn", plain(x["bn"]), src + f".{k2}.bn")
            add(pre + nm + "En", plain(x["en"]), src + f".{k2}.en")
            add(pre + nm + "Diff", sg(x["diff_bn_minus_en"]), src + f".{k2}.diff_bn_minus_en")
            add(pre + nm + "DiffLo", sg(x["diff_ci95"][0]), src + f".{k2}.diff_ci95[0]")
            add(pre + nm + "DiffHi", sg(x["diff_ci95"][1]), src + f".{k2}.diff_ci95[1]")
        k_ = g["correct_in_english_wrong_in_bangla"]
        add(pre + "KnownWrongN", k_["n"], src + ".correct_in_english_wrong_in_bangla.n")
        add(pre + "KnownWrongBn", k_["mean_bn_token_probability_pct"], src + ".correct_in_english_wrong_in_bangla.mean_bn_token_probability_pct")
        add(pre + "KnownWrongEn", k_["mean_en_token_probability_pct"], src + ".correct_in_english_wrong_in_bangla.mean_en_token_probability_pct")
        add(pre + "KnownWrongHigh", k_["bn_token_probability_90_plus"], src + ".correct_in_english_wrong_in_bangla.bn_token_probability_90_plus")
    elif g:
        skipped.append(f"token probability{label}: language gap")


if rt.exists():
    _tok = load(rt)
    tok_macros(_tok, "LocalTok", "stage6c_token_probability.json: ")
    for _tag, _o in _tok.get("other_models", {}).items():
        if _o.get("model") in MODEL_PREFIX:
            tok_macros(_o, MODEL_PREFIX[_o["model"]] + "Tok",
                       f"stage6c_token_probability.json: other_models[{_tag}]", f" ({_tag})")

# ---- how the replies were produced (versions, machines, dates), from run_metadata.json --------
rm = RES / "run_metadata.json"
if rm.exists():
    import datetime as _dt

    def long_date(s):
        t = _dt.date.fromisoformat(s)
        return f"{t.strftime('%B')} {t.day}, {t.year}"

    meta = load(rm)
    src = "run_metadata.json: [llama3.1:8b]"
    lm = meta.get("llama3.1:8b")
    if lm:
        add("LocalReplies", lm["replies_used"], src + ".replies_used")
        add("LocalHostLaptop", lm["hosts"].get("laptop", 0), src + ".hosts.laptop")
        add("LocalHostKaggle", lm["hosts"].get("kaggle-cpu", 0), src + ".hosts.kaggle-cpu")
        add("LocalRuntimeLow", lm["runtime_lowest"].split()[-1], src + ".runtime_lowest")
        add("LocalRuntimeHigh", lm["runtime_highest"].split()[-1], src + ".runtime_highest")
        b = lm.get("local_build", {})
        if b.get("digest_short"):
            add("LocalBuildId", b["digest_short"], src + ".local_build.digest_short")
            add("LocalQuant", b["quantization_level"].replace("_", "\\_"), src + ".local_build.quantization_level")
        add("LocalFirstDate", long_date(lm["first_reply_utc"]), src + ".first_reply_utc")
        add("LocalLastDate", long_date(lm["last_reply_utc"]), src + ".last_reply_utc")
    api = [v for k, v in meta.items() if v["provider"] != "ollama"]
    if api:
        add("ApiFirstDate", long_date(min(v["first_reply_utc"] for v in api)), "run_metadata.json: earliest first_reply_utc of the API models")
        forced_only = {"openai/gpt-oss-120b"}  # reported under the forced-answer prompt only (LOG D103)
        ends = [v["last_reply_utc_complete_forced"] for v in api if v.get("last_reply_utc_complete_forced")]
        ends += [v["last_reply_utc_complete_idk"] for k, v in meta.items()
                 if v["provider"] != "ollama" and k not in forced_only and v.get("last_reply_utc_complete_idk")]
        if ends:
            add("ApiLastDate", long_date(max(ends)), "run_metadata.json: latest last_reply_utc_complete_forced of the API "
                "models and last_reply_utc_complete_idk of the API models other than gpt-oss-120b (complete runs only)")
    # open-weight models run by the authors on Kaggle: dates and runtime from run_metadata.json,
    # build from kaggle_model_builds.json (written by the kernels themselves)
    kb = RES / "kaggle_model_builds.json"
    builds = {v["ollama_model"]: (k, v) for k, v in load(kb).items()} if kb.exists() else {}
    for model, v in meta.items():
        pre = MODEL_PREFIX.get(model)
        if not pre or not pre.startswith("K") or model not in builds:
            continue
        tag, b = builds[model]
        s1, s2 = f"run_metadata.json: [{model}]", f"kaggle_model_builds.json: [{tag}]"
        add(pre + "Replies", v["replies_used"], s1 + ".replies_used")
        add(pre + "HostCpu", v["hosts"].get("kaggle-cpu", 0), s1 + ".hosts.kaggle-cpu")
        add(pre + "HostGpu", v["hosts"].get("kaggle-gpu", 0), s1 + ".hosts.kaggle-gpu")
        add(pre + "RuntimeLow", v["runtime_lowest"].split()[-1], s1 + ".runtime_lowest")
        add(pre + "RuntimeHigh", v["runtime_highest"].split()[-1], s1 + ".runtime_highest")
        add(pre + "FirstDate", long_date(v["first_reply_utc"]), s1 + ".first_reply_utc")
        add(pre + "LastDate", long_date(v["last_reply_utc"]), s1 + ".last_reply_utc")
        add(pre + "BuildId", b["digest"][:12], s2 + ".digest (first 12 characters)")
        add(pre + "Quant", b["details"]["quantization_level"].replace("_", "\\_"), s2 + ".details.quantization_level")
        add(pre + "Params", b["details"]["parameter_size"], s2 + ".details.parameter_size")

# ---- agreement between machines for the locally run model ------------------------------------
rh = RES / "host_agreement.json"
if rh.exists():
    agree = load(rh)
    for key, v in agree.items():
        if key.startswith("kaggle-cpu vs laptop"):
            src = f"host_agreement.json: [{key}]"
            add("HostCpuN", v["questions_on_both"], src + ".questions_on_both")
            add("HostCpuSameAnswer", v["same_answer"], src + ".same_answer")
            add("HostCpuSameConf", v["same_confidence"], src + ".same_confidence")
            break
    # Kaggle GPU against Kaggle CPU, per model, summed over the run files checked (LOG F37):
    # HostGpuKGemmaN, HostGpuKGemmaSameAnswer, HostGpuKGemmaSameConf, and the same for KOss, KQwen
    for model, pre in MODEL_PREFIX.items():
        if not pre.startswith("K"):
            continue
        stem_tags = {model.replace(":", "-"), model.replace(":", "-") + "-local"}
        keys = [k for k in agree if k.startswith("kaggle-gpu vs kaggle-cpu") and k.split(" | ")[1].split("__")[-1] in stem_tags]
        if not keys:
            continue
        src = f"host_agreement.json: sum over [{'], ['.join(keys)}]"
        for field, name in (("questions_on_both", "N"), ("same_answer", "SameAnswer"), ("same_confidence", "SameConf")):
            add(f"HostGpu{pre}{name}", sum(agree[k][field] for k in keys), f"{src}.{field}")
    # Kaggle GPU against the laptop graphics card, per model (LOG D92/D93: Qwen 3.8 27B laptop answers replaced by
    # GPU answers at the 2026-12-14 collection): HostLaptopGpuKQwenN, ...SameAnswer, ...SameConf
    for model, pre in MODEL_PREFIX.items():
        if not pre.startswith("K"):
            continue
        stem_tags = {model.replace(":", "-"), model.replace(":", "-") + "-local"}
        keys = [k for k in agree if k.startswith("kaggle-gpu vs laptop-gpu") and k.split(" | ")[1].split("__")[-1] in stem_tags]
        if not keys:
            continue
        src = f"host_agreement.json: sum over [{'], ['.join(keys)}]"
        for field, name in (("questions_on_both", "N"), ("same_answer", "SameAnswer"), ("same_confidence", "SameConf")):
            add(f"HostLaptopGpu{pre}{name}", sum(agree[k][field] for k in keys), f"{src}.{field}")

# ---- our quantized build against the provider's build of the same model (scripts/build_agreement.py, LOG F43) ----
# Build<Prefix>N / SameAnswer / SameConf / AccOwn / AccApi, summed over the forced-answer runs both sources answered.
rb = RES / "build_agreement.json"
if rb.exists():
    bagree = load(rb)
    for model, pre in MODEL_PREFIX.items():
        if not pre.startswith("K"):
            continue
        tag = model.replace(":", "-") + "-local"
        keys = [k for k in bagree if k.split(" | ")[1].endswith("__" + tag) and "__conf_" in k]
        if not keys:
            continue
        src = f"build_agreement.json: over [{'], ['.join(keys)}]"
        n = sum(bagree[k]["questions_on_both"] for k in keys)
        add(f"Build{pre}N", n, src + ".questions_on_both")
        add(f"Build{pre}SameAnswer", sum(bagree[k]["same_answer"] for k in keys), src + ".same_answer")
        add(f"Build{pre}SameConf", sum(bagree[k]["same_confidence"] for k in keys), src + ".same_confidence")
        add(f"Build{pre}AccOwn", round(sum(bagree[k]["accuracy_own_pct"] * bagree[k]["questions_on_both"] for k in keys) / n, 2),
            src + ".accuracy_own_pct (weighted by questions_on_both)")
        add(f"Build{pre}AccApi", round(sum(bagree[k]["accuracy_api_pct"] * bagree[k]["questions_on_both"] for k in keys) / n, 2),
            src + ".accuracy_api_pct (weighted by questions_on_both)")

# ---- replies cut off at the reply-length limit (scripts/count_cutoffs.py, LOG D104) -------------
rc = RES / "cutoff_counts.json"
if rc.exists():
    cut = load(rc)["by_model"]
    for model, pre in MODEL_PREFIX.items():
        if model in cut:
            src = f"cutoff_counts.json: by_model[{model}]"
            add(f"CutOff{pre}", cut[model]["cut_off"], src + ".cut_off")
            add(f"CutOff{pre}Replies", cut[model]["replies"], src + ".replies (complete full runs)")
            add(f"CutOff{pre}WithAnswer", cut[model]["cut_off_parsed"], src + ".cut_off_parsed")
    others = [m for m in cut if MODEL_PREFIX.get(m) not in ("OssS", "KOss")]
    add("CutOffOtherModels", sum(cut[m]["cut_off"] for m in others),
        "cutoff_counts.json: sum of by_model[*].cut_off over models other than gpt-oss-20b")

# ---- confident wrong answers, automated profile (scripts/error_profile.py, LOG D106) ------------
re_ = RES / "stage8_error_profile.json"
if re_.exists():
    ep = load(re_)
    setname = {"banglamedqa": "Mq", "paired_bn": "Pb", "paired_en": "Pe"}
    for model, m in ep["models"].items():
        pre = m["prefix"]
        for ds, s in m["sets"].items():
            if not s["complete"]:
                continue
            src = f"stage8_error_profile.json: models[{model}].sets.{ds}"
            add(f"Err{pre}{setname[ds]}Wrong", s["wrong"], src + ".wrong")
            add(f"Err{pre}{setname[ds]}ConfWrong", s["confident_wrong"], src + ".confident_wrong")
            add(f"Err{pre}{setname[ds]}ConfWrongPct", f'{s["confident_wrong_pct_of_wrong"]:.1f}',
                src + ".confident_wrong_pct_of_wrong")
        c = m.get("paired_bn_confident_wrong_vs_en")
        if c and m["sets"]["paired_bn"]["complete"] and m["sets"]["paired_en"]["complete"]:
            src = f"stage8_error_profile.json: models[{model}].paired_bn_confident_wrong_vs_en"
            add(f"Err{pre}BnN", c["n"], src + ".n")
            add(f"Err{pre}BnEnRight", c["en_right"], src + ".en_right")
            add(f"Err{pre}BnEnRightPct", f'{c["en_right_pct"]:.1f}', src + ".en_right_pct")
            add(f"Err{pre}BnEnSame", c["en_wrong_same_letter"], src + ".en_wrong_same_letter")
            add(f"Err{pre}BnEnSamePct", f'{c["en_wrong_same_letter_pct"]:.1f}', src + ".en_wrong_same_letter_pct")
            add(f"Err{pre}BnEnOtherPct", f'{c["en_wrong_other_letter_pct"]:.1f}', src + ".en_wrong_other_letter_pct")
    t = ep["pooled_paired_bn_confident_wrong_vs_en"]
    src = "stage8_error_profile.json: pooled_paired_bn_confident_wrong_vs_en"
    add("ErrPoolBnN", t["n"], src + ".n")
    add("ErrPoolBnEnRight", t["en_right"], src + ".en_right")
    add("ErrPoolBnEnRightPct", f'{t["en_right_pct"]:.1f}', src + ".en_right_pct")
    add("ErrPoolBnEnSame", t["en_wrong_same_letter"], src + ".en_wrong_same_letter")
    add("ErrPoolBnEnSamePct", f'{t["en_wrong_same_letter_pct"]:.1f}', src + ".en_wrong_same_letter_pct")
    add("ErrPoolBnEnOther", t["en_wrong_other_letter"], src + ".en_wrong_other_letter")
    add("ErrPoolBnEnOtherPct", f'{t["en_wrong_other_letter_pct"]:.1f}', src + ".en_wrong_other_letter_pct")

dest = ROOT.parent / "paper" / "generated"
dest.mkdir(parents=True, exist_ok=True)
lines = ["% Generated by code/scripts/make_numbers.py from code/results. Do not edit by hand.",
         "% Each macro is followed by the result file and key it was read from."]
lines += [f"\\newcommand{{\\{n}}}{{{v}}} % {src}" for n, v, src in macros]
(dest / "numbers.tex").write_text("\n".join(lines) + "\n", encoding="utf-8")
print(f"wrote {dest / 'numbers.tex'} with {len(macros)} macros")
for n, v, _ in macros:
    print(f"  \\{n} = {v}")
if skipped:
    print("no macros for incomplete runs (they must not be cited yet):", ", ".join(skipped))
