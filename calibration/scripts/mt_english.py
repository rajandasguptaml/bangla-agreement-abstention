"""Machine-translated English experiment (LOG D107): the deployment direction of the agreement rule.

For each of the 684 BanglaMedQA questions (set banglamedqa_main), gpt-oss-120b on Groq
  1. translates the Bangla question and options into English with CERTA's own translation prompt
     (D:/bangla-agreement-abstention/app/core.py, TRANSLATE_SYSTEM / TRANSLATE_USER, checked at start), and
  2. answers the machine-translated English item with the study's English prompt (prompts/conf_en_v1.json).
The Bangla answer needed for agreement already exists (runs/main__banglamedqa__conf_bn_v1__gpt-oss-120b.jsonl).

Two calls per question, 1,368 in all; Groq's free tier allows 100 gpt-oss-120b requests a day, so the run
waits out the daily allowance (run_model.call_openai) and takes about 14 days. Resumable: every call is
appended and flushed at once; a failed call is written with `error` and retried on the next start. The key
is read from the environment variable named by --key-env and is never written or printed.

Outputs
  runs/mt__banglamedqa__translate__gpt-oss-120b.jsonl  one record per translation call
  runs/mt__banglamedqa__conf_en_v1__gpt-oss-120b.jsonl one record per English answer (run_model schema)

Usage (from code/):  python -I scripts/mt_english.py [--limit N] [--dry-run]
"""
import argparse
import datetime as dt
import json
import re
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import run_model as R  # noqa: E402  (Groq caller, prompt builder and JSON parser of the main study)

ROOT = Path(__file__).resolve().parents[1]
CORE = Path("D:/bangla-agreement-abstention/app/core.py")
MODEL, TAG = "openai/gpt-oss-120b", "gpt-oss-120b"
FIELDS = ("question", "A", "B", "C", "D")

# Copied verbatim from CERTA's core.py; main() stops if they no longer match the file.
TRANSLATE_SYSTEM = "You are a careful medical translator."
TRANSLATE_USER = ("Translate this Bangla multiple-choice medical question and its four options into English. "
                  "Keep every number, unit, drug name and medical term exact. Do not answer the question.\n\n"
                  "{payload}\n\nWrite only a JSON object with the keys \"question\", \"A\", \"B\", \"C\", \"D\" "
                  "and the English text as values, and nothing else.")
MAX_QUESTION_CHARS, MAX_OPTION_CHARS = 1500, 300  # CERTA refuses longer input (core.check_item)


def parse_translation(raw):
    """CERTA's parser: a JSON object with all five fields as non-empty strings, else None."""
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


def check_core_matches():
    """Stop unless CERTA's core.py still has the prompt and limits copied above."""
    src = CORE.read_text(encoding="utf-8")
    ns = {}
    for name in ("TRANSLATE_SYSTEM", "TRANSLATE_USER"):
        m = re.search(rf"^{name} = (\(.*?\)|\".*?\")\n", src, flags=re.S | re.M)
        if not m:
            sys.exit(f"{name} not found in {CORE}")
        ns[name] = eval(m.group(1), {})  # a string literal from our own repository
    if (ns["TRANSLATE_SYSTEM"], ns["TRANSLATE_USER"]) != (TRANSLATE_SYSTEM, TRANSLATE_USER):
        sys.exit(f"the translation prompt differs from {CORE}; update this script first")
    if f"MAX_QUESTION_CHARS, MAX_OPTION_CHARS = {MAX_QUESTION_CHARS}, {MAX_OPTION_CHARS}" not in src:
        sys.exit(f"CERTA's input limits differ from {CORE}")


def done_ok(path):
    """id -> last record without an error (failed calls are retried)."""
    out = {}
    if path.exists():
        for line in path.read_text(encoding="utf-8").splitlines():
            if line.strip():
                r = json.loads(line)
                if not r.get("error"):
                    out[r["id"]] = r
    return out


def append(path, rec):
    with path.open("a", encoding="utf-8") as f:
        f.write(json.dumps(rec, ensure_ascii=False) + "\n")
        f.flush()


def stamp():
    return dt.datetime.now(dt.timezone.utc).isoformat(timespec="seconds")


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--limit", type=int, default=None, help="stop after this many questions are complete")
    p.add_argument("--dry-run", action="store_true", help="print the call count and one rendered prompt, then exit")
    p.add_argument("--key-env", default="GROQ_API_KEY")
    p.add_argument("--base-url", default="https://api.groq.com/openai/v1")
    a = p.parse_args()
    check_core_matches()
    call_args = argparse.Namespace(temperature=0.0, seed=0, max_tokens=4096, timeout=300,
                                   base_url=a.base_url, key_env=a.key_env)
    settings = {"model": MODEL, "provider": "openai", "temperature": 0.0, "seed": 0, "max_tokens": 4096}

    ids = json.loads((ROOT / "data/processed/analysis_sets.json").read_text(encoding="utf-8"))["banglamedqa_main"]
    items = {r["id"]: r for r in R.read_jsonl(ROOT / "data/processed/banglamedqa.jsonl")}
    prompt_en = json.loads((ROOT / "prompts/conf_en_v1.json").read_text(encoding="utf-8"))
    tr_path = ROOT / f"runs/mt__banglamedqa__translate__{TAG}.jsonl"
    an_path = ROOT / f"runs/mt__banglamedqa__conf_en_v1__{TAG}.jsonl"
    tr_done, an_done = done_ok(tr_path), done_ok(an_path)

    todo_tr = sum(1 for i in ids if i not in tr_done)
    todo_an = sum(1 for i in ids if i not in an_done and tr_done.get(i, {}).get("parse_status", "ok") == "ok")
    print(f"{len(ids)} questions; translations done {len(tr_done)}, English answers done {len(an_done)}; "
          f"calls left at most {todo_tr + todo_an}", flush=True)
    if a.dry_run:
        it = items[ids[0]]
        payload = json.dumps({k: R.clean(it[k]) for k in FIELDS}, ensure_ascii=False, indent=1)
        print(TRANSLATE_USER.format(payload=payload))
        return

    complete = 0
    for qid in ids:
        it = items[qid]
        bn = {k: R.clean(it[k]) for k in FIELDS}
        tr = tr_done.get(qid)
        if tr is None:
            rec = {"id": qid, "task": "translate", "source": "certa_core_translate", **settings, "timestamp": None}
            if len(bn["question"]) > MAX_QUESTION_CHARS or any(len(bn[k]) > MAX_OPTION_CHARS for k in "ABCD"):
                rec.update(parse_status="input_too_long", raw_output=None, en_item=None, timestamp=stamp())
            else:
                payload = json.dumps(bn, ensure_ascii=False, indent=1)
                msgs = [{"role": "system", "content": TRANSLATE_SYSTEM},
                        {"role": "user", "content": TRANSLATE_USER.format(payload=payload)}]
                try:
                    raw, meta = R.call_openai(MODEL, msgs, call_args)
                except R.RateLimited:
                    raise
                except Exception as e:  # recorded, retried on the next start
                    rec.update(error=f"{type(e).__name__}: {str(e)[:300]}", timestamp=stamp())
                    append(tr_path, rec)
                    print(f"{qid} translate failed: {rec['error']}", flush=True)
                    continue
                en = parse_translation(raw)
                rec.update(raw_output=raw, en_item=en, parse_status="ok" if en else "bad_translation",
                           timestamp=stamp(), **meta)
            append(tr_path, rec)
            tr = rec
        if tr.get("parse_status") != "ok":
            print(f"{qid} translation {tr.get('parse_status')}: not answered (recorded)", flush=True)
            continue
        if qid not in an_done:
            en_item = {**tr["en_item"], "id": qid}
            msgs = R.build_messages(prompt_en, en_item)
            rec = {"id": qid, **settings, "language": "en", "prompt_version": prompt_en["version"],
                   "source": "machine_translated_from_bangla", "gold": it["gold"]}
            try:
                raw, meta = R.call_openai(MODEL, msgs, call_args)
            except R.RateLimited:
                raise
            except Exception as e:
                rec.update(error=f"{type(e).__name__}: {str(e)[:300]}", timestamp=stamp())
                append(an_path, rec)
                print(f"{qid} answer failed: {rec['error']}", flush=True)
                continue
            ans, conf, status = R.parse(raw, prompt_en)
            rec.update(raw_output=raw, parsed_answer=ans, parsed_confidence=conf, parse_status=status,
                       timestamp=stamp(), **meta)
            append(an_path, rec)
            an_done[qid] = rec
        complete += 1
        if complete % 10 == 0:
            print(f"{dt.datetime.now():%m-%d %H:%M} {complete} questions complete in this pass", flush=True)
        if a.limit and complete >= a.limit:
            break
    print(f"{dt.datetime.now():%m-%d %H:%M} pass finished: {complete} questions complete", flush=True)


if __name__ == "__main__":
    main()
