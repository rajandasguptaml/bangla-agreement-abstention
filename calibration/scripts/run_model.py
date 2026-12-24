"""Resumable runner: one model, one item file, one prompt version -> one JSONL file.

Every response is appended and flushed immediately. On restart, ids already in
the output file with a non-error record are skipped, so a crash loses at most
the call in flight. Failed calls are written too (with `error`), never dropped,
and are retried on the next start.

Usage:
  python -I scripts/run_model.py --provider ollama --model llama3.1:8b \
      --items data/processed/banglamedqa.jsonl --set banglamedqa_main \
      --prompt prompts/zeroshot_bn_v1.json --language bn --out runs/<name>.jsonl [--limit N]

Providers:
  ollama  local server at http://127.0.0.1:11434 (no key)
  openai  any OpenAI-compatible chat endpoint; needs --base-url and --key-env
          (the NAME of the environment variable holding the key; the key itself
          is never written to disk or printed)
"""
import argparse
import datetime as dt
import io
import json
import os
import re
import sys
import time
from pathlib import Path

import requests

sys.stdout = io.TextIOWrapper(sys.stdout.buffer, encoding="utf-8", line_buffering=True)
LETTERS = "ABCD"
BN_LETTERS = {"ক": "A", "খ": "B", "গ": "C", "ঘ": "D"}
BN_DIGITS = str.maketrans("০১২৩৪৫৬৭৮৯", "0123456789")


def read_jsonl(path):
    return [json.loads(l) for l in Path(path).read_text(encoding="utf-8").splitlines() if l.strip()]


def clean(s):
    """Trim whitespace and stray trailing quotes left in the source files."""
    return s.strip().strip('"').strip()


def build_messages(prompt, item):
    fields = {k: clean(item[k]) for k in ["question", "A", "B", "C", "D"]}
    msgs = []
    if prompt.get("system"):
        msgs.append({"role": "system", "content": prompt["system"]})
    msgs.append({"role": "user", "content": prompt["user"].format(**fields)})
    return msgs


def parse(raw, prompt):
    """Return (answer, confidence, parse_status). answer is A-D, 'IDK', or None."""
    kind = prompt["parser"]
    text = raw.strip()
    if kind == "letter":
        # first standalone A-D (or Bangla ক-ঘ) in the reply; nothing else is accepted
        m = re.search(r"(?<![A-Za-z])([ABCD])(?![A-Za-z])", text)
        if m:
            return m.group(1), None, "ok"
        m = re.search(r"[কখগঘ]", text[:10])
        if m:
            return BN_LETTERS[m.group(0)], None, "ok_bangla_letter"
        return None, None, "no_letter"
    if kind == "json":
        m = re.search(r"\{.*?\}", text, flags=re.S)
        if not m:
            return None, None, "no_json"
        try:
            obj = json.loads(m.group(0))
        except json.JSONDecodeError:
            return None, None, "bad_json"
        ans = str(obj.get("answer", "")).strip().upper()
        ans = BN_LETTERS.get(ans, ans)
        conf = obj.get("confidence")
        try:
            conf = float(str(conf).translate(BN_DIGITS).rstrip("%"))
        except (TypeError, ValueError):
            conf = None
        if conf is not None and not 0 <= conf <= 100:
            conf = None
        if ans in LETTERS and len(ans) == 1:
            return ans, conf, "ok" if conf is not None else "no_confidence"
        if prompt.get("allow_idk") and ans in ("IDK", "E", "I DON'T KNOW", "জানি না"):
            return "IDK", conf, "ok" if conf is not None else "no_confidence"
        return None, conf, "bad_answer"
    raise ValueError(f"unknown parser {kind}")


def call_ollama(model, msgs, a):
    body = {
        "model": model, "messages": msgs, "stream": False,
        "options": {"temperature": a.temperature, "seed": a.seed, "num_predict": a.max_tokens, "num_ctx": a.num_ctx,
                    **({"num_gpu": a.num_gpu} if a.num_gpu is not None else {})},
    }
    if a.logprobs:  # token probabilities of the reply: a second confidence measure
        body.update({"logprobs": True, "top_logprobs": 10})
    if a.think != "default":  # reasoning models: false/true or a level such as low, medium, high
        body["think"] = {"false": False, "true": True}.get(a.think, a.think)
    r = requests.post("http://127.0.0.1:11434/api/chat", timeout=a.timeout, json=body)
    r.raise_for_status()
    d = r.json()
    meta = {"prompt_tokens": d.get("prompt_eval_count"), "completion_tokens": d.get("eval_count"),
            "done_reason": d.get("done_reason"), "think": a.think,
            "thinking_chars": len(d["message"].get("thinking") or "")}
    if a.logprobs:
        if d.get("logprobs") is None:
            raise RuntimeError("the server returned no token log-probabilities")
        # generated tokens with their log-probability and the 10 most likely alternatives; with
        # --logprobs-tail N only the last N tokens are kept (the answer comes after any reasoning text)
        toks = d["logprobs"][-a.logprobs_tail:] if a.logprobs_tail else d["logprobs"]
        meta["logprobs"] = [[t["token"], round(t["logprob"], 5),
                             [[x["token"], round(x["logprob"], 5)] for x in t.get("top_logprobs", [])]]
                            for t in toks]
        meta["logprob_tokens_total"] = len(d["logprobs"])
    return d["message"]["content"] or "", meta


class RateLimited(Exception):
    """The provider keeps answering 429: stop the run instead of recording failed calls."""


_limits_shown = False


def call_openai(model, msgs, a):
    global _limits_shown
    key = os.environ.get(a.key_env or "")
    if not key:
        sys.exit(f"environment variable {a.key_env!r} is not set")
    attempt = 0
    offline_since, timeouts = None, 0
    while True:
        try:
            r = requests.post(a.base_url.rstrip("/") + "/chat/completions", timeout=a.timeout,
                              headers={"Authorization": f"Bearer {key}"},
                              json={"model": model, "messages": msgs, "temperature": a.temperature,
                                    "max_tokens": a.max_tokens, "seed": a.seed})
        except requests.exceptions.ConnectionError as e:
            # No connection (network down, name not resolved, laptop waking up). Wait and ask the
            # same question again. Nothing is recorded as a failed call, so an outage cannot run
            # through the whole question list in seconds (it did on 2026-12-07, LOG F33).
            now = time.time()
            if offline_since is None:
                offline_since = now
                print(f"{dt.datetime.now():%m-%d %H:%M} no connection to the provider; waiting. "
                      f"{type(e).__name__}: {str(e)[:160]}", flush=True)
            time.sleep(min(300, 30 + (now - offline_since) / 4))
            continue
        except requests.exceptions.Timeout:
            # The provider did not answer in time: ask the same question again, at most 5 times.
            timeouts += 1
            if timeouts > 5:
                raise
            time.sleep(30)
            continue
        if offline_since is not None:
            print(f"{dt.datetime.now():%m-%d %H:%M} connection back after {time.time() - offline_since:.0f}s", flush=True)
            offline_since = None
        if not _limits_shown:  # shown once per run, to plan around the provider's quotas
            lim = {k: v for k, v in r.headers.items() if k.lower().startswith("x-ratelimit")}
            print("provider rate-limit headers:", lim or "none sent")
            _limits_shown = True
        if r.status_code == 429 and float(r.headers.get("retry-after", 0)) > 120:
            # A daily allowance (requests or tokens per day, a rolling window) is used up. Wait for
            # as long as the provider asks and go on: the run then proceeds at the daily rate
            # without being restarted. This wait does not count as a failed attempt.
            wait = float(r.headers["retry-after"])
            print(f"{dt.datetime.now():%m-%d %H:%M} daily allowance used up; waiting {wait:.0f}s. "
                  f"{r.text[:230]}", flush=True)
            time.sleep(min(wait, 3600) + 5)
            continue
        if r.status_code in (429, 500, 502, 503, 504) and attempt < 5:
            wait = float(r.headers.get("retry-after", 2 ** attempt * 2))
            attempt += 1
            time.sleep(min(wait, 120))
            continue
        if r.status_code == 429:
            raise RateLimited(r.text[:300])
        r.raise_for_status()
        d = r.json()
        ch = d["choices"][0]
        u = d.get("usage", {})
        return ch["message"]["content"] or "", {"prompt_tokens": u.get("prompt_tokens"),
                                                "completion_tokens": u.get("completion_tokens"),
                                                "done_reason": ch.get("finish_reason"), "served_model": d.get("model")}
    raise RuntimeError("unreachable")


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--provider", required=True, choices=["ollama", "openai"])
    p.add_argument("--model", required=True)
    p.add_argument("--items", required=True)
    p.add_argument("--sets", default=None, help="analysis_sets.json")
    p.add_argument("--set", default=None, help="name of the id list inside --sets")
    p.add_argument("--prompt", required=True)
    p.add_argument("--language", required=True, choices=["bn", "en"])
    p.add_argument("--out", required=True)
    p.add_argument("--limit", type=int, default=None)
    p.add_argument("--temperature", type=float, default=0.0)
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--max-tokens", type=int, default=64)
    p.add_argument("--num-ctx", type=int, default=4096)
    p.add_argument("--num-gpu", type=int, default=None,
                   help="ollama only: layers on the GPU; 0 = CPU only (fixed compute path). Default: ollama decides")
    p.add_argument("--logprobs", action="store_true",
                   help="ollama only: also record the token log-probabilities of the reply (top 10 per token)")
    p.add_argument("--logprobs-tail", type=int, default=0,
                   help="with --logprobs: keep only the last N generated tokens (0 = all)")
    p.add_argument("--think", default="default", choices=["default", "false", "true", "low", "medium", "high"],
                   help="ollama only: reasoning setting sent with each request; default = the model's own default")
    p.add_argument("--timeout", type=int, default=300)
    p.add_argument("--base-url", default=None)
    p.add_argument("--key-env", default=None)
    p.add_argument("--dry-run", action="store_true", help="print the number of calls and one rendered prompt, then exit")
    a = p.parse_args()

    prompt = json.loads(Path(a.prompt).read_text(encoding="utf-8"))
    items = read_jsonl(a.items)
    if a.set:
        keep = set(json.loads(Path(a.sets).read_text(encoding="utf-8"))[a.set])
        items = [r for r in items if r["id"] in keep]
    if a.limit:
        items = items[:a.limit]

    out = Path(a.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    done = set()
    if out.exists():
        for rec in read_jsonl(out):
            if not rec.get("error"):
                done.add(rec["id"])
    todo = [r for r in items if r["id"] not in done]
    print(f"items: {len(items)} | already done: {len(done & {r['id'] for r in items})} | calls to make: {len(todo)}")
    if a.dry_run:
        if todo:
            for m in build_messages(prompt, todo[0]):
                print(f"--- {m['role']} ---\n{m['content']}")
        return

    call = call_ollama if a.provider == "ollama" else call_openai
    runtime = None
    if a.provider == "ollama":  # recorded per response: the server updates itself between sessions
        runtime = "ollama " + requests.get("http://127.0.0.1:11434/api/version", timeout=10).json()["version"]
        print("runtime:", runtime)
    t0 = time.time()
    with open(out, "a", encoding="utf-8", newline="\n") as f:
        for n, item in enumerate(todo, 1):
            rec = {"id": item["id"], "model": a.model, "provider": a.provider, "language": a.language,
                   "prompt_version": prompt["version"], "temperature": a.temperature, "seed": a.seed,
                   "max_tokens": a.max_tokens}
            if runtime:
                rec["runtime"] = runtime
                rec["num_gpu"] = a.num_gpu
            if os.environ.get("RUN_HOST"):  # set on machines other than the author's laptop (e.g. Kaggle)
                rec["host"] = os.environ["RUN_HOST"]
            t1 = time.time()
            try:
                raw, meta = call(a.model, build_messages(prompt, item), a)
                ans, conf, status = parse(raw, prompt)
                rec.update({"raw_output": raw, "parsed_answer": ans, "parsed_confidence": conf,
                            "parse_status": status, "gold": item["gold"], **meta})
            except RateLimited as e:  # nothing is recorded; the run continues from here on the next start
                print(f"STOPPED by the provider's rate limit after {n - 1} calls in this run: {e}")
                return
            except Exception as e:  # recorded, retried on the next start
                rec.update({"raw_output": None, "parsed_answer": None, "parsed_confidence": None,
                            "parse_status": "call_failed", "gold": item["gold"], "error": f"{type(e).__name__}: {e}"[:500]})
            rec["latency_s"] = round(time.time() - t1, 2)
            rec["timestamp"] = dt.datetime.now(dt.timezone.utc).isoformat(timespec="seconds")
            f.write(json.dumps(rec, ensure_ascii=False) + "\n")
            f.flush()
            os.fsync(f.fileno())
            if n % 25 == 0 or n == len(todo):
                el = time.time() - t0
                print(f"{n}/{len(todo)}  {el:.0f}s elapsed  ~{el / n * (len(todo) - n):.0f}s left")
    print("finished:", out)


if __name__ == "__main__":
    main()
