"""Ask another hosting service the same questions that Groq already answered, and compare (LOG D78).

gpt-oss-120b is an open model that several services host. Before any run is moved to another
service, this check asks that service N paired questions (the same ids in Bangla and in English)
that Groq has answered, with the same prompt, temperature, seed and token limit, and counts how
many answers and confidence values are the same.

The key is read from the environment variable named by --key-env; it is never written or printed.

  python -I scripts\\host_check_api.py models                 list the service's models (no question asked)
  python -I scripts\\host_check_api.py run --n 25             ask 25 ids x 2 languages = 50 calls
  python -I scripts\\host_check_api.py compare                 compare what was answered so far
"""
import argparse
import json
import os
import statistics
import subprocess
import sys
from pathlib import Path

import requests

CODE = Path(__file__).resolve().parent.parent
OUT = CODE / "runs" / "_hostcheck"
RUNS = {"bn": ("full:paired_bn:conf_bn_v1:gpt-oss-120b", "nvidia__paired_bn__conf_bn_v1__gpt-oss-120b.jsonl"),
        "en": ("full:paired_en:conf_en_v1:gpt-oss-120b", "nvidia__paired_en__conf_en_v1__gpt-oss-120b.jsonl")}


def read_jsonl(p):
    return [json.loads(l) for l in Path(p).read_text(encoding="utf-8").splitlines() if l.strip()]


def good(p):
    out = {}
    if Path(p).exists():
        for r in read_jsonl(p):
            if not r.get("error"):
                out.setdefault(r["id"], r)
    return out


def manifest():
    man = json.loads((CODE / "run_manifest.json").read_text(encoding="utf-8"))
    by = {r["name"]: r for r in man["runs"]}
    return man, {lang: by[name] for lang, (name, _) in RUNS.items()}


def models(a):
    r = requests.get(a.base_url.rstrip("/") + "/models", timeout=60,
                     headers={"Authorization": "Bearer " + os.environ[a.key_env]})
    print("HTTP", r.status_code)
    if r.ok:
        ids = sorted(m["id"] for m in r.json().get("data", []))
        print(len(ids), "models;", "matching 'gpt-oss':", [i for i in ids if "gpt-oss" in i])
    else:
        print(r.text[:300])


def run(a):
    man, runs = manifest()
    groq = {lang: good(CODE / r["out"]) for lang, r in runs.items()}
    order = [r["id"] for r in read_jsonl(CODE / runs["bn"]["out"]) if not r.get("error")]
    ids = [i for i in dict.fromkeys(order) if i in groq["en"]][:a.n]
    print(f"{len(ids)} ids answered by Groq in both languages; calls: {2 * len(ids)}")
    OUT.mkdir(parents=True, exist_ok=True)
    for lang, r in runs.items():
        rows = {x["id"]: x for x in read_jsonl(CODE / r["items"])}
        tmp = OUT / f"_items_{lang}.jsonl"
        tmp.write_text("\n".join(json.dumps(rows[i], ensure_ascii=False) for i in ids) + "\n", encoding="utf-8")
        d = man["defaults"]
        cmd = [sys.executable, "-I", str(CODE / "scripts" / "run_model.py"), "--provider", "openai", "--model", a.model,
               "--items", str(tmp), "--prompt", str(CODE / r["prompt"]), "--language", lang,
               "--out", str(OUT / RUNS[lang][1]), "--max-tokens", str(r["max_tokens"]),
               "--temperature", str(d["temperature"]), "--seed", str(d["seed"]),
               "--base-url", a.base_url, "--key-env", a.key_env]
        subprocess.run(cmd, env={**os.environ, "RUN_HOST": a.host, "PYTHONIOENCODING": "utf-8"})
    compare(a)


def compare(a):
    _, runs = manifest()
    for lang, r in runs.items():
        g, n = good(CODE / r["out"]), good(OUT / RUNS[lang][1])
        errs = [x for x in read_jsonl(OUT / RUNS[lang][1]) if x.get("error")] if (OUT / RUNS[lang][1]).exists() else []
        both = [i for i in n if i in g]
        if not both:
            print(f"{lang}: nothing to compare; failed calls {len(errs)}")
            if errs:
                print("   ", errs[-1]["error"][:300])
            continue
        same_a = sum(g[i]["parsed_answer"] == n[i]["parsed_answer"] for i in both)
        same_c = sum(g[i]["parsed_confidence"] == n[i]["parsed_confidence"] for i in both)
        acc = lambda d: sum(d[i]["parsed_answer"] == d[i]["gold"] for i in both)
        conf = lambda d: [d[i]["parsed_confidence"] for i in both if d[i]["parsed_confidence"] is not None]
        tok = lambda d: [d[i]["completion_tokens"] for i in both if d[i].get("completion_tokens")]
        st = {}
        for i in both:
            st[n[i]["parse_status"]] = st.get(n[i]["parse_status"], 0) + 1
        print(f"{lang}: {len(both)} questions | same answer {same_a} | same confidence {same_c} | "
              f"correct: Groq {acc(g)}, other {acc(n)} | mean confidence: Groq {statistics.mean(conf(g)):.1f}, "
              f"other {statistics.mean(conf(n)):.1f}")
        print(f"    reply length in tokens (median): Groq {statistics.median(tok(g)) if tok(g) else 'n/a'}, "
              f"other {statistics.median(tok(n)) if tok(n) else 'n/a'} | parse status of the other service {st} | "
              f"failed calls {len(errs)} | seconds per question (median) {statistics.median(n[i]['latency_s'] for i in both):.1f} | "
              f"model name returned: {sorted({str(n[i].get('served_model')) for i in both})}")
        diff = [i for i in both if g[i]["parsed_answer"] != n[i]["parsed_answer"]]
        for i in diff[:10]:
            print(f"    differs {i}: Groq {g[i]['parsed_answer']}/{g[i]['parsed_confidence']}, "
                  f"other {n[i]['parsed_answer']}/{n[i]['parsed_confidence']}, gold {g[i]['gold']}")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("cmd", choices=["models", "run", "compare"])
    ap.add_argument("--n", type=int, default=25)
    ap.add_argument("--base-url", default="https://integrate.api.nvidia.com/v1")
    ap.add_argument("--key-env", default="NVIDIA_API_KEY")
    ap.add_argument("--model", default="openai/gpt-oss-120b")
    ap.add_argument("--host", default="nvidia-api")
    a = ap.parse_args()
    if a.cmd != "compare" and not os.environ.get(a.key_env):
        sys.exit(f"environment variable {a.key_env} is not set")
    {"models": models, "run": run, "compare": compare}[a.cmd](a)
