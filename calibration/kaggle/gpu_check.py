"""Build one short Kaggle GPU kernel that checks the GPU path before any GPU hours are spent on it.

The author allowed 15 Kaggle GPU hours on 2026-12-08 (LOG D72). This kernel
  (a) asks again questions that Kaggle CPU has already answered, for Gemma 3 12B and gpt-oss:20b,
      so the answers of the two machines can be compared (kaggle/host_agreement.py), and
  (b) measures the seconds per question on GPU, which sizes the main GPU kernels, and
  (c) answers a few new gpt-oss:20b questions of the slowest kind (translated Bangla).

Nothing is uploaded by this script. Afterwards, from the code folder:
  kaggle kernels push -p kaggle\\kernels\\bmc-gpu-check --accelerator NvidiaTeslaT4
  python -I kaggle\\orchestrate.py --register-gpu bmc-gpu-check:0.8
Usage (from the code folder): python -I kaggle\\gpu_check.py [--n 20] [--new 15]
"""
import argparse
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import models_kaggle as MK  # noqa: E402
import orchestrate as O  # noqa: E402
from build_kaggle import CODE, DATASET_SLUG, KDIR, OLLAMA_VERSION, OWNER, read_jsonl  # noqa: E402

SLUG = "bmc-gpu-check"
ap = argparse.ArgumentParser()
ap.add_argument("--n", type=int, default=20, help="questions per run that Kaggle CPU has already answered")
ap.add_argument("--new", type=int, default=15, help="new gpt-oss:20b questions in translated Bangla")
ap.add_argument("--deadline-h", type=float, default=0.8)
a = ap.parse_args()

COND = {(ds, prompt): (items, lang) for ds, items, prompt, lang, _, _ in MK.CONDITIONS}


def task(tag, ds, prompt, ids):
    items, lang = COND[(ds, prompt)]
    return {"stem": MK.stem_of(ds, prompt, tag), "items": items, "prompt": prompt, "language": lang, "ids": ids,
            "args": MK.task_args(MK.REG[tag], 900)}


def answered_on_cpu(tag, ds, prompt, n):
    """First n questions (dataset order) that have a Kaggle CPU answer in the run file."""
    items, _ = COND[(ds, prompt)]
    done = {r["id"] for r in O.ok_records(MK.stem_of(ds, prompt, tag)) if r.get("host") == "kaggle-cpu"}
    return [r["id"] for r in read_jsonl(KDIR / "dataset" / items) if r["id"] in done][:n]


def unassigned(tag, ds, prompt, n):
    """Last n questions that have no answer and are in no running kernel."""
    items, _ = COND[(ds, prompt)]
    stem = MK.stem_of(ds, prompt, tag)
    state = json.loads(O.STATE.read_text(encoding="utf-8"))
    held = set()
    for slug, k in state["kernels"].items():
        if not k.get("collected"):
            held |= O.assigned(slug).get(stem, set())
    done = {r["id"] for r in O.ok_records(stem)}
    free = [r["id"] for r in read_jsonl(KDIR / "dataset" / items) if r["id"] not in done and r["id"] not in held]
    return free[-n:] if n else []


jobs = [
    {"tag": "gemma3-12b", "model": MK.REG["gemma3-12b"]["ollama"], "tasks": [
        task("gemma3-12b", "paired_bn", "conf_bn_v1.json", answered_on_cpu("gemma3-12b", "paired_bn", "conf_bn_v1.json", a.n)),
        task("gemma3-12b", "paired_en", "conf_en_v1.json", answered_on_cpu("gemma3-12b", "paired_en", "conf_en_v1.json", a.n)),
        task("gemma3-12b", "banglamedqa", "idk_bn_v1.json", answered_on_cpu("gemma3-12b", "banglamedqa", "idk_bn_v1.json", a.n)),
    ]},
    {"tag": "gpt-oss-20b-local", "model": MK.REG["gpt-oss-20b-local"]["ollama"], "tasks": [
        task("gpt-oss-20b-local", "banglamedqa", "conf_bn_v1.json",
             answered_on_cpu("gpt-oss-20b-local", "banglamedqa", "conf_bn_v1.json", a.n)),
        task("gpt-oss-20b-local", "paired_en", "conf_en_v1.json",
             answered_on_cpu("gpt-oss-20b-local", "paired_en", "conf_en_v1.json", a.n)),
        task("gpt-oss-20b-local", "paired_bn", "conf_bn_v1.json",
             unassigned("gpt-oss-20b-local", "paired_bn", "conf_bn_v1.json", a.new)),
    ]},
]
for j in jobs:
    j["tasks"] = [t for t in j["tasks"] if t["ids"]]
config = {"accel": "gpu", "tag": "kagglegpu", "host": "kaggle-gpu", "ollama_version": OLLAMA_VERSION,
          "deadline_h": a.deadline_h, "jobs": jobs, "remove_models_after_use": True}
kd = KDIR / "kernels" / SLUG
kd.mkdir(parents=True, exist_ok=True)
(kd / "runner.py").write_text(MK.RUNNER.replace("__CONFIG__", json.dumps(config)), encoding="utf-8", newline="\n")
(kd / "kernel-metadata.json").write_text(json.dumps({
    "id": f"{OWNER}/{SLUG}", "title": SLUG.replace("-", " "), "code_file": "runner.py", "language": "python",
    "kernel_type": "script", "is_private": True, "enable_gpu": True, "enable_internet": True,
    "dataset_sources": [f"{OWNER}/{DATASET_SLUG}"], "competition_sources": [], "kernel_sources": []}, indent=2),
    encoding="utf-8")
for j in jobs:
    for t in j["tasks"]:
        print(f"{j['tag']:20} {t['stem']:52} {len(t['ids'])} questions")
print(f"kernel written to {kd} (deadline {a.deadline_h} h); not uploaded")
