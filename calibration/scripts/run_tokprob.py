"""Second confidence measure for the locally run model: token probabilities.

Asks the forced-answer questions again with exactly the settings of the main runs, and records
the token log-probabilities of each reply (run_model.py --logprobs). The replies are written to
separate files, runs/tokprob__<set>__<prompt>__llama3.1-8b.jsonl; the main run files are not
touched. Resumable: answered questions are skipped on restart.

Order on the laptop: paired English, BanglaMedQA, then (only with --include-paired-bn) the
translated Bangla questions that no other machine has answered yet.

Usage: python -I scripts/run_tokprob.py [--include-paired-bn] [--list]
"""
import argparse
import ctypes
import io
import json
import os
import subprocess
import sys
from pathlib import Path

sys.stdout = io.TextIOWrapper(sys.stdout.buffer, encoding="utf-8", line_buffering=True)
# This wrapper deliberately imports neither numpy nor scipy: on this 22-thread laptop a Python
# process that imports them reserves more than 1 GB of virtual memory for as long as it lives
# (seen on 2026-11-30, when the laptop ran out of virtual memory and a Claude Code session crashed).
MIN_FREE_COMMIT_GB = 16  # the local model needs about 8 to 11 GB; keep a margin for everything else


def free_commit_gb():
    """Virtual memory Windows can still hand out (commit limit minus committed), in GB."""
    class MemoryStatus(ctypes.Structure):
        _fields_ = [("dwLength", ctypes.c_ulong), ("dwMemoryLoad", ctypes.c_ulong),
                    ("ullTotalPhys", ctypes.c_ulonglong), ("ullAvailPhys", ctypes.c_ulonglong),
                    ("ullTotalPageFile", ctypes.c_ulonglong), ("ullAvailPageFile", ctypes.c_ulonglong),
                    ("ullTotalVirtual", ctypes.c_ulonglong), ("ullAvailVirtual", ctypes.c_ulonglong),
                    ("ullAvailExtendedVirtual", ctypes.c_ulonglong)]
    m = MemoryStatus()
    m.dwLength = ctypes.sizeof(m)
    ctypes.windll.kernel32.GlobalMemoryStatusEx(ctypes.byref(m))
    return m.ullAvailPageFile / 2 ** 30


class M:  # the one function this wrapper needs from metrics.py, without its numpy and scipy imports
    @staticmethod
    def load_run(path, ids):
        ids, last = set(ids), {}
        if Path(path).exists():
            for line in Path(path).read_text(encoding="utf-8").splitlines():
                if line.strip():
                    rec = json.loads(line)
                    if rec["id"] in ids and (rec["id"] not in last or last[rec["id"]].get("error")):
                        last[rec["id"]] = rec
        return last
ROOT = Path(__file__).resolve().parents[1]
MODEL = "llama3.1:8b"
RUNS = [  # stem, items, set, prompt, language
    ("tokprob__paired_en__conf_en_v1__llama3.1-8b", "data/processed/mmedbench_en_paired.jsonl", "paired_bn_en", "prompts/conf_en_v1.json", "en"),
    ("tokprob__banglamedqa__conf_bn_v1__llama3.1-8b", "data/processed/banglamedqa.jsonl", "banglamedqa_main", "prompts/conf_bn_v1.json", "bn"),
    ("tokprob__paired_bn__conf_bn_v1__llama3.1-8b", "data/processed/banglammedbench.jsonl", "paired_bn_en", "prompts/conf_bn_v1.json", "bn"),
]
ap = argparse.ArgumentParser()
ap.add_argument("--include-paired-bn", action="store_true")
ap.add_argument("--list", action="store_true")
ap.add_argument("--force", action="store_true", help="start even if little virtual memory is free")
a = ap.parse_args()
sets = json.loads((ROOT / "data/processed/analysis_sets.json").read_text(encoding="utf-8"))

for stem, items, set_name, prompt, lang in RUNS:
    out = ROOT / "runs" / f"{stem}.jsonl"
    done = sum(1 for r in M.load_run(out, sets[set_name]).values() if not r.get("error"))
    print(f"{stem:52} {done:>5}/{len(sets[set_name])}")
if a.list:
    sys.exit(0)

lock = ROOT / "runs" / "_tokprob.lock"
if lock.exists() and lock.read_text().strip().isdigit():
    pid = int(lock.read_text().strip())
    h = ctypes.windll.kernel32.OpenProcess(0x1000, False, pid)
    if h:
        ctypes.windll.kernel32.CloseHandle(h)
        sys.exit(f"another run_tokprob.py is already running (pid {pid})")
lock.write_text(str(os.getpid()))
ctypes.windll.kernel32.SetThreadExecutionState(0x80000001)  # no idle sleep while running
try:
    for attempt in (1, 2):  # the second pass retries failed calls
        for stem, items, set_name, prompt, lang in RUNS:
            if "paired_bn" in stem and not a.include_paired_bn:
                continue
            out = ROOT / "runs" / f"{stem}.jsonl"
            done = sum(1 for r in M.load_run(out, sets[set_name]).values() if not r.get("error"))
            if done == len(sets[set_name]):
                continue
            free = free_commit_gb()
            if free < MIN_FREE_COMMIT_GB and not a.force:
                print(f"\nNOT STARTED {stem}: only {free:.1f} GB of virtual memory is free "
                      f"(need {MIN_FREE_COMMIT_GB}). Close other heavy programs or use --force.")
                raise SystemExit(3)
            print(f"\n=== {stem} (pass {attempt}): {len(sets[set_name]) - done} calls; {free:.1f} GB virtual memory free ===")
            subprocess.run([sys.executable, "-I", str(ROOT / "scripts" / "run_model.py"), "--provider", "ollama",
                            "--model", MODEL, "--items", str(ROOT / items), "--sets",
                            str(ROOT / "data/processed/analysis_sets.json"), "--set", set_name,
                            "--prompt", str(ROOT / prompt), "--language", lang, "--out", str(out),
                            "--max-tokens", "64", "--temperature", "0", "--seed", "0", "--num-ctx", "4096",
                            "--num-gpu", "0", "--logprobs"])
    print("\nfinished")
finally:
    ctypes.windll.kernel32.SetThreadExecutionState(0x80000000)
    lock.unlink(missing_ok=True)
