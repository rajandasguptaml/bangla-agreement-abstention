"""Assemble a Hugging Face Space folder for the app (default space/, git-ignored). Uploads nothing.

The Space needs the study's derived data (data/answers.csv: model answers and correct letters;
data/questions.json: question text). Both derive from BanglaMedQA / MMedBench, whose licences are not
resolved (MMedBench: CC BY-NC 4.0). They are copied only with --include-data, which the author passes
after checking both licences. Without them the Space cannot start tab 1, so do not deploy without them.

No key or token is ever copied: the author adds GROQ_API_KEY and/or HF_TOKEN in the Space settings as secrets.

Usage: python -I app/build_space.py [--out space] [--include-data]
"""
import argparse
import shutil
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
FILES = ["app/__init__.py", "app/core.py", "app/streamlit_app.py", "app/prompts/conf_bn_v1.json",
         "app/prompts/conf_en_v1.json", "code/agreement.py", "code/analyze.py", "code/guarantee.py",
         "results/certified_primary.json", "LICENSE",
         "app/ui.css", ".streamlit/config.toml", "app/accounts.py", "app/shell.py",
         "app/brand/logo_light.svg", "app/brand/logo_dark.svg", "app/brand/icon_light.svg", "app/brand/icon_dark.svg",
         "app/static/NotoSansBengali.ttf", "app/static/NotoSansBengali-OFL.txt"]
DATA = ["data/answers.csv", "data/questions.json"]
HEADER = """---
title: CERTA
emoji: ⚖️
colorFrom: blue
colorTo: gray
sdk: streamlit
sdk_version: {version}
app_file: app/streamlit_app.py
pinned: false
license: mit
---

Research demo for the paper on certified abstention for Bangla medical questions. Not a clinical tool.

- Paper: in preparation; code and citation will be linked when it is out.
- Live questions: gpt-oss-120b on Groq, through the Space secrets GROQ_API_KEY (Groq directly, free tier) and
  HF_TOKEN (Hugging Face credits, routed to Groq). They are tried in PROVIDER_ORDER (default "groq,hf"): when
  Groq's daily quota is used up the question goes through Hugging Face. Visitors may paste their own Groq key or
  Hugging Face token instead (never stored). DAILY_LIMIT caps questions on the owner's credits (default 30
  a day) and PER_VISITOR_LIMIT per visit (default 5). Set COUNTER_PATH and EVENTS_PATH under /data (persistent
  storage) to keep the counts across restarts.
- Licences: the code is MIT. The recorded questions come from BanglaMedQA (licence being confirmed) and
  MMedBench (CC BY-NC 4.0), so any build that includes them is for non-commercial research use only. Without
  data/answers.csv Practise and the researchers' replay say the recorded questions are not included; Home, Ask
  and the results table run as usual. Bangla font: Noto Sans Bengali
  (SIL Open Font License 1.1, licence file in app/static).
- Sign-in is off (ACCOUNTS unset).
"""


def build(out, include_data, version):
    out = Path(out)
    if out.exists():
        shutil.rmtree(out)
    for f in FILES + (DATA if include_data else []):
        dst = out / f
        dst.parent.mkdir(parents=True, exist_ok=True)
        shutil.copy2(ROOT / f, dst)
    shutil.copy2(ROOT / "app" / "requirements.txt", out / "requirements.txt")
    (out / "README.md").write_text(HEADER.format(version=version), encoding="utf-8")
    return sorted(str(p.relative_to(out)) for p in out.rglob("*") if p.is_file())


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default=str(ROOT / "space"))
    ap.add_argument("--include-data", action="store_true")
    a = ap.parse_args()
    import streamlit
    files = build(a.out, a.include_data, streamlit.__version__)
    print(f"{a.out}: {len(files)} files" + ("" if a.include_data else " (no data: licence check pending)"))
