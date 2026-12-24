"""Stage 2: download the original MMedBench at a pinned revision and extract it.

Usage: python -I scripts/fetch_mmedbench.py <dest_dir>
<dest_dir> must be new or empty. The zip is listed and checked for unsafe
paths before anything is extracted.
"""
import hashlib
import io
import sys
import zipfile
from pathlib import Path

from huggingface_hub import hf_hub_download

sys.stdout = io.TextIOWrapper(sys.stdout.buffer, encoding="utf-8")
REPO, REV = "Henrychur/MMedBench", "d817c67d0bca216e63ea784fcf8a642c57bc372b"
dest = Path(sys.argv[1])
dest.mkdir(parents=True, exist_ok=True)
if any(dest.iterdir()):
    sys.exit(f"{dest} is not empty; refusing to overwrite")

for f in ["MMedBench.zip", "README.md"]:
    hf_hub_download(REPO, f, repo_type="dataset", revision=REV, local_dir=dest)
zpath = dest / "MMedBench.zip"
print("sha256:", hashlib.sha256(zpath.read_bytes()).hexdigest())

extract_to = (dest / "extracted").resolve()
with zipfile.ZipFile(zpath) as z:
    for info in z.infolist():
        target = (extract_to / info.filename).resolve()
        if extract_to not in target.parents and target != extract_to:
            sys.exit(f"unsafe path in zip: {info.filename!r}")
    for info in z.infolist():
        print(f"{info.file_size:>12}  {info.filename}")
    z.extractall(extract_to)
print("extracted to", extract_to)
