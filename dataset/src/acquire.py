"""Acquire the original UCI distribution with atomic replacement and SHA-256 provenance."""
import hashlib, json, shutil, urllib.request, zipfile
from pathlib import Path
ROOT = Path(__file__).resolve().parents[1]
URL = "https://archive.ics.uci.edu/static/public/231/pamap2+physical+activity+monitoring.zip"

def main():
    raw = ROOT / "datasets/raw"
    raw.mkdir(parents=True, exist_ok=True)
    dest = raw / "pamap2.zip"
    if not dest.exists():
        tmp = raw / "pamap2.part"
        with urllib.request.urlopen(URL, timeout=90) as r, tmp.open("wb") as f:
            shutil.copyfileobj(r, f, length=2**20)
        with zipfile.ZipFile(tmp) as z:
            if z.testzip() is not None: raise ValueError("Damaged ZIP")
        tmp.replace(dest)
    with dest.open("rb") as f:
        sha = hashlib.file_digest(f, "sha256").hexdigest()
    meta = ROOT / "datasets/source.json"
    if meta.exists() and json.loads(meta.read_text())["sha256"] != sha:
        raise ValueError("Fingerprint differs from recorded distribution")
    with zipfile.ZipFile(dest) as z:
        members = [m.filename for m in z.infolist() if not m.is_dir()]
        archives = [m for m in members if m.lower().endswith(".zip")]
        if len(archives) == 1:
            inner=raw/"recordings.zip"
            with z.open(archives[0]) as a, inner.with_suffix(".tmp").open("wb") as b: shutil.copyfileobj(a,b,2**20)
            inner.with_suffix(".tmp").replace(inner)
    meta.write_text(json.dumps(dict(source=URL,doi="10.24432/C5NW2H",sha256=sha,bytes=dest.stat().st_size,members=members),indent=2))
    print(sha, dest.stat().st_size,flush=True)
if __name__=="__main__":main()
