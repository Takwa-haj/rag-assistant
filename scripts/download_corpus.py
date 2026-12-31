"""Télécharge les 3 PDF du corpus (arXiv) dans data/pdfs/."""
import sys
import urllib.request
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from src.config import CORPUS, PDF_DIR  # noqa: E402


def main():
    PDF_DIR.mkdir(parents=True, exist_ok=True)
    for filename, (title, url) in CORPUS.items():
        dest = PDF_DIR / filename
        if dest.exists():
            print(f"✓ déjà présent : {filename}")
            continue
        print(f"↓ {title}\n  {url}")
        req = urllib.request.Request(url, headers={"User-Agent": "Mozilla/5.0 (RAG mini-projet)"})
        with urllib.request.urlopen(req, timeout=60) as r:
            dest.write_bytes(r.read())
        print(f"  -> {dest} ({dest.stat().st_size // 1024} Ko)")


if __name__ == "__main__":
    main()
