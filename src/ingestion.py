"""Étapes 1 et 2 : Loading + Parsing (PyMuPDF) & Preprocessing."""
from pathlib import Path

try:
    import pymupdf as fitz  # PyMuPDF >= 1.24.3
except ImportError:  # anciennes versions
    import fitz

from .config import CORPUS, PDF_DIR
from .preprocessing import clean_text


def load_documents(pdf_dir: Path = PDF_DIR) -> list[dict]:
    """ÉTAPE 1 – Loading : liste les PDF du corpus présents sur disque et vérifie qu'ils existent.
    Retourne [{'path', 'source', 'title', 'url', 'n_pages'}]."""
    docs = []
    for filename, (title, url) in CORPUS.items():
        path = pdf_dir / filename
        if not path.exists():
            raise FileNotFoundError(
                f"{path} introuvable. Lancez d'abord : python scripts/download_corpus.py"
            )
        try:
            with fitz.open(path) as pdf:
                n_pages = pdf.page_count
        except Exception as exc:
            raise ValueError(
                f"Le fichier {path} n'est pas un PDF lisible. "
                "Supprimez-le puis relancez scripts/download_corpus.py."
            ) from exc
        if n_pages < 1:
            raise ValueError(f"Le PDF {path} ne contient aucune page.")
        docs.append({"path": path, "source": filename, "title": title, "url": url, "n_pages": n_pages})
    return docs


def extract_pages(doc: dict) -> list[dict]:
    """ÉTAPE 2 – Parsing & Preprocessing : extrait le texte page par page (PyMuPDF)
    puis le nettoie avec clean_text. Retourne [{'page', 'text'}] (pages vides ignorées)."""
    pages = []
    with fitz.open(doc["path"]) as pdf:
        for i, page in enumerate(pdf, start=1):
            text = clean_text(page.get_text("text"))
            if text:
                pages.append({"page": i, "text": text})
    return pages
