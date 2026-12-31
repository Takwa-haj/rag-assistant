"""Construit l'index et affiche les valeurs réelles demandées dans la fiche-réponse
(documents/pages, texte extrait, chunks + métadonnées, nombre de vecteurs, dimension)."""
import sys
from pathlib import Path

if hasattr(sys.stdout, "reconfigure"):
    sys.stdout.reconfigure(encoding="utf-8")
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from src.chunking import chunk_document  # noqa: E402
from src.config import CHUNK_OVERLAP, CHUNK_SIZE  # noqa: E402
from src.ingestion import extract_pages, load_documents  # noqa: E402
from src.pipeline import build_index  # noqa: E402


def main():
    docs = load_documents()
    print("=== [Capture Q2] Documents chargés ===")
    for d in docs:
        print(f"- {d['source']} | {d['n_pages']} pages | {d['url']}")
    print(f"TOTAL pages : {sum(d['n_pages'] for d in docs)}")

    first = docs[0]
    pages = extract_pages(first)
    print(f"\n=== [Capture Q5] Extrait nettoyé : {first['source']}, page {pages[1]['page']} ===")
    print(pages[min(1, len(pages) - 1)]["text"][:900])

    print("\n=== [Capture Q8] Deux chunks réels + métadonnées ===")
    for c in chunk_document(first, pages)[3:5]:
        print(f"id       : {c['id']}\nmetadata : {c['metadata']}\ntexte    : {c['text']}\n")

    print("=== Indexation (embeddings + Chroma) ===")
    report = build_index()
    for d in report["documents"]:
        print(f"- {d['source']}: {d['pages']} pages -> {d['chunks']} chunks")
    print(f"chunk_size={CHUNK_SIZE} chunk_overlap={CHUNK_OVERLAP} (caractères)")
    print(f"[Capture Q10] chunks={report['n_chunks']} | vecteurs indexés={report['n_vectors']} "
          f"| dimension={report['dimension']} | index={report['index']} | métrique={report['metric']}")


if __name__ == "__main__":
    main()
