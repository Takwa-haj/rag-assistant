"""Outil Documents : réutilise le retriever du RAG classique."""
from ..config import MIN_SIMILARITY, TOP_K
from ..retrieval import retrieve


def search_documents(question: str, k: int = TOP_K) -> dict:
    """Recherche des passages dans les trois articles du corpus."""
    try:
        chunks = retrieve(question, k)
    except Exception as exc:  # index absent, modèle non chargé...
        return {"outil": "documents", "ok": False, "contenu": "", "sources": [], "erreur": str(exc)}
    ok = bool(chunks) and chunks[0]["score"] >= MIN_SIMILARITY
    retenus = chunks if ok else []
    sources = [f"{c['metadata']['source']} p.{c['metadata']['page']}" for c in retenus]
    contenu = "\n\n".join(f"[{source}]\n{c['text']}" for source, c in zip(sources, retenus))
    passages = [{"source": s, "texte": c["text"]} for s, c in zip(sources, retenus)]
    return {"outil": "documents", "ok": ok, "contenu": contenu, "sources": sources, "passages": passages,
            "erreur": None if ok else "Aucun passage assez pertinent."}
