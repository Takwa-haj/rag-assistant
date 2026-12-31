"""Étape 6 : Retrieval (recherche sémantique Top-k par similarité cosinus)."""
from .config import TOP_K
from .embeddings import embed_query
from .vectorstore import get_collection


def retrieve(question: str, k: int = TOP_K) -> list[dict]:
    """Vectorise la question et retourne les k chunks les plus proches, triés par score décroissant.
    Chaque résultat : {'text', 'metadata', 'score'} avec score = 1 - distance cosinus."""
    col = get_collection()
    if col.count() == 0:
        return []
    res = col.query(
        query_embeddings=[embed_query(question)],
        n_results=min(k, col.count()),
        include=["documents", "metadatas", "distances"],
    )
    return [
        {"text": doc, "metadata": meta, "score": round(1.0 - dist, 4)}
        for doc, meta, dist in zip(res["documents"][0], res["metadatas"][0], res["distances"][0])
    ]
