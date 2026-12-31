"""Étape 5 : Indexing & Storage (ChromaDB persistant, index HNSW, distance cosinus)."""
import chromadb

from .config import CHROMA_DIR, COLLECTION_NAME
from .embeddings import embed_passages


def get_client():
    return chromadb.PersistentClient(path=str(CHROMA_DIR))


def get_collection():
    return get_client().get_or_create_collection(
        name=COLLECTION_NAME, metadata={"hnsw:space": "cosine"}
    )


def index_chunks(chunks: list[dict], batch_size: int = 64, reset: bool = True):
    """Calcule les embeddings des chunks et les stocke dans Chroma (avec leurs métadonnées)."""
    client = get_client()
    if reset:
        try:
            client.delete_collection(COLLECTION_NAME)
        except Exception:
            pass
    collection = client.get_or_create_collection(
        name=COLLECTION_NAME, metadata={"hnsw:space": "cosine"}
    )
    for start in range(0, len(chunks), batch_size):
        batch = chunks[start : start + batch_size]
        texts = [c["text"] for c in batch]
        collection.add(
            ids=[c["id"] for c in batch],
            documents=texts,
            embeddings=embed_passages(texts),
            metadatas=[c["metadata"] for c in batch],
        )
    return collection


def index_stats() -> dict:
    """Nombre de vecteurs indexés, dimension et type d'index (pour la fiche-réponse)."""
    col = get_collection()
    count = col.count()
    dim = None
    if count:
        emb = col.get(limit=1, include=["embeddings"])["embeddings"]
        dim = len(emb[0])
    return {"n_vectors": count, "dimension": dim, "index": "HNSW", "metric": "cosine"}
