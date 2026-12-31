"""Orchestration du pipeline RAG complet (construction de l'index + question/réponse)."""
from .chunking import build_splitter, chunk_document
from .config import MIN_SIMILARITY, NO_ANSWER_MESSAGE, TOP_K
from .generation import generate_answer
from .ingestion import extract_pages, load_documents
from .retrieval import retrieve
from .vectorstore import index_chunks, index_stats


def build_index() -> dict:
    """Étapes 1 à 5 : charge, parse, découpe, vectorise et indexe tout le corpus."""
    docs = load_documents()
    splitter = build_splitter()
    all_chunks, per_doc = [], []
    for doc in docs:
        pages = extract_pages(doc)
        chunks = chunk_document(doc, pages, splitter)
        per_doc.append({"source": doc["source"], "pages": doc["n_pages"], "chunks": len(chunks)})
        all_chunks.extend(chunks)
    if not all_chunks:
        raise ValueError(
            "Aucun texte exploitable n'a été extrait des PDF. "
            "Vérifiez les fichiers dans data/pdfs/."
        )
    index_chunks(all_chunks, reset=True)
    return {"documents": per_doc, "n_chunks": len(all_chunks), **index_stats()}


def answer_question(question: str, k: int = TOP_K) -> dict:
    """Étapes 6 à 8 : retrieval -> prompt -> génération. Refuse sans LLM si le meilleur
    chunk est trop peu similaire (garde-fou « information insuffisante »)."""
    if not isinstance(question, str) or not question.strip():
        raise ValueError("La question ne peut pas être vide.")
    if not isinstance(k, int) or k < 1:
        raise ValueError("Le paramètre k doit être un entier supérieur ou égal à 1.")
    chunks = retrieve(question.strip(), k)
    if not chunks or chunks[0]["score"] < MIN_SIMILARITY:
        return {"answer": NO_ANSWER_MESSAGE, "sufficient": False, "sources": [],
                "retrieved": chunks, "prompt": None}
    result = generate_answer(question, chunks)
    result["retrieved"] = chunks
    return result
