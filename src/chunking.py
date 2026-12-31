"""Étape 3 : Chunking & Metadata (LangChain Text Splitters)."""
from langchain_text_splitters import RecursiveCharacterTextSplitter

from .config import CHUNK_OVERLAP, CHUNK_SIZE


def build_splitter(chunk_size: int = CHUNK_SIZE, chunk_overlap: int = CHUNK_OVERLAP):
    return RecursiveCharacterTextSplitter(
        chunk_size=chunk_size,
        chunk_overlap=chunk_overlap,
        separators=["\n\n", "\n", ". ", " ", ""],  # paragraphe > ligne > phrase > mot
    )


def chunk_document(doc: dict, pages: list[dict], splitter=None) -> list[dict]:
    """Découpe chaque page séparément (la page reste ainsi exacte dans les métadonnées).
    Chaque chunk : {'id', 'text', 'metadata': {source, title, url, page, chunk_index}}."""
    splitter = splitter or build_splitter()
    chunks = []
    for page in pages:
        for piece in splitter.split_text(page["text"]):
            idx = len(chunks)
            chunks.append(
                {
                    "id": f"{doc['source']}::p{page['page']}::c{idx}",
                    "text": piece,
                    "metadata": {
                        "source": doc["source"],
                        "title": doc["title"],
                        "url": doc["url"],
                        "page": page["page"],
                        "chunk_index": idx,
                    },
                }
            )
    return chunks
