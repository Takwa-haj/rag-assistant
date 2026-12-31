"""Paramètres centraux du projet RAG (configuration Groq uniquement)."""
from pathlib import Path
import os

from dotenv import load_dotenv

ROOT = Path(__file__).resolve().parent.parent
load_dotenv(ROOT / ".env", override=False)

PDF_DIR = ROOT / "data" / "pdfs"
CHROMA_DIR = ROOT / "chroma_db"
COLLECTION_NAME = "rag_nlp_corpus"

CORPUS = {
    "attention_is_all_you_need.pdf": (
        "Attention Is All You Need (Vaswani et al., 2017)",
        "https://arxiv.org/pdf/1706.03762",
    ),
    "sentence_bert.pdf": (
        "Sentence-BERT: Sentence Embeddings using Siamese BERT-Networks (Reimers & Gurevych, 2019)",
        "https://arxiv.org/pdf/1908.10084",
    ),
    "dense_passage_retrieval.pdf": (
        "Dense Passage Retrieval for Open-Domain Question Answering (Karpukhin et al., 2020)",
        "https://arxiv.org/pdf/2004.04906",
    ),
}

CHUNK_SIZE = 800
CHUNK_OVERLAP = 120
EMBEDDING_MODEL = "intfloat/multilingual-e5-small"
QUERY_PREFIX = "query: "
PASSAGE_PREFIX = "passage: "
TOP_K = 4
MIN_SIMILARITY = 0.75

# Groq uniquement. L'ancien modèle llama-3.3-70b-versatile est retiré ;
# GPT-OSS 120B est le modèle de production recommandé dans le catalogue Groq.
GROQ_BASE_URL = "https://api.groq.com/openai/v1"
GROQ_API_KEY = os.getenv("GROQ_API_KEY", "").strip()
LLM_PROVIDER = "groq"
LLM_MODEL = os.getenv("LLM_MODEL", "openai/gpt-oss-120b").strip()
LLM_TEMPERATURE = 0.1
LLM_TIMEOUT = 60

NO_ANSWER_TOKEN = "INFORMATION_INSUFFISANTE"
NO_ANSWER_MESSAGE = (
    "Je ne peux pas répondre : les documents du corpus ne contiennent pas "
    "d'information suffisante sur cette question."
)
