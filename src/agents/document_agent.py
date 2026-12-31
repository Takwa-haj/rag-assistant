"""Agent Documents : les trois articles du corpus."""
from ..llm import get_llm
from ..tools.document_tool import search_documents
from .base import agent_recherche

REFORMULATION = ("Reformule la question en une requête de recherche courte, en anglais, "
                 "pour des articles de NLP. Réponds avec la requête seule.")


def run(question: str, llm=None) -> dict:
    return agent_recherche("documents", question, search_documents, llm or get_llm(), REFORMULATION)
