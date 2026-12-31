"""Agent Web : informations externes et récentes."""
from ..llm import get_llm
from ..tools.web_tool import search_web
from .base import agent_recherche

REFORMULATION = ("Reformule la question en une requête de moteur de recherche courte et précise. "
                 "Réponds avec la requête seule.")


def run(question: str, llm=None) -> dict:
    return agent_recherche("web", question, search_web, llm or get_llm(), REFORMULATION)
