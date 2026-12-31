import sys
from pathlib import Path

from langchain_core.messages import AIMessage

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from src.agents.base import agent_recherche  # noqa: E402


class FauxLLM:
    def __init__(self, *reponses):
        self.reponses = list(reponses)

    def invoke(self, messages):
        return AIMessage(content=self.reponses.pop(0))


def chercher(requete):
    return {"ok": True, "erreur": None,
            "passages": [{"source": "a.pdf p.1", "texte": "x"}, {"source": "b.pdf p.2", "texte": "y"}]}


def test_only_cited_sources_are_kept():
    result = agent_recherche("documents", "q", chercher, FauxLLM("Réponse [2] [9]."), "r")
    assert result["sources"] == [{"ref": 2, "source": "b.pdf p.2"}]


def test_reformulates_then_stops_at_limit():
    llm = FauxLLM("INFORMATION_INSUFFISANTE", "nouvelle requête", "INFORMATION_INSUFFISANTE")
    result = agent_recherche("documents", "q", chercher, llm, "r")
    assert not result["ok"] and len(result["trace"]) == 2
    assert "nouvelle requête" in result["trace"][1]
