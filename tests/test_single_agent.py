import json

from langchain_core.messages import AIMessage

from src.graph.single_agent import construire
from src.graph.workflow import demander


class FauxLLM:
    def __init__(self, *reponses):
        self.reponses = list(reponses)

    def bind_tools(self, outils):
        return self

    def invoke(self, messages):
        return self.reponses.pop(0)


def test_agent_calls_tool_and_cites_source():
    appel = AIMessage(content="", tool_calls=[{"name": "web", "args": {"question": "q"}, "id": "1"}])
    llm = FauxLLM(appel, AIMessage(content="Fait [1]"), AIMessage(content=json.dumps({"valide": True})))
    outils = {"web": lambda q: {"ok": True, "erreur": None,
                                "passages": [{"source": "https://exemple.org", "texte": "x"}]}}
    etat = demander(construire(llm, outils), "question")
    assert etat["sources"][0]["source"] == "https://exemple.org" and etat["valide"]
