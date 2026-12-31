"""Graphe LangGraph de l'architecture multi-agent."""
from langgraph.checkpoint.memory import InMemorySaver
from langgraph.graph import END, START, StateGraph

from .nodes import MAX_ITERATIONS, creer_noeuds
from .state import Etat


def construire(llm=None, agents=None):
    if llm is None:
        from ..llm import get_llm
        llm = get_llm()
    if agents is None:
        from ..agents import document_agent, sql_agent, web_agent
        agents = {nom: (lambda q, m=module: m.run(q, llm)) for nom, module in
                  (("documents", document_agent), ("sql", sql_agent), ("web", web_agent))}

    graphe = StateGraph(Etat)
    for nom, noeud in creer_noeuds(llm, agents).items():
        graphe.add_node(nom, noeud)
    graphe.add_edge(START, "garde_fou")
    graphe.add_conditional_edges("garde_fou", lambda e: "finaliser" if e["refus"] else "planifier")
    graphe.add_conditional_edges("planifier", lambda e: "finaliser" if e.get("refus") else "deleguer")
    graphe.add_edge("deleguer", "synthetiser")
    graphe.add_edge("synthetiser", "reflechir")
    graphe.add_conditional_edges(
        "reflechir",
        lambda e: "finaliser" if e["valide"] or e["iteration"] >= MAX_ITERATIONS else "planifier")
    graphe.add_edge("finaliser", END)
    return graphe.compile(checkpointer=InMemorySaver())


def demander(graphe, question: str, conversation: str = "defaut") -> dict:
    """Pose une question ; la même conversation partage la mémoire."""
    depart = {"question": question, "taches": [], "resultats": [], "sources": [], "reponse": "",
              "critique": "", "iteration": 0, "valide": False, "refus": "", "trace": []}
    return graphe.invoke(depart, {"configurable": {"thread_id": conversation}})
