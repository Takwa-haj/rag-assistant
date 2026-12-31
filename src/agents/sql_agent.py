"""Agent SQL : interroge la base et formule la réponse."""
from ..config import NO_ANSWER_TOKEN
from ..llm import get_llm, invoke
from ..tools.sql_tool import query_database
from .base import REGLES, resultat


def run(question: str, llm=None) -> dict:
    trace = []
    try:
        llm = llm or get_llm()
        trouve = query_database(question, llm)
        trace.append(f"requête SQL : {trouve['sql']}")
        if not trouve["ok"]:
            return resultat("sql", False, trace=trace, erreur=trouve["erreur"])
        reponse = invoke(llm, [("system", REGLES), ("human",
            f"Question : {question}\nRequête : {trouve['sql']}\nLignes : {trouve['contenu']}")])
    except Exception as exc:
        return resultat("sql", False, trace=trace, erreur=str(exc))
    ok = NO_ANSWER_TOKEN not in reponse
    sources = [{"ref": "SQL", "source": "Base MySQL rag_agentic"}] if ok else []
    return resultat("sql", ok, reponse if ok else "", sources, trace,
                    None if ok else "Résultat SQL insuffisant.")
