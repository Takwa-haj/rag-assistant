"""Exécute les questions communes :
python -m src.evaluation.comparison classique|agentique_docs|agentique_complet|agent_unique
Reprend où il s'est arrêté (quota Groq) : les réponses déjà obtenues sont conservées."""
import argparse
import json
import re
import time
from pathlib import Path

from ..config import LLM_MODEL, LLM_TEMPERATURE, ROOT, TOP_K
from .metrics import measure

CONFIGURATIONS = ("classique", "agentique_docs", "agentique_complet", "agent_unique")
QUESTIONS = Path(__file__).with_name("questions.json")
ERREUR_TECHNIQUE = re.compile(
    r"429|rate.?limit|timed? ?out|connection|API_KEY|indisponible|Can't connect", re.IGNORECASE)


def creer_systeme(configuration):
    """Retourne une fonction question -> (réponse, sources, trace)."""
    from ..embeddings import get_model
    get_model()  # chargé avant les mesures

    if configuration == "classique":
        from ..pipeline import answer_question

        def classique(question, _id):
            r = answer_question(question, TOP_K)
            sources = [f"{s['metadata']['source']} p.{s['metadata']['page']}" for s in r["sources"]]
            return r["answer"], sources, []
        return classique

    from ..agents import document_agent
    from ..graph.workflow import construire, demander
    from ..llm import get_llm
    llm = get_llm()
    agents = None
    if configuration == "agentique_docs":
        agents = {"documents": lambda q: document_agent.run(q, llm)}
    if configuration == "agent_unique":
        from ..graph.single_agent import construire as construire_unique
        graphe = construire_unique(llm)
    else:
        graphe = construire(llm, agents)

    def agentique(question, identifiant):
        etat = demander(graphe, question, identifiant)  # conversation neuve par question
        return etat["reponse"], [s["source"] for s in etat["sources"]], etat["trace"]
    return agentique


def executer(configuration, systeme, dossier: Path, pause: float = 0):
    sortie = dossier / f"{configuration}.json"
    faits = json.loads(sortie.read_text(encoding="utf-8"))["resultats"] if sortie.exists() else []
    deja = {r["id"] for r in faits}
    for q in json.loads(QUESTIONS.read_text(encoding="utf-8")):
        if q["id"] in deja:
            continue
        with measure() as metrics:
            reponse, sources, trace = systeme(q["question"], q["id"])
        panne = next((ligne for ligne in trace
                      if "échec (" in ligne and ERREUR_TECHNIQUE.search(ligne)), None)
        if panne:  # une panne ne doit pas compter comme une mauvaise réponse
            raise RuntimeError(f"{q['id']} : {panne}")
        faits.append({**q, "reponse": reponse, "sources": sources, "trace": trace, **metrics.to_dict()})
        dossier.mkdir(parents=True, exist_ok=True)
        sortie.write_text(json.dumps(
            {"modele": LLM_MODEL, "temperature": LLM_TEMPERATURE, "top_k": TOP_K, "resultats": faits},
            ensure_ascii=False, indent=1), encoding="utf-8")
        print(q["id"], metrics.to_dict())
        time.sleep(pause)


def main():
    analyse = argparse.ArgumentParser(description=__doc__)
    analyse.add_argument("configuration", choices=CONFIGURATIONS)
    analyse.add_argument("--pause", type=float, default=5, help="secondes entre deux questions")
    args = analyse.parse_args()
    executer(args.configuration, creer_systeme(args.configuration), ROOT / "reports", args.pause)


if __name__ == "__main__":
    main()
