"""Conversation en terminal : python -m scripts.chat"""
from src.evaluation.metrics import measure
from src.graph.workflow import construire, demander

graphe = construire()
while question := input("\nQuestion (Entrée pour quitter) : ").strip():
    try:
        with measure() as metrics:
            etat = demander(graphe, question)
    except Exception as exc:  # quota Groq, réseau...
        print("Erreur :", exc)
        continue
    print("\n" + etat["reponse"])
    for source in etat["sources"]:
        print(f"  [{source['ref']}] {source['agent']} : {source['source']}")
    print("Trace :", *etat["trace"], sep="\n  ")
    print("Mesures :", metrics.to_dict())
