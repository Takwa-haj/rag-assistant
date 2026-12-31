"""Évalue le RAG classique (référence) : python -m src.evaluation.rag_evaluation"""
import json

from scripts.run_tests import TESTS
from src.config import LLM_MODEL, LLM_TEMPERATURE, ROOT, TOP_K
from src.embeddings import get_model
from src.evaluation.metrics import measure
from src.pipeline import answer_question


def main():
    get_model()  # chargé avant la mesure pour ne pas fausser la première durée
    rows = []
    for test in TESTS:
        with measure() as metrics:
            result = answer_question(test["question"], TOP_K)
        rows.append({
            "id": test["id"], "question": test["question"], "attendue": test["expected"],
            "reponse": result["answer"], "suffisant": result["sufficient"],
            "sources": [f"{s['metadata']['source']} p.{s['metadata']['page']}" for s in result["sources"]],
            **metrics.to_dict(),
        })
        print(test["id"], metrics.to_dict())
    output = ROOT / "reports" / "rag_classique.json"
    output.write_text(json.dumps(
        {"modele": LLM_MODEL, "temperature": LLM_TEMPERATURE, "top_k": TOP_K, "resultats": rows},
        ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"Résultats : {output}")


if __name__ == "__main__":
    main()
