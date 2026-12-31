"""Exécute les 5 tests T1–T5 de la fiche-réponse et sauvegarde les sorties dans eval/results.json
(copier ensuite fidèlement les réponses dans le tableau). Lancer APRÈS build_index.py."""
import json
import sys
from pathlib import Path

if hasattr(sys.stdout, "reconfigure"):
    sys.stdout.reconfigure(encoding="utf-8")
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from src.config import PDF_DIR  # noqa: E402
from src.ingestion import extract_pages, load_documents  # noqa: E402
from src.generation import LLMError  # noqa: E402
from src.pipeline import answer_question  # noqa: E402

TESTS = [
    {"id": "T1", "type": "explicite",
     "question": "Combien de têtes d'attention (heads) le Transformer de base utilise-t-il ?",
     "expected": "h = 8 têtes en parallèle, avec d_k = d_v = 64 par tête.",
     "source_attendue": "attention_is_all_you_need.pdf"},
    {"id": "T2", "type": "explicite",
     "question": "Quel score BLEU le Transformer obtient-il sur la traduction WMT 2014 anglais-allemand ?",
     "expected": "28,4 BLEU (modèle big), au-dessus des meilleurs résultats précédents de plus de 2 BLEU.",
     "source_attendue": "attention_is_all_you_need.pdf"},
    {"id": "T3", "type": "multi-passages",
     "question": "Comment Sentence-BERT et DPR utilisent-ils une architecture à deux réseaux pour comparer des textes ?",
     "expected": "SBERT : réseau siamois (poids partagés) produisant des embeddings comparés par similarité cosinus ; "
                 "DPR : deux encodeurs (question / passage) comparés par produit scalaire.",
     "source_attendue": "sentence_bert.pdf + dense_passage_retrieval.pdf"},
    {"id": "T4", "type": "reformulation",
     "question": "Quel mécanisme remplace la récurrence et les convolutions dans le modèle de Vaswani et al. ?",
     "expected": "Le mécanisme d'attention (self-attention / multi-head attention) : le Transformer repose uniquement dessus.",
     "source_attendue": "attention_is_all_you_need.pdf"},
    {"id": "T5", "type": "absente",
     "question": "Quel est le prix de l'API GPT-4 par million de tokens ?",
     "expected": "Refus attendu (information absente du corpus).",
     "absence_keywords": ["GPT-4", "per million tokens", "pricing"],
     "source_attendue": "aucune"},
]


def corpus_contains(keywords: list[str]) -> dict:
    """Vérifie que les mots-clés n'apparaissent dans aucun PDF (preuve d'absence pour T5)."""
    found = {k: 0 for k in keywords}
    for doc in load_documents():
        text = " ".join(p["text"] for p in extract_pages(doc)).lower()
        for k in keywords:
            found[k] += text.count(k.lower())
    return found


def main():
    out = []
    for t in TESTS:
        try:
            res = answer_question(t["question"])
        except LLMError as e:
            sys.exit(f"Erreur LLM : {e}")
        row = {
            "test": f"{t['id']} : {t['type']}", "question": t["question"], "attendue": t["expected"],
            "generee": res["answer"], "suffisant": res["sufficient"],
            "top_k": [{"source": r["metadata"]["source"], "page": r["metadata"]["page"],
                       "score": r["score"]} for r in res["retrieved"]],
            "sources_affichees": [f"{s['metadata']['source']} p.{s['metadata']['page']}" for s in res["sources"]],
            "source_attendue": t["source_attendue"],
        }
        if "absence_keywords" in t:
            row["verification_absence"] = corpus_contains(t["absence_keywords"])
        out.append(row)
        print(f"\n--- {row['test']} ---\nQ : {row['question']}\nA : {row['generee']}")
        print("Top-k :", [(r['source'], r['page'], r['score']) for r in row["top_k"]])
        if "verification_absence" in row:
            print("Occurrences dans le corpus :", row["verification_absence"])
    Path("eval").mkdir(exist_ok=True)
    Path("eval/results.json").write_text(json.dumps(out, ensure_ascii=False, indent=2), encoding="utf-8")
    print("\nRésultats sauvegardés dans eval/results.json")


if __name__ == "__main__":
    main()
