"""Essai des outils : python -m scripts.essayer_outils "votre question" """
import sys

from src.evaluation.metrics import measure
from src.tools.document_tool import search_documents
from src.tools.sql_tool import query_database

question = " ".join(sys.argv[1:]) or "Quel modèle obtient le meilleur score Spearman sur STSb ?"
with measure() as metrics:
    sql = query_database(question)
    documents = search_documents(question)
print("SQL :", sql["sql"], "\n     ", sql["contenu"] or sql["erreur"])
print("Documents :", documents["sources"] or documents["erreur"])
print("Mesures :", metrics.to_dict())
