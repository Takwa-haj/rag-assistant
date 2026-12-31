"""Génère seed.sql à partir des tableaux des trois articles du corpus."""
from pathlib import Path

ARTICLES = [
    (1, "Attention Is All You Need", 2017, "NIPS", "https://arxiv.org/abs/1706.03762"),
    (2, "Sentence-BERT: Sentence Embeddings using Siamese BERT-Networks", 2019, "EMNLP", "https://arxiv.org/abs/1908.10084"),
    (3, "Dense Passage Retrieval for Open-Domain Question Answering", 2020, "EMNLP", "https://arxiv.org/abs/2004.04906"),
]
# (article, nom, type, propose par l'article)
MODELES, RESULTATS = [], []


def modele(article, nom, type_, propose):
    MODELES.append((len(MODELES) + 1, article, nom, type_, propose))
    return len(MODELES)


def resultat(modele_id, jeu, metrique, score, tableau):
    RESULTATS.append((len(RESULTATS) + 1, modele_id, jeu, metrique, score, tableau))


# Article 1, tableaux 2 et 4
for nom, en_de, en_fr in [("Transformer (base)", 27.3, 38.1), ("Transformer (big)", 28.4, 41.8)]:
    m = modele(1, nom, "traduction", 1)
    resultat(m, "WMT 2014 EN-DE", "BLEU", en_de, "Table 2")
    resultat(m, "WMT 2014 EN-FR", "BLEU", en_fr, "Table 2")
for nom, score in [("Transformer (4 couches, WSJ seul)", 91.3), ("Transformer (4 couches, semi-supervisé)", 92.7)]:
    resultat(modele(1, nom, "analyse syntaxique", 1), "WSJ section 23", "F1", score, "Table 4")

# Article 2, tableau 2 (moyennes)
for nom, score, propose in [
    ("Moyenne BERT", 46.35, 0), ("InferSent", 68.03, 0), ("Universal Sentence Encoder", 74.92, 0),
    ("SBERT-NLI-base", 77.03, 1), ("SBERT-NLI-large", 79.23, 1),
    ("SBERT-STSb-base", 84.67, 1), ("SBERT-STSb-large", 84.45, 1),
    ("SBERT-NLI-STSb-base", 85.35, 1), ("SBERT-NLI-STSb-large", 86.10, 1),
]:
    resultat(modele(2, nom, "embedding de phrases", propose), "STSb (test)", "Spearman", score, "Table 2")

# Article 3, tableaux 2 et 4. Ordre : NQ, TriviaQA, WQ, TREC, SQuAD
JEUX = ["Natural Questions", "TriviaQA", "WebQuestions", "CuratedTREC", "SQuAD"]
DPR = [
    ("BM25", 0, [59.1, 66.9, 55.0, 70.9, 68.8], [73.7, 76.7, 71.1, 84.1, 80.0], [32.6, 52.4, 29.9, 24.9, 38.1]),
    ("DPR (Single)", 1, [78.4, 79.4, 73.2, 79.8, 63.2], [85.4, 85.0, 81.4, 89.1, 77.2], [41.5, 56.8, 34.6, 25.9, 29.8]),
    ("BM25+DPR (Single)", 1, [76.6, 79.8, 71.0, 85.2, 71.5], [83.8, 84.5, 80.5, 92.7, 81.3], [39.0, 57.0, 35.2, 28.0, 36.7]),
    ("DPR (Multi)", 1, [79.4, 78.8, 75.0, 89.1, 51.6], [86.0, 84.7, 82.9, 93.9, 67.6], [41.5, 56.8, 42.4, 49.4, 24.1]),
    ("BM25+DPR (Multi)", 1, [78.0, 79.9, 74.7, 88.5, 66.2], [83.9, 84.4, 82.3, 94.1, 78.6], [38.8, 57.9, 41.1, 50.6, 35.8]),
]
for nom, propose, top20, top100, em in DPR:
    m = modele(3, nom, "recherche de passages", propose)
    for jeu, a, b, c in zip(JEUX, top20, top100, em):
        resultat(m, jeu, "Top-20 accuracy", a, "Table 2")
        resultat(m, jeu, "Top-100 accuracy", b, "Table 2")
        resultat(m, jeu, "Exact Match", c, "Table 4")


def valeur(v):
    return "'" + v.replace("'", "''") + "'" if isinstance(v, str) else str(v)


def insertion(table, colonnes, lignes):
    corps = ",\n".join("(" + ", ".join(map(valeur, ligne)) + ")" for ligne in lignes)
    return f"INSERT INTO {table} ({colonnes}) VALUES\n{corps};\n"


sql = "-- Généré par generer_seed.py\nSET NAMES utf8mb4;\nUSE rag_agentic;\n\n" + "\n".join([
    insertion("articles", "id, titre, annee, conference, url", ARTICLES),
    insertion("modeles", "id, article_id, nom, type, propose_par_article", MODELES),
    insertion("resultats", "id, modele_id, jeu_donnees, metrique, score, tableau_source", RESULTATS),
])
Path(__file__).with_name("seed.sql").write_text(sql, encoding="utf-8")
print(len(MODELES), "modèles,", len(RESULTATS), "résultats")
