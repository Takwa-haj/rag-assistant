"""Outil SQL : question en langage naturel -> SELECT -> résultats."""
import json
import re

from database.connection import executer_select

from ..llm import get_llm, invoke

SCHEMA = """articles(id, titre, annee, conference, url)
modeles(id, article_id -> articles.id, nom, type, propose_par_article)  -- 0 = méthode de référence
resultats(id, modele_id -> modeles.id, jeu_donnees, metrique, score, tableau_source)"""

PROMPT = """Tu traduis une question en UNE requête SELECT MariaDB.
Schéma :
{schema}

Valeurs existantes (utilise-les exactement) :
{valeurs}

Articles (filtre par articles.id, jamais par LIKE sur le titre : « DPR » n'y figure pas) :
1 = Transformer, 2 = Sentence-BERT, 3 = DPR.
N'ajoute aucun filtre sur les articles si la question porte sur tous.

Règles : réponds avec la requête seule, sans explication. Ne compare des scores qu'à
jeu de données et métrique identiques. Inclus les colonnes utiles pour comprendre le
résultat. Si la base ne peut pas répondre, réponds exactement AUCUNE."""


def _valeurs() -> str:
    """Noms exacts présents dans la base, pour que le modèle ne les invente pas."""
    colonnes = (("nom", "modeles"), ("jeu_donnees", "resultats"), ("metrique", "resultats"))
    valeurs = {col: [l[col] for l in executer_select(f"SELECT DISTINCT {col} FROM {table}")]
               for col, table in colonnes}
    return json.dumps(valeurs, ensure_ascii=False)


def _nettoyer(texte: str) -> str:
    bloc = re.search(r"```(?:sql)?\s*(.*?)```", texte, re.DOTALL | re.IGNORECASE)
    return (bloc.group(1) if bloc else texte).strip()


def _resultat(ok, contenu="", sql=None, erreur=None) -> dict:
    return {"outil": "sql", "ok": ok, "contenu": contenu, "sql": sql, "erreur": erreur,
            "sources": ["Base MySQL rag_agentic"] if ok else []}


def query_database(question: str, llm=None, max_essais: int = 2) -> dict:
    """Interroge la base des articles, modèles et scores. Corrige la requête en cas d'échec."""
    try:
        valeurs = _valeurs()
        llm = llm or get_llm()
    except Exception as exc:
        return _resultat(False, erreur=f"Outil SQL indisponible : {exc}")

    messages = [("system", PROMPT.format(schema=SCHEMA, valeurs=valeurs)), ("human", question)]
    sql, erreur = None, None
    for _ in range(max_essais):
        try:
            sql = _nettoyer(invoke(llm, messages))
            if sql.upper().startswith("AUCUNE"):
                return _resultat(False, erreur="La base ne contient pas cette information.")
            lignes = executer_select(sql)
            if lignes:
                return _resultat(True, json.dumps(lignes, ensure_ascii=False, default=str), sql)
            erreur = "La requête ne retourne aucune ligne."
        except Exception as exc:
            erreur = str(exc)
        messages += [("ai", sql or ""), ("human", f"Échec : {erreur} Corrige la requête.")]
    return _resultat(False, sql=sql, erreur=erreur)
