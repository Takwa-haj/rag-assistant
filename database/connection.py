"""Accès MySQL/MariaDB en lecture seule."""
import os
import re

import pymysql

from src import config  # noqa: F401  (charge .env)

MAX_LIGNES = 50
INTERDITS = re.compile(
    r"\b(insert|update|delete|drop|alter|create|truncate|grant|revoke|replace|"
    r"outfile|dumpfile|load_file|sleep|benchmark)\b", re.IGNORECASE)


def valider_select(sql: str) -> str:
    """Refuse tout ce qui n'est pas une seule requête de lecture."""
    requete = sql.strip().rstrip(";").strip()
    if ";" in requete:
        raise ValueError("Une seule requête est autorisée.")
    if not re.match(r"(select|with)\b", requete, re.IGNORECASE):
        raise ValueError("Seules les requêtes SELECT sont autorisées.")
    if INTERDITS.search(requete):
        raise ValueError("Mot-clé interdit dans la requête.")
    return requete


def executer_select(sql: str) -> list[dict]:
    requete = valider_select(sql)
    connexion = pymysql.connect(
        host=os.getenv("MYSQL_HOST", "localhost"),
        port=int(os.getenv("MYSQL_PORT", "3306")),
        user=os.getenv("MYSQL_USER", "rag_lecture"),
        password=os.getenv("MYSQL_PASSWORD", ""),
        database=os.getenv("MYSQL_DATABASE", "rag_agentic"),
        charset="utf8mb4",
        cursorclass=pymysql.cursors.DictCursor,
        connect_timeout=5,
        read_timeout=10,
    )
    try:
        with connexion.cursor() as curseur:
            curseur.execute(requete)
            return list(curseur.fetchmany(MAX_LIGNES))
    finally:
        connexion.close()


if __name__ == "__main__":
    for ligne in executer_select(
        "SELECT a.titre, COUNT(r.id) AS resultats FROM articles a "
        "JOIN modeles m ON m.article_id = a.id JOIN resultats r ON r.modele_id = m.id "
        "GROUP BY a.id, a.titre"
    ):
        print(ligne)
