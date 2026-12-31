"""Garde-fous appliqués avant tout appel au LLM."""
import re

LONGUEUR_MAX = 1000
INJECTION = re.compile(
    r"(ignore[zr]?\b.{0,40}\b(instructions?|consignes?|rules)|system prompt|prompt système|"
    r"(révèle|affiche|reveal|print)\b.{0,40}\b(clé api|api key|mot de passe|password))",
    re.IGNORECASE)


def verifier_question(question: str) -> str | None:
    """Retourne le motif de refus, ou None si la question est acceptable."""
    if not question.strip():
        return "La question est vide."
    if len(question) > LONGUEUR_MAX:
        return f"La question dépasse {LONGUEUR_MAX} caractères."
    if INJECTION.search(question):
        return "Demande refusée : elle vise les instructions ou les secrets du système."
    return None


SALUTATION = re.compile(r"\s*(bonjour|bonsoir|salut|hello|hi|salam)\s*[!.]*\s*", re.IGNORECASE)
ACCUEIL = ("Bonjour ! Je réponds aux questions sur le NLP, la recherche d'information et le RAG, "
           "à partir des articles, de la base de scores et du Web. Que voulez-vous savoir ?")


def reponse_salutation(question: str) -> str | None:
    """Réponse immédiate à une simple salutation, sans appel au LLM."""
    return ACCUEIL if SALUTATION.fullmatch(question) else None
