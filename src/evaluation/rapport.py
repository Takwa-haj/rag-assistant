"""Tableaux, fiche de notation et graphiques : python -m src.evaluation.rapport"""
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pandas as pd

from ..config import ROOT
from .comparison import CONFIGURATIONS

NOTES = ["exactitude_0_2", "pertinence_0_2", "hallucination_0_1"]
MESURES = {"duration_s": "Durée moyenne (s)", "total_tokens": "Tokens totaux", "llm_calls": "Appels LLM"}


def generer(dossier: Path):
    lignes = []
    for configuration in CONFIGURATIONS:
        fichier = dossier / f"{configuration}.json"
        if fichier.exists():
            lignes += [{"configuration": configuration, **r}
                       for r in json.loads(fichier.read_text(encoding="utf-8"))["resultats"]]
    if not lignes:
        raise SystemExit("Aucun résultat : lancez d'abord src.evaluation.comparison.")
    donnees = pd.DataFrame(lignes)

    fiche = dossier / "notation.csv"
    colonnes = ["configuration", "id", "categorie", "question", "attendu", "reponse"]
    nouvelle = donnees[colonnes].copy()
    for note in NOTES:
        nouvelle[note] = ""
    if fiche.exists():  # conserve les notes déjà saisies
        ancienne = pd.read_csv(fiche, sep=";", encoding="utf-8-sig")
        nouvelle = nouvelle.drop(columns=NOTES).merge(
            ancienne[["configuration", "id", *NOTES]], on=["configuration", "id"], how="left")
    nouvelle.to_csv(fiche, sep=";", index=False, encoding="utf-8-sig")

    # Comparaisons sur les seules questions exécutées par toutes les configurations présentes
    nombre = donnees["configuration"].nunique()
    communes = donnees.groupby("id")["configuration"].nunique()
    communes = donnees[donnees["id"].isin(communes[communes == nombre].index)]

    agregats = {"duration_s": "mean", "total_tokens": "sum", "llm_calls": "sum"}
    tableaux = {
        "Toutes les questions communes": communes,
        "Sources identiques (catégorie documents)": communes[communes["categorie"] == "documents"],
    }
    texte = ""
    for titre, partie in tableaux.items():
        resume = partie.groupby("configuration")[list(agregats)].agg(agregats).round(2)
        texte += f"## {titre} ({partie['id'].nunique()} questions)\n\n{resume.to_string()}\n\n"
    notes = nouvelle[nouvelle["id"].isin(communes["id"])].copy()
    notes[NOTES] = notes[NOTES].apply(pd.to_numeric, errors="coerce")
    if notes[NOTES].notna().any().any():
        qualite = notes.groupby(["configuration", "categorie"])[NOTES].mean().round(2)
        texte += f"## Qualité (notation manuelle)\n\n{qualite.to_string()}\n"
    (dossier / "resume.md").write_text(texte.replace("## ", "### "), encoding="utf-8")

    (dossier / "graphs").mkdir(exist_ok=True)
    for colonne, titre in MESURES.items():
        table = communes.pivot_table(index="categorie", columns="configuration", values=colonne,
                                     aggfunc=agregats[colonne])
        axe = table.plot.bar(figsize=(8, 4.5), title=titre, rot=0)
        axe.set_xlabel("")
        plt.tight_layout()
        plt.savefig(dossier / "graphs" / f"{colonne}.png", dpi=150)
        plt.close()
    print(texte)


if __name__ == "__main__":
    generer(ROOT / "reports")
