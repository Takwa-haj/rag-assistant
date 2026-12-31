import operator
from typing import Annotated, TypedDict


class Etat(TypedDict, total=False):
    question: str
    historique: Annotated[list[dict], operator.add]  # mémoire conversationnelle
    taches: list[dict]
    resultats: list[dict]
    sources: list[dict]
    reponse: str
    critique: str
    iteration: int
    valide: bool
    refus: str
    trace: list[str]
