"""Étape 2 (suite) : nettoyage du texte extrait des PDF."""
import re
import unicodedata

# Ligatures typographiques fréquentes dans les PDF LaTeX
_LIGATURES = {"ﬁ": "fi", "ﬂ": "fl", "ﬀ": "ff", "ﬃ": "ffi", "ﬄ": "ffl", "­": ""}
# Tampon arXiv ajouté dans la marge : "arXiv:1706.03762v7 [cs.CL] 2 Aug 2023"
_ARXIV_STAMP = re.compile(r"^[ \t]*arXiv:\d{4}\.\d{4,5}(v\d+)?\s*\[[^\]]+\].*(\n|$)", re.MULTILINE)
_PAGE_NUMBER = re.compile(r"^[ \t]*\d{1,3}[ \t]*(\n|$)", re.MULTILINE)


def clean_text(text: str) -> str:
    """Nettoie le texte d'une page : ligatures, césures, tampon arXiv, numéros de page,
    retours à la ligne artificiels, espaces multiples."""
    text = unicodedata.normalize("NFKC", text)
    for src, dst in _LIGATURES.items():
        text = text.replace(src, dst)
    text = _ARXIV_STAMP.sub("", text)
    text = _PAGE_NUMBER.sub("", text)
    text = re.sub(r"(\w)-\n(\w)", r"\1\2", text)          # mots coupés en fin de ligne
    text = re.sub(r"(?<!\n)\n(?!\n)", " ", text)           # saut simple -> espace
    text = re.sub(r"[ \t]+", " ", text)
    text = re.sub(r"\n{3,}", "\n\n", text)
    return text.strip()
