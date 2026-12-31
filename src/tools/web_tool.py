"""Outil Web : recherche Tavily avec URLs."""
import os

from .. import config  # noqa: F401  (charge .env)


def search_web(question: str, k: int = 4) -> dict:
    try:
        from tavily import TavilyClient

        cle = os.getenv("TAVILY_API_KEY", "").strip()
        if not cle:
            raise RuntimeError("TAVILY_API_KEY manquante dans .env")
        reponse = TavilyClient(api_key=cle).search(question[:400], max_results=k)
        passages = [{"source": r["url"], "texte": f"{r['title']}\n{r['content'][:1500]}"}
                    for r in reponse.get("results", [])]
    except Exception as exc:
        return {"outil": "web", "ok": False, "passages": [], "erreur": str(exc)}
    return {"outil": "web", "ok": bool(passages), "passages": passages,
            "erreur": None if passages else "Aucun résultat Web."}
