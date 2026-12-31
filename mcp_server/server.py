"""Serveur MCP (stdio) : python -m mcp_server.server
Expose les outils du projet à tout client compatible MCP."""
from mcp.server.mcpserver import MCPServer

from src.tools.sql_tool import query_database as interroger_base
from src.tools.web_tool import search_web as chercher_web

serveur = MCPServer("rag-assistant")


@serveur.tool()
def search_documents(question: str) -> dict:
    """Passages des articles Transformer, Sentence-BERT et DPR, avec fichier et page."""
    # import tardif : torch et le modèle d'embeddings sont lents à charger
    from src.tools.document_tool import search_documents as chercher

    r = chercher(question)
    return {"ok": r["ok"], "passages": r.get("passages", []), "erreur": r["erreur"]}


@serveur.tool()
def query_database(question: str) -> dict:
    """Scores des modèles des trois articles, à partir d'une question (lecture seule)."""
    return interroger_base(question)


@serveur.tool()
def web_search(question: str) -> dict:
    """Recherche Web avec les URLs consultées."""
    return chercher_web(question)


if __name__ == "__main__":
    serveur.run()
