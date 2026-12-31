import asyncio

from mcp.client import Client

from mcp_server import server


def test_tools_are_exposed_and_callable(monkeypatch):
    monkeypatch.setattr(server, "chercher_web", lambda q: {"ok": True, "question": q})

    async def scenario():
        async with Client(server.serveur) as client:
            outils = await client.list_tools()
            reponse = await client.call_tool("web_search", {"question": "test"})
            return {o.name for o in outils.tools}, reponse

    noms, reponse = asyncio.run(scenario())
    assert noms == {"search_documents", "query_database", "web_search"}
    assert not reponse.is_error and "test" in reponse.content[0].text
