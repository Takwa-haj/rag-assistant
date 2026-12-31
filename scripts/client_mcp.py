"""Client de démonstration : python -m scripts.client_mcp [outil "question"]"""
import asyncio
import os
import sys

from mcp import StdioServerParameters
from mcp.client import Client
from mcp.client.stdio import stdio_client

from src.config import ROOT


async def main():
    parametres = StdioServerParameters(
        command=sys.executable, args=["-m", "mcp_server.server"], cwd=str(ROOT), env=dict(os.environ))
    async with Client(stdio_client(parametres)) as client:
        outils = await client.list_tools()
        print("Outils exposés :", ", ".join(o.name for o in outils.tools))
        if len(sys.argv) >= 3:
            reponse = await client.call_tool(sys.argv[1], {"question": " ".join(sys.argv[2:])})
            for bloc in reponse.content:
                print(getattr(bloc, "text", bloc))


if __name__ == "__main__":
    asyncio.run(main())
