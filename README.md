# Assistant Agentic RAG multi-sources

Mini-projet du module Prompt Engineering & Agentic IA. Un orchestrateur LangGraph délègue à trois agents : **Documents** (ChromaDB), **SQL** (MySQL, lecture seule) et **Web** (Tavily).

## Installation

Prérequis : Python 3.10 ou plus, MySQL ou MariaDB (XAMPP convient), une clé Groq et une clé Tavily.

```bash
python -m venv .venv
.venv\Scripts\activate            # Linux/macOS : source .venv/bin/activate
pip install -r requirements.txt
copy .env.example .env            # Linux/macOS : cp
```

1. Renseigner `GROQ_API_KEY` et `TAVILY_API_KEY` dans `.env`.
2. Importer dans phpMyAdmin, dans cet ordre : `database/schema.sql` (**supprime et recrée** la base `rag_agentic`), `database/seed.sql`, `database/utilisateur.sql`.
3. Construire l'index documentaire :

```bash
python scripts/download_corpus.py
python scripts/build_index.py
```

## Utilisation

| Commande | Rôle |
|---|---|
| `streamlit run app_agentic.py` | Assistant agentique |
| `streamlit run app.py` | RAG classique (référence) |
| `python -m scripts.chat` | Conversation en terminal |
| `python -m mcp_server.server` | Serveur MCP (stdio) |
| `python -m scripts.client_mcp` | Liste les outils MCP |
| `python -m pytest tests` | Tests unitaires (LLM simulé) |

## Comparaison des performances

```bash
python -m src.evaluation.comparison classique
python -m src.evaluation.comparison agentique_docs
python -m src.evaluation.comparison agentique_complet
python -m src.evaluation.comparison agent_unique
python -m src.evaluation.rapport
```

Noter les réponses dans `reports/notation.csv`, puis relancer la dernière commande.

Voir aussi la documentation du [RAG classique](README_RAG_classique.md).
