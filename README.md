# Assistant Agentic RAG multi-sources

Assistant conversationnel sur le NLP, la recherche d’information et le RAG. Il choisit et combine trois sources : des articles scientifiques, une base SQL et le Web.

Mini-projet du module **Prompt Engineering & Agentic IA** (Dr Ing Rihab LAAJILI, 2026/2027).

## Fonctionnalités

- **Trois sources :** articles PDF (ChromaDB), base MySQL en lecture seule, recherche Web (Tavily).
- **Deux architectures :** multi-agent (orchestrateur LangGraph) et agent unique.
- **Mémoire conversationnelle**, reformulation, vérification des réponses (Reflection) et garde-fous.
- **Traçabilité :** sources, requêtes SQL, appels LLM, tokens et durée.
- **Serveur MCP** exposant les trois outils.

## Architecture multi-agent

```mermaid
flowchart TD
    Q[Question] --> G[Garde-fou]
    G -->|refus ou salutation| R[Réponse]
    G --> P[Planification]
    P -->|hors domaine| R
    P --> D[Agent Documents]
    P --> S[Agent SQL]
    P --> W[Agent Web]
    D --> Y[Synthèse]
    S --> Y
    W --> Y
    Y --> V{Reflection}
    V -->|insuffisant, une reprise| P
    V --> R
```

## Données

| Source | Contenu |
|---|---|
| Documents | *Attention Is All You Need*, *Sentence-BERT*, *Dense Passage Retrieval* |
| SQL | `articles` (3), `modeles` (18), `resultats` (90), liées par clés étrangères |
| Web | Résultats Tavily avec leurs URLs |

## Installation (Windows)

Prérequis : Python 3.11, XAMPP (ou MySQL/MariaDB), une clé [Groq](https://console.groq.com) et une clé [Tavily](https://tavily.com).

```powershell
git clone https://github.com/Takwa-haj/rag-assistant.git
cd rag-assistant
py -3.11 -m venv .venv
.\.venv\Scripts\Activate.ps1
pip install -r requirements.txt
copy .env.example .env
```

1. Renseigner `GROQ_API_KEY` et `TAVILY_API_KEY` dans `.env`.
2. Démarrer Apache et MySQL dans XAMPP.
3. Dans `http://localhost/phpmyadmin`, importer dans cet ordre `database/schema.sql`, `database/seed.sql` et `database/utilisateur.sql`.
   **Attention :** `schema.sql` supprime puis recrée la base `rag_agentic`.
4. Vérifier la base et construire l’index :

```powershell
python -m database.connection
python scripts/download_corpus.py
python scripts/build_index.py
```

Sous Linux ou macOS, activer l’environnement avec `source .venv/bin/activate` et utiliser `cp`.

## Utilisation

```powershell
streamlit run app_agentic.py
```

| Commande | Rôle |
|---|---|
| `streamlit run app.py` | RAG classique (référence) |
| `python -m scripts.chat` | Conversation en terminal |
| `python -m scripts.client_mcp` | Liste les outils MCP |
| `python -m mcp_server.server` | Serveur MCP (stdio) |

### Exemples de questions

- Qu’est-ce que l’attention multi-têtes ?
- Quel modèle a le meilleur score Spearman sur STSb ?
- Explique Sentence-BERT, donne son meilleur score sur STSb et cite un modèle d’embedding récent.

## Tests

```powershell
python -m pytest tests
```

Les tests des agents utilisent un LLM simulé : ils vérifient la logique, pas la qualité des réponses.

## Comparaison des performances

22 questions communes (`src/evaluation/questions.json`), quatre configurations :

```powershell
python -m src.evaluation.comparison classique
python -m src.evaluation.comparison agentique_docs
python -m src.evaluation.comparison agentique_complet
python -m src.evaluation.comparison agent_unique
python -m src.evaluation.rapport
```

Noter ensuite les réponses dans `reports/notation.csv`, puis relancer la dernière commande pour obtenir le résumé et les graphiques.

## Structure

```text
app.py, app_agentic.py   interfaces Streamlit
database/                schéma, données et accès en lecture seule
src/
  agents/                agents Documents, SQL, Web
  tools/                 les trois outils
  graph/                 orchestrateur et agent unique
  guardrails/            validation des questions
  evaluation/            mesures et comparaison
mcp_server/              serveur MCP
scripts/, tests/         utilitaires et tests
```

## Dépannage

| Problème | Solution |
|---|---|
| `Can't connect to MySQL server` | Démarrer MySQL dans XAMPP |
| `Access denied for user 'rag_lecture'` | Importer `utilisateur.sql` et vérifier `MYSQL_PASSWORD` |
| `GROQ_API_KEY manquante` | Compléter le fichier `.env` |
| Erreur `429` | Quota Groq atteint : attendre, puis relancer |
| Aucun passage trouvé | Construire l’index avec `scripts/build_index.py` |

## Limites

Les agents s’exécutent l’un après l’autre, la mémoire est perdue à l’arrêt du programme et le filtre contre l’injection de prompt reste simple.

Voir aussi la [documentation du RAG classique](README_RAG_classique.md).
