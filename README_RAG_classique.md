# Assistant documentaire RAG — NLP & recherche d'information

Mini-projet *Prompt Engineering & Agentic IA* (5ème année Génie Informatique DS, AU 2026/2027).
Application de question-réponse **RAG** sur un corpus de 3 articles scientifiques (Attention Is All You Need,
Sentence-BERT, Dense Passage Retrieval) : réponses en français ou en anglais, **toujours accompagnées des sources
(document + page)**, avec refus explicite si le corpus ne contient pas l'information.

## Pipeline (8 étapes) et fichiers
| # | Étape | Fichier | Fonction |
|---|---|---|---|
| 1 | Loading | `src/ingestion.py` | `load_documents` |
| 2 | Parsing & Preprocessing | `src/ingestion.py`, `src/preprocessing.py` | `extract_pages`, `clean_text` |
| 3 | Chunking & Metadata | `src/chunking.py` | `build_splitter`, `chunk_document` |
| 4 | Embeddings | `src/embeddings.py` | `embed_passages`, `embed_query` |
| 5 | Indexing & Storage | `src/vectorstore.py` | `index_chunks`, `index_stats` |
| 6 | Retrieval | `src/retrieval.py` | `retrieve` |
| 7 | Context Augmentation | `src/generation.py` | `build_prompt` |
| 8 | Answer Generation | `src/generation.py` | `generate_answer` |
| – | Orchestration | `src/pipeline.py` | `build_index`, `answer_question` |
| – | Interface | `app.py` | Streamlit |

## Choix techniques
- **PyMuPDF** : extraction rapide et fiable du texte, page par page (pour citer les pages).
- **LangChain `RecursiveCharacterTextSplitter`** : coupe par paragraphe > ligne > phrase > mot (800 caractères, overlap 120).
- **`intfloat/multilingual-e5-small`** (384 dim) : modèle léger, multilingue (questions FR sur corpus EN), chargé directement avec Hugging Face Transformers + PyTorch. Le projet n'utilise plus `sentence-transformers` ni `scikit-learn`.
- **ChromaDB** (persistant, HNSW, cosinus) : simple, local, stocke vecteurs + métadonnées.
- **LLM** : Groq uniquement, via son endpoint compatible OpenAI. Modèle par défaut : `openai/gpt-oss-120b` (vérifiez les modèles actifs et les limites de votre compte dans la documentation Groq).
- **Streamlit** : interface chat, mode diagnostic, historique de session.

## Installation et lancement

Créer une clé API dans la console Groq, puis la placer dans `.env` sous `GROQ_API_KEY`. Le modèle par défaut est `openai/gpt-oss-120b`. Si ce modèle ne figure pas dans les modèles accessibles à votre compte, exécuter `python scripts/list_models.py` et définir `LLM_MODEL` avec un identifiant actif.

```bash
python -m venv .venv && source .venv/bin/activate      # Windows : .venv\Scripts\activate
pip install -r requirements.txt
cp .env.example .env                                   # puis renseigner GROQ_API_KEY
python scripts/download_corpus.py                      # télécharge les 3 PDF dans data/pdfs/
python scripts/build_index.py                          # affiche les valeurs réelles (chunks, vecteurs…) et construit l'index
python -m streamlit run app.py                         # interface sur http://localhost:8501
```
Évaluation (tests T1–T5 de la fiche) : `python scripts/run_tests.py` → `eval/results.json`.
Tests unitaires du nettoyage : `pytest -q tests`.

## Fonctionnalités
- Question → réponse avec citations `[S1]`, et sources (document, page, texte du chunk, score).
- **Mode diagnostic** : tableau des Top-k chunks récupérés (score, document, page).
- **Information insuffisante** : double garde-fou — (1) refus sans appel LLM si la similarité du meilleur chunk
  < `MIN_SIMILARITY` ; (2) le prompt impose au LLM de répondre `INFORMATION_INSUFFISANTE` si les extraits ne suffisent pas.
- **Historique** conservé pendant la session (`st.session_state`) ; chaque question est traitée indépendamment.

## Paramètres
Tous dans `src/config.py` (`CHUNK_SIZE`, `CHUNK_OVERLAP`, `TOP_K`, `MIN_SIMILARITY`). Le modèle Groq se configure dans `.env` avec `LLM_MODEL`.

## Sécurité
Aucune clé API dans le dépôt : `.env` est ignoré par git. Sur Streamlit Cloud, ajouter `GROQ_API_KEY` dans les secrets. Le fournisseur est Groq uniquement.

## Limites connues
Pas de reranking ni de recherche hybride ; le seuil `MIN_SIMILARITY` est empirique ; les formules et tableaux des PDF
sont extraits comme du texte brut.

## Windows (PowerShell)
```powershell
python -m venv .venv ; .venv\Scripts\Activate.ps1
python -m pip install -r requirements.txt     # « python -m » évite les .exe bloqués par la stratégie de sécurité
copy .env.example .env ; notepad .env   # renseigner GROQ_API_KEY
python scripts/download_corpus.py ; python scripts/build_index.py
python -m streamlit run app.py
```
