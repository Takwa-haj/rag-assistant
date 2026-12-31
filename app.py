"""Interface Streamlit : question -> réponse + sources, mode diagnostic, historique de session."""
import pandas as pd
import streamlit as st

from src.config import CHUNK_OVERLAP, CHUNK_SIZE, EMBEDDING_MODEL, LLM_MODEL, LLM_PROVIDER, TOP_K
from src.generation import LLMError
from src.pipeline import answer_question, build_index
from src.vectorstore import index_stats

st.set_page_config(page_title="Assistant documentaire RAG", page_icon="📚", layout="wide")
st.title("📚 Assistant documentaire RAG")
st.caption("Corpus : Attention Is All You Need · Sentence-BERT · Dense Passage Retrieval")

if "history" not in st.session_state:
    st.session_state.history = []

with st.sidebar:
    st.header("Paramètres")
    k = st.slider("Top-k (chunks récupérés)", 1, 10, TOP_K)
    diagnostic = st.toggle("Mode diagnostic (afficher les chunks)", value=False)
    st.divider()
    stats = index_stats()
    if stats["n_vectors"] == 0:
        st.warning("Index vide. Cliquez sur « Construire l'index ».")
    else:
        st.success(f"{stats['n_vectors']} vecteurs · dim {stats['dimension']} · {stats['index']}")
    if st.button("Construire / reconstruire l'index"):
        try:
            with st.spinner("Chargement, chunking, embeddings, indexation…"):
                report = build_index()
            st.success("Index construit avec succès.")
            st.json(report)
            st.rerun()
        except Exception as exc:
            st.error(f"Échec de la construction de l'index : {exc}")
    st.divider()
    st.caption(f"Embeddings : {EMBEDDING_MODEL}\n\nLLM : {LLM_PROVIDER} · {LLM_MODEL}\n\n"
               f"Chunks : {CHUNK_SIZE} car., overlap {CHUNK_OVERLAP}")
    if st.button("Effacer l'historique"):
        st.session_state.history = []
        st.rerun()


def render_sources(sources):
    for i, s in enumerate(sources, start=1):
        m = s["metadata"]
        with st.expander(f"{m['source']} — page {m['page']} (score {s['score']})"):
            st.write(s["text"])
            st.caption(m["url"])


def render_diagnostic(retrieved):
    st.dataframe(
        pd.DataFrame(
            [{"rang": i, "score": r["score"], "document": r["metadata"]["source"],
              "page": r["metadata"]["page"], "chunk_id": r["metadata"]["chunk_index"],
              "extrait": r["text"][:200] + "…"} for i, r in enumerate(retrieved, 1)]
        ),
    )


# Historique des échanges de la session
for turn in st.session_state.history:
    with st.chat_message("user"):
        st.write(turn["question"])
    with st.chat_message("assistant"):
        st.write(turn["answer"])
        if turn["sufficient"]:
            st.markdown("**Sources utilisées**")
            render_sources(turn["sources"])
        if turn["diagnostic"]:
            with st.expander("🔍 Diagnostic : Top-k chunks récupérés"):
                render_diagnostic(turn["retrieved"])

question = st.chat_input("Posez une question sur le corpus…")
if question:
    if stats["n_vectors"] == 0:
        st.error("Construisez d'abord l'index (barre latérale).")
    else:
        with st.spinner("Recherche et génération…"):
            try:
                res = answer_question(question, k)
            except LLMError as e:  # clé absente/invalide, modèle inconnu, réseau
                st.error(str(e))
                st.stop()
        st.session_state.history.append(
            {"question": question, "answer": res["answer"], "sufficient": res["sufficient"],
             "sources": res["sources"], "retrieved": res["retrieved"], "diagnostic": diagnostic}
        )
        st.rerun()
