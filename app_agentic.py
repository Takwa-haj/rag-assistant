"""Interface de l'assistant Agentic RAG : streamlit run app_agentic.py"""
import uuid

import streamlit as st

from src.evaluation.metrics import measure
from src.graph.workflow import construire, demander

st.set_page_config(page_title="Assistant Agentic RAG", page_icon="🤖", layout="wide")
st.title("🤖 Assistant Agentic RAG multi-sources")
st.caption("Documents · Base SQL · Web — NLP, recherche d'information et RAG")


@st.cache_resource
def charger_graphe():
    return construire()


if "conversation" not in st.session_state:
    st.session_state.conversation = str(uuid.uuid4())
    st.session_state.messages = []


def afficher(message):
    st.markdown(message["reponse"])
    if message["sources"]:
        st.markdown("**Sources**")
        for s in message["sources"]:
            source = s["source"]
            lien = f"<{source}>" if source.startswith(("http://", "https://")) else source
            st.markdown(f"- [{s['ref']}] *{s['agent']}* : {lien}")
    with st.expander("Trace et mesures"):
        st.code("\n".join(message["trace"]), language=None)
        m = message["mesures"]
        colonnes = st.columns(3)
        colonnes[0].metric("Appels LLM", m["llm_calls"])
        colonnes[1].metric("Tokens", m["total_tokens"])
        colonnes[2].metric("Durée (s)", m["duration_s"])


with st.sidebar:
    st.header("Conversation")
    if st.button("Nouvelle conversation", use_container_width=True):
        st.session_state.conversation = str(uuid.uuid4())
        st.session_state.messages = []
        st.rerun()

for message in st.session_state.messages:
    with st.chat_message("user"):
        st.markdown(message["question"])
    with st.chat_message("assistant"):
        afficher(message)

if question := st.chat_input("Posez votre question"):
    with st.chat_message("user"):
        st.markdown(question)
    with st.chat_message("assistant"):
        try:
            with st.spinner("Les agents travaillent…"), measure() as metrics:
                etat = demander(charger_graphe(), question, st.session_state.conversation)
        except Exception as exc:  # clé absente, quota, réseau...
            st.error(f"La demande a échoué : {exc}")
        else:
            message = {"question": question, "reponse": etat["reponse"], "sources": etat["sources"],
                       "trace": etat["trace"], "mesures": metrics.to_dict()}
            st.session_state.messages.append(message)
            afficher(message)
