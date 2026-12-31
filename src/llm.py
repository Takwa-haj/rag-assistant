"""Modèle Groq via LangChain, partagé par les outils et les agents."""
from .config import GROQ_API_KEY, LLM_MODEL, LLM_TEMPERATURE, LLM_TIMEOUT
from .evaluation.metrics import record_usage


def get_llm():
    from langchain_groq import ChatGroq

    if not GROQ_API_KEY:
        raise RuntimeError("GROQ_API_KEY manquante dans .env")
    return ChatGroq(api_key=GROQ_API_KEY, model=LLM_MODEL, temperature=LLM_TEMPERATURE,
                    timeout=LLM_TIMEOUT, max_retries=2)


def invoke(llm, messages) -> str:
    """Appelle le modèle, compte les tokens et retourne le texte."""
    response = llm.invoke(messages)
    record_usage(response)
    return response.content.strip()
