"""Context Augmentation et génération des réponses avec l'API Groq."""
import os
import re

from .config import (
    GROQ_BASE_URL,
    LLM_MODEL,
    LLM_TEMPERATURE,
    LLM_TIMEOUT,
    NO_ANSWER_MESSAGE,
    NO_ANSWER_TOKEN,
)
from .evaluation.metrics import record_usage


class LLMError(RuntimeError):
    """Erreur lisible liée à la configuration ou à l'appel Groq."""


PROMPT_TEMPLATE = """Tu es un assistant documentaire. Réponds à la QUESTION en utilisant UNIQUEMENT les EXTRAITS ci-dessous.
Règles :
- Si les extraits ne contiennent pas l'information, réponds exactement : {no_answer}
- N'utilise aucune connaissance extérieure et n'invente rien.
- Cite chaque information avec le numéro de l'extrait, par exemple [S1] ou [S2][S3].
- Réponds dans la langue de la question, de façon concise.

EXTRAITS :
{context}

QUESTION : {question}

RÉPONSE :"""


def build_prompt(question: str, chunks: list[dict]) -> str:
    """Construit le contexte avec des sources numérotées [S1], [S2]…"""
    blocks = []
    for i, chunk in enumerate(chunks, start=1):
        metadata = chunk["metadata"]
        blocks.append(
            f"[S{i}] (document : {metadata['source']}, page {metadata['page']})\n{chunk['text']}"
        )
    return PROMPT_TEMPLATE.format(
        no_answer=NO_ANSWER_TOKEN,
        context="\n\n".join(blocks),
        question=question,
    )


def _get_api_key() -> str:
    """Lit la clé depuis l'environnement, .env ou Streamlit secrets."""
    key = (os.getenv("GROQ_API_KEY") or "").strip().strip('"').strip("'")
    if not key:
        try:
            import streamlit as st
            key = str(st.secrets.get("GROQ_API_KEY", "")).strip()
        except Exception:
            key = ""
    if not key or key.lower() in {"your_groq_api_key", "collez_votre_cle_groq_ici"}:
        raise LLMError(
            "GROQ_API_KEY est manquante. Ajoutez votre clé Groq dans le fichier .env."
        )
    return key


PREFERRED_MODELS = [
    "openai/gpt-oss-120b",
    "openai/gpt-oss-20b",
    "qwen/qwen3.8-27b",
]
_NON_CHAT_MARKERS = (
    "whisper", "guard", "tts", "orpheus", "playai", "embed", "image", "vision"
)


def list_available_models(client) -> list[str]:
    """Retourne les identifiants exposés par l'API Models de Groq."""
    return sorted(model.id for model in client.models.list().data)


def pick_model(available: list[str]) -> str | None:
    """Choisit un modèle conversationnel connu, sinon un modèle non spécialisé."""
    available_set = set(available)
    for model in PREFERRED_MODELS:
        if model in available_set:
            return model
    candidates = [
        model for model in available
        if not any(marker in model.lower() for marker in _NON_CHAT_MARKERS)
    ]
    return sorted(candidates)[0] if candidates else None


_RESOLVED_MODEL: str | None = None


def _call_llm(prompt: str) -> str:
    """Appelle Groq via son endpoint compatible avec le client OpenAI."""
    global _RESOLVED_MODEL
    from openai import APIConnectionError, APIStatusError, NotFoundError, OpenAI

    client = OpenAI(
        api_key=_get_api_key(),
        base_url=GROQ_BASE_URL,
        timeout=LLM_TIMEOUT,
        max_retries=2,
    )
    model = _RESOLVED_MODEL or LLM_MODEL

    def ask(model_id: str):
        return client.chat.completions.create(
            model=model_id,
            temperature=LLM_TEMPERATURE,
            messages=[
                {"role": "system", "content": "Tu es un assistant documentaire RAG rigoureux."},
                {"role": "user", "content": prompt},
            ],
        )

    try:
        try:
            response = ask(model)
        except NotFoundError:
            available = list_available_models(client)
            fallback = pick_model(available)
            if not fallback or fallback == model:
                raise LLMError(
                    f"Le modèle Groq '{model}' est introuvable et aucun modèle de remplacement "
                    f"n'a été trouvé. Modèles disponibles : {available}"
                )
            _RESOLVED_MODEL = fallback
            response = ask(fallback)
    except APIConnectionError as exc:
        raise LLMError(
            "Connexion à Groq impossible. Vérifiez votre connexion Internet et réessayez."
        ) from exc
    except APIStatusError as exc:
        if exc.status_code in (401, 403):
            message = "Clé GROQ_API_KEY invalide ou accès refusé. Vérifiez votre clé Groq."
        elif exc.status_code == 429:
            message = "Limite d'utilisation Groq atteinte. Attendez un peu puis réessayez."
        elif exc.status_code == 404:
            message = (
                f"Modèle Groq '{model}' introuvable. Lancez 'python scripts/list_models.py' "
                "et choisissez un modèle actif dans LLM_MODEL (.env)."
            )
        else:
            message = f"Groq a renvoyé une erreur HTTP {exc.status_code}."
        raise LLMError(message) from exc

    record_usage(response)
    content = response.choices[0].message.content
    if not content or not content.strip():
        raise LLMError(f"Groq a renvoyé une réponse vide avec le modèle '{_RESOLVED_MODEL or model}'.")
    return content.strip()


def generate_answer(question: str, chunks: list[dict]) -> dict:
    """Génère la réponse et conserve uniquement les sources citées."""
    if not question or not question.strip():
        raise ValueError("La question ne peut pas être vide.")
    if not chunks:
        return {
            "answer": NO_ANSWER_MESSAGE,
            "sufficient": False,
            "sources": [],
            "prompt": None,
        }

    prompt = build_prompt(question.strip(), chunks)
    answer = _call_llm(prompt)
    if NO_ANSWER_TOKEN in answer:
        return {
            "answer": NO_ANSWER_MESSAGE,
            "sufficient": False,
            "sources": [],
            "prompt": prompt,
        }

    cited_indices = sorted({
        int(number)
        for number in re.findall(r"\[S(\d+)\]", answer)
        if 0 < int(number) <= len(chunks)
    })
    used_sources = [chunks[index - 1] for index in cited_indices]
    return {
        "answer": answer,
        "sufficient": True,
        "sources": used_sources,
        "prompt": prompt,
    }
