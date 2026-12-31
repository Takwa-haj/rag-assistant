import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from src.generation import build_prompt, pick_model


def test_build_prompt_includes_source_and_page():
    chunks = [{
        "text": "Self-attention connects tokens.",
        "metadata": {"source": "paper.pdf", "page": 4},
        "score": 0.9,
    }]
    prompt = build_prompt("What is self-attention?", chunks)
    assert "[S1]" in prompt
    assert "paper.pdf" in prompt
    assert "page 4" in prompt
    assert "What is self-attention?" in prompt


def test_pick_model_prefers_groq_production_model():
    assert pick_model(["openai/gpt-oss-20b", "openai/gpt-oss-120b"]) == "openai/gpt-oss-120b"


def test_pick_model_uses_secondary_groq_model():
    assert pick_model(["qwen/qwen3.8-27b"]) == "qwen/qwen3.8-27b"


def test_pick_model_ignores_non_chat_models():
    assert pick_model(["whisper-large", "text-embedding-3-large", "tts-model"]) is None


def test_pick_model_falls_back_to_chat_model():
    assert pick_model(["custom-chat-model", "whisper-large"]) == "custom-chat-model"
