import sys
from pathlib import Path
from types import SimpleNamespace

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from src import generation  # noqa: E402
from src.evaluation.metrics import measure, record_usage  # noqa: E402

RESPONSE = SimpleNamespace(usage=SimpleNamespace(prompt_tokens=100, completion_tokens=20))


def test_usage_is_accumulated():
    with measure() as metrics:
        record_usage(RESPONSE)
        record_usage(RESPONSE)
    assert metrics.llm_calls == 2
    assert metrics.to_dict()["total_tokens"] == 240


def test_no_source_listed_when_answer_has_no_citation(monkeypatch):
    monkeypatch.setattr(generation, "_call_llm", lambda prompt: "Réponse sans citation.")
    chunks = [{"text": "t", "metadata": {"source": "a.pdf", "page": 1}}]
    assert generation.generate_answer("question ?", chunks)["sources"] == []
