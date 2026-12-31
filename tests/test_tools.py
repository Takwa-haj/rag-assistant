import sys
from pathlib import Path

import pytest
from langchain_core.messages import AIMessage

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from src.evaluation.metrics import measure  # noqa: E402
from src.tools import sql_tool  # noqa: E402


class FauxLLM:
    def __init__(self, *reponses):
        self.reponses = list(reponses)

    def invoke(self, messages):
        return AIMessage(content=self.reponses.pop(0), usage_metadata={
            "input_tokens": 10, "output_tokens": 5, "total_tokens": 15})


@pytest.fixture
def base(monkeypatch):
    def executer(sql):
        if "mauvaise" in sql:
            raise ValueError("colonne inconnue")
        return [{"score": 28.4}]
    monkeypatch.setattr(sql_tool, "_valeurs", lambda: "{}")
    monkeypatch.setattr(sql_tool, "executer_select", executer)


def test_query_is_corrected_after_error(base):
    with measure() as metrics:
        result = sql_tool.query_database("q", FauxLLM("SELECT mauvaise", "```sql\nSELECT score\n```"))
    assert result["ok"] and result["sql"] == "SELECT score"
    assert metrics.llm_calls == 2 and metrics.input_tokens == 20


def test_out_of_scope(base):
    assert not sql_tool.query_database("météo ?", FauxLLM("AUCUNE"))["ok"]


def test_retry_limit(base):
    result = sql_tool.query_database("q", FauxLLM("SELECT mauvaise", "SELECT mauvaise"))
    assert not result["ok"] and "colonne inconnue" in result["erreur"]
