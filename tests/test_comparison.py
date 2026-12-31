import pytest

from src.evaluation import comparison
from src.evaluation.rapport import generer


def test_run_resume_and_report(tmp_path):
    for configuration in comparison.CONFIGURATIONS:
        comparison.executer(configuration, lambda q, i: ("réponse", [], []), tmp_path)
    comparison.executer("classique", None, tmp_path)  # déjà complet : aucun nouvel appel
    generer(tmp_path)
    assert (tmp_path / "notation.csv").exists() and (tmp_path / "graphs" / "llm_calls.png").exists()


def test_technical_failure_is_not_recorded(tmp_path):
    panne = lambda q, i: ("", [], ["agent sql « q » : échec (Error 429)"])
    with pytest.raises(RuntimeError):
        comparison.executer("agentique_complet", panne, tmp_path)
    assert not (tmp_path / "agentique_complet.json").exists()
