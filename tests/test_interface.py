from pathlib import Path

from streamlit.testing.v1 import AppTest

from src.graph import workflow

APP = str(Path(__file__).resolve().parent.parent / "app_agentic.py")


def test_question_is_answered_with_sources(monkeypatch):
    etat = {"reponse": "Réponse [1]", "trace": ["plan : web"],
            "sources": [{"ref": 1, "agent": "web", "source": "https://exemple.org"}]}
    monkeypatch.setattr(workflow, "construire", lambda: None)
    monkeypatch.setattr(workflow, "demander", lambda *args: etat)
    app = AppTest.from_file(APP).run()
    app.chat_input[0].set_value("question").run()
    assert not app.exception and not app.error
    texte = " ".join(m.value for m in app.markdown)
    assert "Réponse [1]" in texte and "https://exemple.org" in texte
