"""Affiche les modèles actuellement accessibles avec votre clé Groq."""
import sys
from pathlib import Path

if hasattr(sys.stdout, "reconfigure"):
    sys.stdout.reconfigure(encoding="utf-8")
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from openai import OpenAI  # noqa: E402
from src.config import GROQ_BASE_URL  # noqa: E402
from src.generation import _get_api_key, list_available_models, pick_model  # noqa: E402

client = OpenAI(api_key=_get_api_key(), base_url=GROQ_BASE_URL, timeout=30)
models = list_available_models(client)
print(f"Groq : {len(models)} modèles disponibles pour votre clé :")
for model in models:
    print(f" - {model}")
print(f"\nModèle recommandé disponible : {pick_model(models)}")
print("Pour le fixer : ajoutez LLM_MODEL=<identifiant> dans .env")
