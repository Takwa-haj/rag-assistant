# Installation propre sous Windows (PowerShell)

> Cette version utilise Hugging Face Transformers + PyTorch pour les embeddings E5.
> Elle ne charge plus `sentence-transformers` ni `scikit-learn`, qui déclenchaient
> l'erreur de DLL bloquée par la stratégie de contrôle d'application.

Ouvrez PowerShell dans le dossier `rag-assistant` :

```powershell
# 1. Supprimer l'ancien environnement virtuel (ne supprime pas vos fichiers source)
if (Test-Path .venv) { Remove-Item -Recurse -Force .venv }

# 2. Créer et activer un environnement neuf
py -3.12 -m venv .venv
.\.venv\Scripts\Activate.ps1

# Si PowerShell bloque uniquement l'activation du script :
# .\.venv\Scripts\python.exe -m pip --version
# puis utilisez .\.venv\Scripts\python.exe au lieu de python.

# 3. Installer les dépendances
python -m pip install --upgrade pip
python -m pip install -r requirements.txt

# 4. Configurer Groq (créer .env depuis le modèle)
Copy-Item .env.example .env
notepad .env
# Remplacer collez_votre_cle_groq_ici par votre clé API Groq.

# 5. Télécharger le corpus PDF
python scripts/download_corpus.py

# 6. Vérifier les imports et construire l'index
python -c "from src.embeddings import embedding_dimension; print('Embeddings OK - dimension:', embedding_dimension())"
python scripts/build_index.py

# 7. Lancer l'application
python -m streamlit run app.py
```

Ouvrir ensuite : http://localhost:8501

## Notes

- Au premier lancement, `intfloat/multilingual-e5-small` est téléchargé depuis Hugging Face.
  Une connexion Internet est nécessaire la première fois.
- Le modèle tourne sur CUDA si PyTorch détecte un GPU compatible, sinon sur CPU.
- Si l'ordinateur applique une politique qui bloque également les DLL PyTorch, contactez
  l'administrateur de l'appareil : le projet ne peut pas contourner une politique Windows.
- Ne partagez jamais le fichier `.env` et ne publiez pas votre clé Groq.
