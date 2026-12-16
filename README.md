# Recommandation de films par embeddings + profil de goût

## Installation
```bash
pip install -r requirements.txt
ollama pull all-minilm      # puis laisser Ollama tourner
```

## Utilisation
1. Placer le CSV TMDB 5000 (Kaggle) dans `data/movies_raw.csv`
   (colonnes : title, overview, genres, release_date, vote_average, vote_count).
2. `python prepare_data.py`   → crée `movies_clean.csv` et `embeddings.npy`
3. `streamlit run app.py`

## Fonctionnalités
- Recommandation à partir d'un film (cosinus, film de référence exclu)
- Recherche sémantique par description libre
- **Profil de goût** : moyenne des films aimés − α·films détestés + β·consigne texte,
  mise à jour par 👍/👎 (principe de Rocchio), carte PCA avec le profil
- Filtres genre / année / note, nombre de résultats réglable

## Analyse (à rédiger dans analysis.ipynb)
Pertinence, influence du texte embeddé, limites de la cosinus, mots-clés vs sémantique,
comparaison TF-IDF, expériences sur le vecteur de goût.
