# Ce soir, quel film ?

Recommandation de films par embeddings et similarité cosinus (projet « Introduction IA », Abdesamad Qouqi et Enzo Garnier).

## Fonctionnalités

- 5 films similaires à un film choisi (lui-même exclu), nombre de résultats réglable
- Recherche sémantique par description libre, en français ou en anglais
- Filtres par genre, année et note
- Profil de goût (films aimés et détestés, consigne texte) avec carte PCA
- Explication des recommandations par un LLM local
- Reconnaissance d'un titre cité, comparaison avec TF-IDF, mesure de qualité

## Installation

Il faut Python 3.10 ou plus et [Ollama](https://ollama.com) lancé.

```bash
pip install -r requirements.txt
ollama pull bge-m3          # embeddings (multilingue, 1024 dimensions)
ollama pull llama3.2:1b     # explications et films hors catalogue
```

## Lancement

Toutes les commandes se lancent depuis la racine du projet.

```bash
python -m uvicorn server:app --port 8000
```

Puis ouvrir http://localhost:8000.

## Dataset

[TMDB 5000 Movie Dataset](https://www.kaggle.com/datasets/tmdb/tmdb-movie-metadata) (Kaggle).

Les fichiers préparés (`data/movies_clean.csv`, `data/embeddings.npy`) sont fournis : rien à recalculer pour lancer l'application.

Pour les régénérer, placer `tmdb_5000_movies.csv` dans `data/`, le renommer `movies_raw.csv`, puis :

```bash
python prepare_data.py
```

Préparation : suppression des doublons de titre, des lignes sans synopsis ou sans année et des synopsis de 30 caractères ou moins, puis conservation des 800 films les plus votés. Le texte embeddé contient le synopsis, les mots-clés et les genres (sans le titre).

## Analyse

`analysis.ipynb` présente les exemples, les limites et les pistes d'amélioration. Les sections 5 et 6 nécessitent Ollama.

```bash
jupyter notebook analysis.ipynb
```

## Structure

| Fichier                | Rôle                                                |
| ---------------------- | --------------------------------------------------- |
| `prepare_data.py`      | Nettoyage et génération des embeddings              |
| `recommender.py`       | Similarité cosinus, profil de goût, appels à Ollama |
| `server.py`, `static/` | API FastAPI et interface web                        |
| `check.py`             | Vérification de l'alignement films / embeddings     |
