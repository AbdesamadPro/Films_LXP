"""Nettoyage du dataset + génération et sauvegarde des embeddings.
À lancer UNE SEULE FOIS :  python prepare_data.py

Entrée  : data/movies_raw.csv  (ex. TMDB 5000 movies, Kaggle)
Sorties : data/movies_clean.csv  et  data/embeddings.npy (alignés ligne par ligne)
"""
import ast
import numpy as np
import pandas as pd
from recommender import embed_texts

RAW = "data/movies_raw.csv"
N_FILMS = 800          # quelques centaines suffisent
BATCH = 32


def parse_genres(value):
    """TMDB stocke les genres en JSON : '[{"id": 28, "name": "Action"}]'."""
    if isinstance(value, str) and value.strip().startswith("["):
        try:
            return ", ".join(g["name"] for g in ast.literal_eval(value))
        except Exception:
            return ""
    return value if isinstance(value, str) else ""


def clean(df: pd.DataFrame) -> pd.DataFrame:
    # Adaptez ce mapping si votre CSV a d'autres noms de colonnes
    df = df.rename(columns={"overview": "synopsis", "vote_average": "note"})
    df["genres"] = df["genres"].apply(parse_genres)
    df["keywords"] = df["keywords"].apply(parse_genres) if "keywords" in df.columns else ""
    df["annee"] = pd.to_datetime(df["release_date"], errors="coerce").dt.year
    cols = ["title", "synopsis", "genres", "annee", "note", "keywords"]
    if "vote_count" in df.columns:
        cols.append("vote_count")
    df = df[cols].copy()

    df = df.drop_duplicates(subset="title")
    df = df.dropna(subset=["title", "synopsis", "annee"])
    df = df[df["synopsis"].str.len() > 30]          # synopsis trop courts = inutiles
    df["genres"] = df["genres"].replace("", "Inconnu")
    df["note"] = df["note"].fillna(df["note"].median())
    df["annee"] = df["annee"].astype(int)

    if "vote_count" in df.columns:                  # on garde les films connus
        df = df.sort_values("vote_count", ascending=False).drop(columns="vote_count")
    return df.head(N_FILMS).reset_index(drop=True)


INCLURE_TITRE = False       # le titre pousse vers les suites d'une même saga
INCLURE_MOTS_CLES = True    # mots-clés TMDB (revenge, assassin, space travel...) : très informatifs


def build_text(row) -> str:
    # C'est CE texte qui est transformé en vecteur : à faire varier dans l'analyse
    parts = [str(row["synopsis"])]                  # le synopsis d'abord (le modèle tronque la fin)
    if INCLURE_MOTS_CLES and str(row.get("keywords", "")).strip():
        parts.append(f"Keywords: {row['keywords']}.")
    parts.append(f"Genres: {row['genres']}.")
    if INCLURE_TITRE:
        parts.insert(0, f"{row['title']}.")
    return " ".join(parts)


if __name__ == "__main__":
    df = clean(pd.read_csv(RAW))
    print(f"{len(df)} films après nettoyage")

    texts = df.apply(build_text, axis=1).tolist()
    chunks = []
    for i in range(0, len(texts), BATCH):
        chunks.append(embed_texts(texts[i:i + BATCH]))
        print(f"  embeddings : {min(i + BATCH, len(texts))}/{len(texts)}")
    emb = np.vstack(chunks)

    df.to_csv("data/movies_clean.csv", index=False)
    np.save("data/embeddings.npy", emb)
    print("OK ->", emb.shape)