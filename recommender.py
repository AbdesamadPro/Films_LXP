"""Logique pure (sans interface) : embeddings, similarité cosinus, profil de goût."""
import numpy as np
import pandas as pd
import requests
from sklearn.metrics.pairwise import cosine_similarity
 
OLLAMA_URL = "http://localhost:11434/api/embed"
MODEL = "all-minilm"
 
 
# ---------- Embeddings ----------
def embed_texts(texts: list[str], model: str = MODEL) -> np.ndarray:
    r = requests.post(OLLAMA_URL, json={"model": model, "input": texts}, timeout=300)
    r.raise_for_status()
    return np.array(r.json()["embeddings"], dtype=np.float32)
 
 
def embed_one(text: str) -> np.ndarray:
    return embed_texts([text])[0]
 
 
def load_data():
    df = pd.read_csv("data/movies_clean.csv")
    emb = np.load("data/embeddings.npy")
    assert len(df) == len(emb), "CSV et embeddings désalignés : relancez prepare_data.py"
    return df, emb
 
 
# ---------- Filtres (bonus) ----------
def build_mask(df, genres=None, year_range=None, min_rating=None) -> np.ndarray:
    mask = np.ones(len(df), dtype=bool)
    if genres:
        mask &= df["genres"].apply(lambda g: any(x in g for x in genres)).to_numpy()
    if year_range:
        mask &= df["annee"].between(*year_range).to_numpy()
    if min_rating:
        mask &= (df["note"] >= min_rating).to_numpy()
    return mask
 
 
# ---------- Cœur : classement par similarité cosinus ----------
def rank(query_vec, df, emb, n=5, exclude=(), mask=None) -> pd.DataFrame:
    sims = cosine_similarity(query_vec.reshape(1, -1), emb)[0]
    sims = sims.copy()
    if mask is not None:
        sims[~mask] = -np.inf
    sims[list(exclude)] = -np.inf            # le film de référence n'est jamais recommandé
    top = np.argsort(-sims)[:n]
    top = [i for i in top if np.isfinite(sims[i])]
    out = df.iloc[top].copy()
    out["idx"] = top
    out["similarite"] = sims[top]
    return out
 
 
def recommend_from_movie(idx, df, emb, n=5, mask=None):
    return rank(emb[idx], df, emb, n, exclude=[idx], mask=mask)
 
 
def search_by_description(text, df, emb, n=5, mask=None):
    return rank(embed_one(text), df, emb, n, mask=mask)
 
 
# ---------- Idée centrale : le vecteur de goût ----------
def build_profile(emb, liked, disliked, text_vec=None, alpha=0.5, beta=0.5):
    """profil = moy(aimés) - alpha*moy(détestés) + beta*embedding(texte)
    Équivalent de la mise à jour de Rocchio : chaque 👍/👎 déplace le profil."""
    if not liked and text_vec is None:
        return None
    v = np.zeros(emb.shape[1], dtype=np.float32)
    if liked:
        v += emb[liked].mean(axis=0)
    if disliked:
        v -= alpha * emb[disliked].mean(axis=0)
    if text_vec is not None:
        v += beta * text_vec / np.linalg.norm(text_vec)
    return v
 
 
def recommend_from_profile(df, emb, liked, disliked, text="", alpha=0.5, beta=0.5,
                           n=5, mask=None):
    text_vec = embed_one(text) if text.strip() else None
    profile = build_profile(emb, liked, disliked, text_vec, alpha, beta)
    if profile is None:
        return None, pd.DataFrame()
    recos = rank(profile, df, emb, n, exclude=list(liked) + list(disliked), mask=mask)
    return profile, recos
 
 
# ---------- Explication par un LLM local (bonus) ----------
GEN_URL = "http://localhost:11434/api/generate"
LLM = "llama3.2"
 
 
def explain_match(query: str, title: str, genres: str, synopsis: str, model: str = LLM) -> str:
    """Demande à un LLM local d'expliquer pourquoi ce film correspond à la demande."""
    prompt = (
        "Tu es un assistant de recommandation de films.\n"
        f"Demande de l'utilisateur : « {query} »\n\n"
        f"Film proposé : {title} (genres : {genres})\n"
        f"Synopsis : {synopsis}\n\n"
        "En 2 phrases maximum, en français, explique pourquoi ce film correspond à la demande. "
        "Appuie-toi uniquement sur le synopsis et les genres fournis. "
        "Si la correspondance n'est que partielle, dis-le honnêtement."
    )
    r = requests.post(
        GEN_URL,
        json={"model": model, "prompt": prompt, "stream": False,
              "options": {"temperature": 0.3}},
        timeout=300,
    )
    r.raise_for_status()
    return r.json()["response"].strip()
 
 
# ---------- Requêtes en français : traduction + enrichissement (LLM local) ----------
from functools import lru_cache
 
 
@lru_cache(maxsize=256)
def to_english_query(text: str, model: str = LLM) -> str:
    """all-minilm comprend surtout l'anglais et les synopsis sont en anglais :
    on réécrit la demande en courte description anglaise, avec des mots-clés voisins."""
    prompt = (
        "Rewrite this movie search request as a short English description of the film "
        "(max 30 words), written like a synopsis. Add closely related keywords "
        "(example: magic -> wizards, witches, spells, magical powers). "
        "Output only the English text, nothing else.\n\nRequest: " + text
    )
    try:
        r = requests.post(GEN_URL, json={"model": model, "prompt": prompt, "stream": False,
                                         "options": {"temperature": 0.2}}, timeout=120)
        r.raise_for_status()
        out = r.json()["response"].strip().strip('"')
        return out or text
    except Exception:
        return text          # repli : on utilise la requête telle quelle
 
 
def embed_query(text: str):
    """Retourne (vecteur, texte réellement embeddé)."""
    english = to_english_query(text.strip())
    return embed_one(english), english
 