"""Logique pure (sans interface) : embeddings, similarité cosinus, profil de goût."""
import numpy as np
import pandas as pd
import requests
from sklearn.metrics.pairwise import cosine_similarity
 
OLLAMA_URL = "http://localhost:11434/api/embed"
MODEL = "bge-m3"          # multilingue (1024 dim.) ; ancien modèle : "all-minilm" (anglais, 384 dim.)
MULTILINGUAL = MODEL in ("bge-m3",)   # si vrai, plus besoin de traduire les requêtes avec le LLM
 
 
# ---------- Embeddings ----------
def embed_texts(texts: list[str], model: str = MODEL) -> np.ndarray:
    r = requests.post(OLLAMA_URL, json={"model": model, "input": texts, "keep_alive": "30m"}, timeout=300)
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
LLM = "llama3.2:1b"
 
 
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


_FR = {"le", "la", "les", "un", "une", "des", "du", "de", "qui", "que", "sur", "avec", "pour",
       "dans", "je", "cherche", "est", "et", "ou", "au", "aux", "mon", "ma", "ce", "cette", "il", "elle"}


def _is_french(t: str) -> bool:
    words = set(re.findall(r"[a-zà-ÿ']+", t.lower()))
    return bool(words & _FR) or bool(re.search(r"[àâçéèêëîïôùûüœ]", t.lower()))


@lru_cache(maxsize=256)
def to_english_query(text: str, model: str = LLM) -> str:
    """all-minilm comprend surtout l'anglais et les synopsis sont en anglais :
    une demande française est réécrite en courte description anglaise (LLM local)."""
    if MULTILINGUAL or not _is_french(text):
        return text                      # déjà en anglais : pas besoin du LLM, donc plus rapide
    prompt = ("Rewrite this movie request in English as a one-line synopsis-style description "
              "(max 30 words) with a few related keywords. If it names a film you do not know, "
              "do not invent its plot. Output only that line.\n\nRequest: " + text)
    try:
        r = requests.post(GEN_URL, json={"model": model, "prompt": prompt, "stream": False,
                                         "keep_alive": "30m",
                                         "options": {"temperature": 0, "num_predict": 70}}, timeout=120)
        r.raise_for_status()
        return r.json()["response"].strip().strip('"') or text
    except Exception:
        return text                      # repli : on utilise la requête telle quelle

def embed_query(text: str):
    """Retourne (vecteur, texte réellement embeddé)."""
    english = to_english_query(text.strip())
    return embed_one(english), english



# ---------- Reconnaissance d'un titre dans la requête ----------
import re
import unicodedata


def _norm(s: str) -> str:
    s = unicodedata.normalize("NFKD", str(s).lower())
    s = "".join(c for c in s if not unicodedata.combining(c))
    return " ".join(re.sub(r"[^a-z0-9]+", " ", s).split())


def title_in_query(text: str, df):
    """Index du film dont le titre apparaît dans la requête (le plus long), sinon None."""
    q = f" {_norm(text)} "
    best, best_len = None, 0
    for i, t in enumerate(df["title"]):
        n = _norm(t)
        if len(n) >= 5 and f" {n} " in q and len(n) > best_len:
            best, best_len = i, len(n)
    return best


def reference_candidate(text: str):
    """Titre cité après « comme », « dans le même style que »… (film peut-être absent du catalogue)."""
    m = re.search(r"(?:\bcomme\b|\blike\b|similaires?\s+[àa]|ressembl\w+\s+[àa]|semblable\s+[àa]|proche\s+de"
                  r"|(?:dans\s+)?le\s+m[êe]me\s+(?:style|genre)\s+(?:que|de|d')"
                  r"|(?:dans\s+)?le\s+style\s+(?:de|d'|que)|du\s+(?:style|genre)\s+(?:de|d'))\s*(.+)", text, re.I)
    if not m:
        return None
    cand = re.split(r"\s+(?:mais|avec|qui|et|but|with)\s+", m.group(1))[0].strip(" .!?\"'«»")
    return cand if 0 < len(cand.split()) <= 6 else None


import json
import os

_CACHE_FILE = os.path.join(os.path.dirname(os.path.abspath(__file__)), "data", "llm_cache.json")
try:
    with open(_CACHE_FILE, encoding="utf-8") as _f:
        _CACHE = json.load(_f)           # descriptions déjà générées : réutilisées d'une session à l'autre
except Exception:
    _CACHE = {}


_IGNORE = re.compile(r"unknown|(?:i\s+do\s+not|i\s+don['’]t)\s+know|not\s+familiar|no\s+information", re.I)


def describe_film(title: str, model: str = LLM):
    """Décrit en une phrase anglaise un film absent du catalogue (LLM local), ou None s'il ne le connaît pas.
    La description est ensuite comparée aux synopsis : c'est elle qui apporte le sens manquant.
    Le résultat est mis en cache sur disque : une même demande est ensuite instantanée."""
    key = title.strip().lower()
    if key in _CACHE:
        d = _CACHE[key]
        return d if d and not _IGNORE.search(d) else None
    prompt = (f'In one sentence of at most 25 words, describe the plot, genre and tone of the movie "{title}". '
              'If you do not know this movie, answer exactly: UNKNOWN. Output only that.')
    try:
        r = requests.post(GEN_URL, json={"model": model, "prompt": prompt, "stream": False, "keep_alive": "30m",
                                         "options": {"temperature": 0, "num_predict": 50}}, timeout=120)
        r.raise_for_status()
        t = r.json()["response"].strip().strip('"')
    except Exception:
        return None                      # Ollama indisponible : on ne met rien en cache
    result = None if (not t or _IGNORE.search(t)) else t
    _CACHE[key] = result or ""
    try:
        with open(_CACHE_FILE, "w", encoding="utf-8") as f:
            json.dump(_CACHE, f, ensure_ascii=False, indent=1)
    except Exception:
        pass
    return result