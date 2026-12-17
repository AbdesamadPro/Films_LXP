"""API + site web.  Lancer :  python -m uvicorn server:app --port 8000
Puis ouvrir http://localhost:8000"""
import numpy as np
import requests as http
from fastapi import FastAPI, HTTPException
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel, Field
from sklearn.decomposition import PCA
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity

import recommender as rec

df, emb = rec.load_data()
XY = PCA(n_components=2).fit(emb)
COORDS = XY.transform(emb)
TFIDF = TfidfVectorizer(stop_words="english", ngram_range=(1, 2))
TF_MAT = TFIDF.fit_transform(df["title"] + " " + df["genres"] + " " + df["synopsis"])
YMIN, YMAX = int(df.annee.min()), int(df.annee.max())
TERMS = np.array(TFIDF.get_feature_names_out())
GENRE_WORDS = {w for g in df["genres"] for w in g.lower().replace(",", " ").split()}


def shared_terms(a, b, k=3):
    """Termes (TF-IDF) du synopsis présents dans les deux films, hors mots de genre et doublons."""
    prod = TF_MAT[a].multiply(TF_MAT[b]).tocoo()
    out = []
    for j in np.argsort(-prod.data)[:30]:
        t = str(TERMS[prod.col[j]])
        if set(t.split()) <= GENRE_WORDS or any(t in o or o in t for o in out):
            continue
        out.append(t)
        if len(out) == k:
            break
    return out

app = FastAPI(title="Ce soir, quel film ?")


class Req(BaseModel):
    mode: str = "film"
    idx: int | None = None
    text: str = ""
    liked: list[int] = []
    disliked: list[int] = []
    alpha: float = 0.5
    beta: float = 0.5
    n: int = Field(5, ge=1, le=20)
    genres: list[str] = []
    year_min: int | None = None
    year_max: int | None = None
    min_rating: float = 0
    diverse: bool = False


class Explain(BaseModel):
    query: str
    idx: int


def embed(text):
    try:
        v = rec.embed_query(text)[0]
        check_dim(v)
        return v
    except http.RequestException:
        raise HTTPException(503, "Ollama n'est pas lancé. Démarrez-le puis réessayez.")


def records(recos, ref=None):
    return [dict(idx=int(r.idx), title=r.title, annee=int(r.annee), genres=r.genres,
                 note=round(float(r.note), 1), synopsis=r.synopsis,
                 similarite=round(float(r.similarite), 4),
                 shared=shared_terms(ref, int(r.idx)) if ref is not None else [])
            for r in recos.itertuples()]


def check_dim(v):
    if v.shape[0] != emb.shape[1]:
        raise HTTPException(500, f"Les embeddings enregistrés ({emb.shape[1]} dimensions) ne correspondent pas "
                                 f"au modèle {rec.MODEL} ({v.shape[0]}). Relancez : python prepare_data.py")


@app.on_event("startup")
def warmup():
    """Charge les modèles Ollama en mémoire au démarrage : la 1re recherche n'est plus lente."""
    import threading

    def _w():
        try:
            rec.embed_one("warm up")
            rec.describe_film("Inception")   # charge aussi le LLM en mémoire
        except Exception:
            pass

    threading.Thread(target=_w, daemon=True).start()


@app.get("/api/meta")
def meta():
    genres = sorted({g.strip() for gs in df["genres"] for g in gs.split(",")})
    return dict(count=len(df), genres=genres, year_min=YMIN, year_max=YMAX, model=rec.MODEL)


@app.get("/api/search")
def search(q: str):
    m = df["title"].str.lower().str.contains(q.lower().strip(), regex=False)
    return [dict(idx=int(i), label=f"{df.title[i]} ({df.annee[i]})") for i in df.index[m][:8]]


@app.get("/api/movie/{idx}")
def movie(idx: int):
    if not 0 <= idx < len(df):
        raise HTTPException(404, "Film introuvable")
    r = df.iloc[idx]
    return dict(idx=idx, title=r.title, annee=int(r.annee), genres=r.genres,
                note=round(float(r.note), 1), synopsis=r.synopsis)


@app.get("/api/map")
def cmap():
    return dict(xy=COORDS.round(4).tolist(),
                labels=(df.title + " (" + df.annee.astype(str) + ")").tolist())


@app.post("/api/recommend")
def recommend(r: Req):
    mask = rec.build_mask(df, r.genres, (r.year_min or YMIN, r.year_max or YMAX), r.min_rating)
    out = {}
    ref_idx = None
    if r.mode == "film":
        if r.idx is None or not 0 <= r.idx < len(df):
            raise HTTPException(400, "Film de référence manquant")
        ref_idx = r.idx
        recos = rec.recommend_from_movie(r.idx, df, emb, r.n, mask, r.diverse)   # film exclu de ses résultats
    elif r.mode == "description":
        if not r.text.strip():
            raise HTTPException(400, "Saisissez une description")
        ti = rec.title_in_query(r.text, df)
        if ti is not None:              # un film du catalogue est cité : on part de lui
            out["matched"] = f"{df.title[ti]} ({int(df.annee[ti])})"
            ref_idx = ti
            recos = rec.recommend_from_movie(ti, df, emb, r.n, mask, r.diverse)
        else:
            try:
                ref = rec.reference_candidate(r.text)
                desc = rec.describe_film(ref) if ref else None   # film cité mais absent : le LLM le décrit
                vec, eng = rec.embed_query(desc or r.text)
            except http.RequestException:
                raise HTTPException(503, "Ollama n'est pas lancé. Démarrez-le puis réessayez.")
            check_dim(vec)
            out["interpreted"] = eng
            if ref and (desc or ref[0].isupper()):   # « comme X » mais X n'est pas dans le catalogue
                out["unknown"] = ref
            recos = rec.rank(vec, df, emb, r.n, mask=mask, diverse=r.diverse)
            if len(recos):              # le meilleur score se détache-t-il du reste du catalogue ?
                sims = cosine_similarity(vec.reshape(1, -1), emb)[0]
                z = (float(recos["similarite"].iloc[0]) - sims.mean()) / (sims.std() + 1e-9)
                out["z"] = round(float(z), 1)
                out["low"] = bool(z < 2.5)   # seuil prudent : le hasard seul donne déjà ~3 écarts-types sur 800 films
    else:
        tv = embed(r.text) if r.text.strip() else None
        p = rec.build_profile(emb, r.liked, r.disliked, tv, r.alpha, r.beta)
        if p is None:
            return {"results": [], "profile_xy": None}
        recos = rec.rank(p, df, emb, r.n, exclude=r.liked + r.disliked, mask=mask, diverse=r.diverse)
        out["profile_xy"] = XY.transform(p.reshape(1, -1))[0].tolist()
    out["results"] = records(recos, ref_idx)
    return out


_EVAL = {}


@app.get("/api/eval")
def evaluate():
    """Qualité mesurée sur tout le catalogue : genres communs (Jaccard) entre un film
    et ses 5 recommandations, pour les embeddings, le TF-IDF et un tirage au hasard."""
    if not _EVAL:
        G = [{g.strip() for g in s.split(",")} for s in df["genres"]]
        jac = lambda a, b: len(G[a] & G[b]) / len(G[a] | G[b])

        def score(S):
            S = S.copy()
            np.fill_diagonal(S, -np.inf)
            top = np.argsort(-S, axis=1)[:, :5]
            return float(np.mean([np.mean([jac(i, j) for j in row]) for i, row in enumerate(top)]))

        rng = np.random.default_rng(0)
        rand = float(np.mean([np.mean([jac(i, j) for j in rng.choice(len(df), 5)]) for i in range(len(df))]))
        _EVAL.update(embeddings=score(cosine_similarity(emb)), tfidf=score(cosine_similarity(TF_MAT)),
                     hasard=rand, n=len(df))
    return _EVAL


@app.post("/api/explain")
def explain(e: Explain):
    row = df.iloc[e.idx]
    try:
        return {"text": rec.explain_match(e.query, row.title, row.genres, row.synopsis)}
    except Exception as ex:
        raise HTTPException(503, f"Explication indisponible : {type(ex).__name__} : {ex}")


@app.post("/api/compare")
def compare(r: Req):
    if not r.text.strip():
        raise HTTPException(400, "Saisissez une description")
    sims = cosine_similarity(TFIDF.transform([r.text]), TF_MAT)[0]
    top = sims.argsort()[::-1][:r.n]
    tf = df.iloc[top].copy()
    tf["idx"], tf["similarite"] = top, sims[top]
    emb_res = rec.rank(embed(r.text), df, emb, r.n)
    return dict(tfidf=records(tf), embeddings=records(emb_res))


app.mount("/", StaticFiles(directory="static", html=True), name="static")