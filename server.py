"""API + site web.  Lancer :  python -m uvicorn server:app --port 8000
Puis ouvrir http://localhost:8000"""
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
 
 
class Explain(BaseModel):
    query: str
    idx: int
 
 
def embed(text):
    try:
        return rec.embed_query(text)[0]
    except http.RequestException:
        raise HTTPException(503, "Ollama n'est pas lancé. Démarrez-le puis réessayez.")
 
 
def records(recos):
    return [dict(idx=int(r.idx), title=r.title, annee=int(r.annee), genres=r.genres,
                 note=round(float(r.note), 1), synopsis=r.synopsis,
                 similarite=round(float(r.similarite), 4)) for r in recos.itertuples()]
 
 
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
    if r.mode == "film":
        if r.idx is None or not 0 <= r.idx < len(df):
            raise HTTPException(400, "Film de référence manquant")
        recos = rec.recommend_from_movie(r.idx, df, emb, r.n, mask)   # film exclu de ses résultats
    elif r.mode == "description":
        if not r.text.strip():
            raise HTTPException(400, "Saisissez une description")
        ti = rec.title_in_query(r.text, df)
        if ti is not None:              # un film du catalogue est cité : on part de lui
            out["matched"] = f"{df.title[ti]} ({int(df.annee[ti])})"
            recos = rec.recommend_from_movie(ti, df, emb, r.n, mask)
        else:
            try:
                vec, eng = rec.embed_query(r.text)
            except http.RequestException:
                raise HTTPException(503, "Ollama n'est pas lancé. Démarrez-le puis réessayez.")
            out["interpreted"] = eng
            ref = rec.reference_candidate(r.text)
            if ref:                     # « comme X » mais X n'est pas dans le catalogue
                out["unknown"] = ref
            recos = rec.rank(vec, df, emb, r.n, mask=mask)
        if len(recos):
            out["low"] = float(recos["similarite"].iloc[0]) < 0.5
    else:
        tv = embed(r.text) if r.text.strip() else None
        p = rec.build_profile(emb, r.liked, r.disliked, tv, r.alpha, r.beta)
        if p is None:
            return {"results": [], "profile_xy": None}
        recos = rec.rank(p, df, emb, r.n, exclude=r.liked + r.disliked, mask=mask)
        out["profile_xy"] = XY.transform(p.reshape(1, -1))[0].tolist()
    out["results"] = records(recos)
    return out
 
 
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
 