"""Interface Streamlit.  Lancer :  python -m streamlit run app.py"""
import html
import random
 
import plotly.graph_objects as go
import streamlit as st
from sklearn.decomposition import PCA
 
import recommender as rec
 
st.set_page_config(page_title="Ce soir, quel film ?", page_icon="🎟️", layout="wide")
 
CSS = """<style>
@import url('https://fonts.googleapis.com/css2?family=Bricolage+Grotesque:opsz,wght@12..96,500;12..96,700;12..96,800&family=Instrument+Sans:wght@400;500;600&display=swap');
.stApp, .stApp p, .stApp label, .stApp li {font-family:'Instrument Sans',sans-serif}
.block-container {max-width:1100px; padding-top:2.2rem}
header[data-testid="stHeader"] {background:transparent}
.hero h1 {font:800 clamp(2.3rem,5vw,3.7rem)/1.02 'Bricolage Grotesque',sans-serif; letter-spacing:-.02em; margin:0; padding:0}
.hero p {color:#B9AECB; max-width:54ch; margin:.7rem 0 1.2rem; font-size:1.05rem}
button[data-baseweb="tab"] {font:700 1.02rem 'Bricolage Grotesque',sans-serif}
.ticket {display:flex; background:#221A2F; border:1px solid #33283F; border-radius:14px; overflow:hidden; margin:.9rem 0 .4rem}
.poster {flex:0 0 112px; display:flex; flex-direction:column; justify-content:space-between; padding:.75rem; color:#fff}
.poster b {font:800 2.2rem/1 'Bricolage Grotesque',sans-serif; letter-spacing:-.03em}
.poster span {font-size:.8rem; opacity:.85}
.tbody {flex:1; padding:.95rem 1.2rem; min-width:0}
.tbody h4 {margin:0; font:700 1.2rem 'Bricolage Grotesque',sans-serif}
.meta {color:#A89BBB; font-size:.86rem; margin:.2rem 0 .55rem}
.syn {font-size:.93rem; line-height:1.55; color:#DAD2E5; max-width:72ch}
.why {margin-top:.7rem; padding:.55rem .8rem; border-left:3px solid #3FB8AF; background:#1B2A30; border-radius:0 8px 8px 0; font-size:.9rem; line-height:1.5}
.stub {flex:0 0 128px; position:relative; border-left:2px dashed #4A3C5C; display:flex; flex-direction:column; align-items:center; justify-content:center; padding:.8rem}
.stub:before, .stub:after {content:""; position:absolute; left:-9px; width:16px; height:16px; border-radius:50%; background:#16111F}
.stub:before {top:-9px} .stub:after {bottom:-9px}
.stub strong {font:800 2.1rem 'Bricolage Grotesque',sans-serif; color:#F2B544}
.stub small {color:#A89BBB; font-size:.78rem}
.bar {width:78%; height:5px; background:#33283F; border-radius:3px; margin-top:.5rem}
.bar i {display:block; height:100%; background:#F2B544; border-radius:3px}
.chip {display:inline-block; padding:.22rem .7rem; border-radius:99px; font-size:.84rem; margin:0 .4rem .4rem 0}
.chip.up {background:#183B38; color:#7FE0D6}
.chip.down {background:#472030; color:#FF9DB5}
.ref {background:#221A2F; border:1px solid #33283F; border-left:4px solid #F2B544; border-radius:10px; padding:.8rem 1.1rem; margin:.4rem 0 .6rem}
.empty {color:#A89BBB; border:1px dashed #4A3C5C; border-radius:12px; padding:1.4rem; text-align:center; margin-top:1rem}
@media (max-width:700px) {
  .ticket {flex-wrap:wrap} .poster {flex-basis:100%; flex-direction:row; align-items:center}
  .stub {flex-basis:100%; border-left:0; border-top:2px dashed #4A3C5C} .stub:before, .stub:after {display:none}
}
</style>"""
st.markdown(CSS, unsafe_allow_html=True)
 
 
# ---------- Données ----------
@st.cache_resource
def load():
    df, emb = rec.load_data()
    return df, emb, PCA(n_components=2).fit(emb)
 
 
@st.cache_data(show_spinner=False)
def cached_embed(text):
    return rec.embed_query(text)[0]
 
 
@st.cache_data(show_spinner=False)
def cached_explain(query, title, genres, synopsis):
    return rec.explain_match(query, title, genres, synopsis)
 
 
df, emb, pca = load()
labels = (df["title"] + " (" + df["annee"].astype(str) + ")").tolist()
all_genres = sorted({g.strip() for gs in df["genres"] for g in gs.split(",")})
st.session_state.setdefault("liked", [])
st.session_state.setdefault("disliked", [])
 
 
def vote(idx, like):
    st.session_state.liked = [i for i in st.session_state.liked if i != idx]
    st.session_state.disliked = [i for i in st.session_state.disliked if i != idx]
    (st.session_state.liked if like else st.session_state.disliked).append(idx)
 
 
# ---------- Composants ----------
def poster_style(genres):
    """Affiche générée : la teinte dépend du premier genre."""
    h = sum(ord(c) for c in genres.split(",")[0].strip()) * 7 % 360
    return f"background:linear-gradient(160deg,hsl({h} 55% 40%),hsl({(h + 45) % 360} 60% 17%))"
 
 
def ticket(r, why=None):
    e = html.escape
    initials = "".join(w[0] for w in r["title"].split()[:2]).upper()
    pct = max(r["similarite"], 0)
    why_html = f'<div class="why">{e(why)}</div>' if why else ""
    return (
        f'<div class="ticket"><div class="poster" style="{poster_style(r["genres"])}">'
        f'<b>{e(initials)}</b><span>{r["annee"]}</span></div>'
        f'<div class="tbody"><h4>{e(r["title"])}</h4>'
        f'<div class="meta">{e(r["genres"])} &nbsp;|&nbsp; note {r["note"]:.1f}/10</div>'
        f'<div class="syn">{e(r["synopsis"])}</div>{why_html}</div>'
        f'<div class="stub"><strong>{pct:.0%}</strong><small>similarité</small>'
        f'<div class="bar"><i style="width:{pct * 100:.0f}%"></i></div></div></div>'
    )
 
 
def show_results(recos, with_votes=False, prefix="", explain_query=None):
    if recos is None or len(recos) == 0:
        st.markdown('<div class="empty">Aucun film ne correspond. Élargissez les filtres à gauche.</div>',
                    unsafe_allow_html=True)
        return
    for _, r in recos.iterrows():
        why = None
        if explain_query:
            with st.spinner(f"Analyse de « {r['title']} »…"):
                try:
                    why = cached_explain(explain_query, r["title"], r["genres"], r["synopsis"])
                except Exception as ex:
                    why = f"Explication indisponible (llama3.2 installé et Ollama lancé ?) : {ex}"
        st.markdown(ticket(r, why), unsafe_allow_html=True)
        if with_votes:
            b1, b2, _ = st.columns([2, 2, 6])
            b1.button("👍 J'aime", key=f"{prefix}up{r['idx']}", on_click=vote, args=(r["idx"], True))
            b2.button("👎 Pas pour moi", key=f"{prefix}dn{r['idx']}", on_click=vote, args=(r["idx"], False))
 
 
# ---------- Barre latérale ----------
with st.sidebar:
    st.header("Filtres")
    st.caption("Ils s'appliquent aux trois onglets.")
    n = st.slider("Nombre de résultats", 1, 20, 5)
    genres = st.multiselect("Genres", all_genres)
    ymin, ymax = int(df.annee.min()), int(df.annee.max())
    years = st.slider("Années de sortie", ymin, ymax, (ymin, ymax))
    min_rating = st.slider("Note minimale", 0.0, 10.0, 0.0, 0.5)
    st.divider()
    st.caption(f"{len(df)} films, embeddings {emb.shape[1]} dimensions, modèle {rec.MODEL}")
mask = rec.build_mask(df, genres, years, min_rating)
 
# ---------- En-tête ----------
st.markdown(
    '<div class="hero"><h1>Ce soir, quel film ?</h1>'
    "<p>Choisissez un film que vous aimez, décrivez une envie, ou construisez votre profil de goût. "
    "Les films sont comparés par le sens de leur synopsis, pas par leurs mots-clés.</p></div>",
    unsafe_allow_html=True,
)
tab1, tab2, tab3 = st.tabs(["Un film que j'aime", "Une envie à décrire", "Mon profil de goût"])
 
# ---------- Onglet 1 : à partir d'un film ----------
with tab1:
    c1, c2 = st.columns([5, 1], vertical_alignment="bottom")
    choice = c1.selectbox("Film de référence", labels, index=None, key="film_choice",
                          placeholder="Tapez un titre…")
    c2.button("Surprenez-moi", on_click=lambda: st.session_state.update(film_choice=random.choice(labels)))
    if choice:
        idx = labels.index(choice)
        ref = df.iloc[idx]
        st.markdown(f'<div class="ref"><b>{html.escape(ref.title)}</b> ({ref.annee}), '
                    f'{html.escape(ref.genres)}<br><span class="syn">{html.escape(ref.synopsis)}</span></div>',
                    unsafe_allow_html=True)
        explain1 = st.checkbox("Expliquer chaque résultat avec l'IA", key="explain_film")
        show_results(rec.recommend_from_movie(idx, df, emb, n, mask),
                     explain_query=f"Un film similaire à {ref.title} : {ref.synopsis}" if explain1 else None)
    else:
        st.markdown('<div class="empty">Sélectionnez un film pour voir les plus proches.</div>',
                    unsafe_allow_html=True)
 
# ---------- Onglet 2 : recherche sémantique ----------
EXAMPLES = [
    "Une équipe d'explorateurs survit dans l'espace et fait des découvertes scientifiques",
    "Une comédie romantique légère dans une grande ville",
    "Un braquage minutieusement planifié qui tourne mal",
]
 
 
def use_example(text):
    st.session_state.desc_text = text
    st.session_state.desc_query = text
 
 
with tab2:
    st.text_area("Décrivez le film que vous voulez voir", key="desc_text", height=100,
                 placeholder="Un film de science-fiction sur l'exploration spatiale, la survie…")
    b_go, _ = st.columns([1, 4])
    if b_go.button("Rechercher", type="primary") and st.session_state.desc_text.strip():
        st.session_state.desc_query = st.session_state.desc_text
    st.caption("Exemples à essayer")
    for i, ex in enumerate(EXAMPLES):
        st.button(ex, key=f"ex{i}", on_click=use_example, args=(ex,))
    explain = st.checkbox("Expliquer chaque résultat avec l'IA", key="explain_desc")
    q = st.session_state.get("desc_query")
    if q:
        show_results(rec.rank(cached_embed(q), df, emb, n, mask=mask),
                     explain_query=q if explain else None)
    else:
        st.markdown('<div class="empty">Décrivez une envie ou cliquez sur un exemple.</div>',
                    unsafe_allow_html=True)
 
# ---------- Onglet 3 : profil de goût ----------
with tab3:
    st.write("Ajoutez des films aimés et détestés, glissez une consigne en langage naturel, "
             "puis affinez avec les boutons de vote : le profil se recalcule à chaque clic.")
    c1, c2 = st.columns(2)
    liked_labels = c1.multiselect("Films aimés", labels, default=[labels[i] for i in st.session_state.liked])
    disliked_labels = c2.multiselect("Films détestés", labels,
                                     default=[labels[i] for i in st.session_state.disliked])
    st.session_state.liked = [labels.index(x) for x in liked_labels]
    st.session_state.disliked = [labels.index(x) for x in disliked_labels
                                 if labels.index(x) not in st.session_state.liked]
    text = st.text_input("Consigne (facultatif)", placeholder="plus sombre, avec une touche d'humour…")
    a, b = st.columns(2)
    alpha = a.slider("Poids des films détestés", 0.0, 1.0, 0.5, 0.1)
    beta = b.slider("Poids de la consigne", 0.0, 1.0, 0.5, 0.1)
 
    liked, disliked = st.session_state.liked, st.session_state.disliked
    if liked or disliked:
        chips = "".join(f'<span class="chip up">{html.escape(df.title[i])}</span>' for i in liked)
        chips += "".join(f'<span class="chip down">{html.escape(df.title[i])}</span>' for i in disliked)
        st.markdown(chips, unsafe_allow_html=True)
 
    text_vec = cached_embed(text) if text.strip() else None
    profile = rec.build_profile(emb, liked, disliked, text_vec, alpha, beta)
 
    if profile is None:
        st.markdown('<div class="empty">Ajoutez au moins un film aimé ou une consigne pour créer votre profil.</div>',
                    unsafe_allow_html=True)
    else:
        recos = rec.rank(profile, df, emb, n, exclude=liked + disliked, mask=mask)
        left, right = st.columns([3, 2])
        with left:
            show_results(recos, with_votes=True, prefix="p")
        with right:
            xy = pca.transform(emb)
            p_xy = pca.transform(profile.reshape(1, -1))[0]
            fig = go.Figure()
            fig.add_scatter(x=xy[:, 0], y=xy[:, 1], mode="markers", name="Catalogue",
                            marker=dict(size=5, color="#4A3C5C"), text=labels, hoverinfo="text")
            for ids, name, color in [(liked, "Aimés", "#3FB8AF"), (disliked, "Détestés", "#FF6F91"),
                                     (list(recos["idx"]), "Recommandés", "#8FA8FF")]:
                if ids:
                    fig.add_scatter(x=xy[ids, 0], y=xy[ids, 1], mode="markers", name=name,
                                    marker=dict(size=11, color=color), text=[labels[i] for i in ids],
                                    hoverinfo="text")
            fig.add_scatter(x=[p_xy[0]], y=[p_xy[1]], mode="markers", name="Votre profil",
                            marker=dict(size=20, symbol="star", color="#F2B544",
                                        line=dict(width=1, color="#16111F")))
            fig.update_layout(title="Carte des goûts (projection PCA)", height=520,
                              paper_bgcolor="rgba(0,0,0,0)", plot_bgcolor="rgba(0,0,0,0)",
                              font=dict(color="#EDE7F3"), margin=dict(l=0, r=0, t=40, b=0),
                              xaxis=dict(visible=False), yaxis=dict(visible=False),
                              legend=dict(orientation="h", y=-0.05))
            st.plotly_chart(fig, use_container_width=True)
        if st.button("Réinitialiser le profil"):
            st.session_state.liked, st.session_state.disliked = [], []
            st.rerun()
 