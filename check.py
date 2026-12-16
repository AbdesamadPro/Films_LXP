import numpy as np
from recommender import load_data, embed_one, recommend_from_movie
from prepare_data import build_text

df, emb = load_data()
print(len(df), emb.shape)

# Le vecteur sauvegardé doit correspondre au texte de la même ligne (score ~1.0)
for i in [0, 100, 400]:
    v = embed_one(build_text(df.iloc[i]))
    print(df.title[i], round(float(v @ emb[i] / np.linalg.norm(v) / np.linalg.norm(emb[i])), 3))

# Voisins d'un film connu
i = int(df.index[df.title.str.contains("John Wick|Toy Story", regex=True)][0])
print("\nRéférence :", df.title[i])
print(recommend_from_movie(i, df, emb, 5)[["title", "similarite"]])