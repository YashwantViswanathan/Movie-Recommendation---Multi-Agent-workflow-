# build_vector_store.py
import pandas as pd
import os
from sentence_transformers import SentenceTransformer
import faiss
import numpy as np
import pickle

DATA_DIR = "ml-100k"
MOVIES = os.path.join(DATA_DIR, "movies_processed.csv")
OUT_DIR = os.path.join("models", "vectorstore")
os.makedirs(OUT_DIR, exist_ok=True)

movies = pd.read_csv(MOVIES)
# Compose text for embedding
movies['text'] = movies['title'].fillna('') + " | " + movies['genres'].fillna('')
texts = movies['text'].tolist()
ids = movies['movieId'].tolist()

print("Loading embedding model (this downloads ~100MB)...")
model_name = "all-MiniLM-L6-v2"
model = SentenceTransformer(model_name)
embs = model.encode(texts, show_progress_bar=True)
embs = np.array(embs).astype('float32')
dim = embs.shape[1]

print("Building FAISS index...")
index = faiss.IndexFlatL2(dim)
index.add(embs)
faiss.write_index(index, os.path.join(OUT_DIR, "movies.index"))

meta = {"ids": ids, "texts": texts, "movies_df": movies}
with open(os.path.join(OUT_DIR, "movies_meta.pkl"), "wb") as f:
    pickle.dump(meta, f)

print("Saved index to", OUT_DIR)

