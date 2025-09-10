# preprocess_ml.py
import pandas as pd
import os
import time

RAW_DIR = "ml-100k-preprocessed"
OUT_DIR = RAW_DIR
os.makedirs(OUT_DIR, exist_ok=True)

# Load ratings
ratings_path = os.path.join(RAW_DIR, "ratings.csv")
if not os.path.exists(ratings_path):
    raise FileNotFoundError(f"{ratings_path} not found. Place ratings.csv in {RAW_DIR}")

ratings = pd.read_csv(ratings_path)
# Normalize column names
ratings.columns = [c.strip() for c in ratings.columns]
# Common column name variants mapping
col_map = {}
if 'userId' not in ratings.columns:
    for cand in ['user_id','userid','user','userID','user_id']:
        if cand in ratings.columns:
            col_map[cand] = 'userId'
if 'itemId' not in ratings.columns:
    for cand in ['itemId','movieId','item_id','movie_id','item']:
        if cand in ratings.columns:
            col_map[cand] = 'itemId'
if 'rating' not in ratings.columns:
    for cand in ['rating','ratings','score']:
        if cand in ratings.columns:
            col_map[cand] = 'rating'
if 'timestamp' not in ratings.columns:
    # if there's no timestamp column, create synthetic timestamps preserving user ordering
    print("No timestamp column found — creating synthetic timestamps (monotonic).")
    ratings = ratings.reset_index(drop=True)
    ratings['timestamp'] = int(time.time()) - (len(ratings) - ratings.index).astype(int)

if col_map:
    ratings = ratings.rename(columns=col_map)

# Enforce column types
ratings = ratings[['userId','itemId','rating','timestamp']]
ratings['userId'] = ratings['userId'].astype(int)
ratings['itemId'] = ratings['itemId'].astype(int)
ratings['rating'] = ratings['rating'].astype(float)
ratings['timestamp'] = ratings['timestamp'].astype(int)

ratings.to_csv(os.path.join(OUT_DIR, "ratings_processed.csv"), index=False)
print("Saved processed ratings to", os.path.join(OUT_DIR, "ratings_processed.csv"))

# Load items / movies
movies_path = os.path.join(RAW_DIR, "movies.csv")
if not os.path.exists(movies_path):
    raise FileNotFoundError(f"{movies_path} not found. Place movies.csv in {RAW_DIR}")

movies = pd.read_csv(movies_path)
movies.columns = [c.strip() for c in movies.columns]
# standardize to movieId/title/genres
col_map_m = {}
if 'movieId' not in movies.columns and 'itemId' not in movies.columns:
    for cand in ['movieId','itemId','movie_id','id','movieId','movie_id']:
        if cand in movies.columns:
            col_map_m[cand] = 'movieId'
if 'title' not in movies.columns:
    for cand in ['title','name','movieTitle','movie_title']:
        if cand in movies.columns:
            col_map_m[cand] = 'title'
if 'genres' not in movies.columns:
    # if there are no genres, create empty genre column
    movies['genres'] = movies.get('genres', '')
if col_map_m:
    movies = movies.rename(columns=col_map_m)

# ensure movieId is int
movies['movieId'] = movies['movieId'].astype(int)
movies['title'] = movies['title'].astype(str)
if 'genres' not in movies.columns:
    movies['genres'] = ""
movies['genres'] = movies['genres'].fillna("")

movies.to_csv(os.path.join(OUT_DIR, "movies_processed.csv"), index=False)
print("Saved processed movies to", os.path.join(OUT_DIR, "movies_processed.csv"))

