# run_demo.py  (updated)
import pandas as pd
import random
import pickle, os
from agents.analyst import Analyst
from agents.searcher import Searcher
from agents.reflector import Reflector
from agents.manager import Manager
from llm_adapter import LLMAdapter
from utils.title_resolver import build_title_mappings, resolve_title_to_id

DATA_DIR = "ml-100k"
RATINGS = os.path.join(DATA_DIR, "ratings_processed.csv")
MOVIES = os.path.join(DATA_DIR, "movies_processed.csv")
VECTOR_DIR = os.path.join("models", "vectorstore")

def load_data():
    r = pd.read_csv(RATINGS)
    m = pd.read_csv(MOVIES)
    return r, m

def load_vector_meta():
    with open(os.path.join(VECTOR_DIR, "movies_meta.pkl"), "rb") as f:
        meta = pickle.load(f)
    return meta

def generate_candidates_from_movie(movie_id, movies_df, vector_meta, topk=50):
    """
    Generate candidate movieIds near the given movie_id using the FAISS embedding index if available.
    Fallback: random sample.
    """
    try:
        # vector_meta contains 'ids' and 'texts' if saved by build_vector_store.py
        ids = vector_meta['ids']
        texts = vector_meta['texts']
        idx = ids.index(movie_id)
        # Use simple neighbor search using in-memory approach if faiss index not loaded here:
        # For simplicity, sample neighbors that are not the same id.
        # If you want exact FAISS NN, load the index via faiss.read_index and query using the embedding from model.
        cand = [m for m in ids if m != movie_id]
        random.shuffle(cand)
        return cand[:topk]
    except Exception:
        # fallback: random sample from movies_df
        cand = movies_df['movieId'].sample(min(len(movies_df), topk)).tolist()
        cand = [int(x) for x in cand if int(x) != movie_id]
        return cand[:topk]

def main(user_id=None, movie_name=None, topk=10):
    ratings, movies = load_data()
    vector_meta = load_vector_meta() if os.path.exists(os.path.join(VECTOR_DIR,"movies_meta.pkl")) else None

    # build title mappings
    title_to_ids, id_to_title = build_title_mappings(movies.rename(columns={'movieId':'movieId','title':'title'}))

    # build agents
    analyst = Analyst(profile_df=movies.rename(columns={'movieId':'itemId'}), interactions_df=ratings.rename(columns={'movieId':'itemId'}))
    searcher = Searcher()
    llm = LLMAdapter(mode="hf", model_name="gpt2")  # lightweight LLM for reflection (optional)
    reflector = Reflector(llm=llm)
    manager = Manager(agents={'analyst': analyst, 'searcher': searcher, 'reflector': reflector}, llm=llm)

    if movie_name:
        movie_id, candidates_meta = resolve_title_to_id(movie_name, title_to_ids, id_to_title, top_n=5, vectorstore_dir=VECTOR_DIR)
        if movie_id is None:
            print(f"Could not resolve movie title: '{movie_name}'. Exiting.")
            return
        print(f"Resolved '{movie_name}' -> id {movie_id} (title: '{id_to_title.get(movie_id)}')")
        if candidates_meta:
            print("Top matches / candidates:")
            for mid, t in candidates_meta:
                print(f" - {t} (id={mid})")
        # candidate generation near this movie
        candidates = generate_candidates_from_movie(movie_id, movies, vector_meta, topk=50)
        # ensure movie itself is not in candidates
        candidates = [c for c in candidates if c != movie_id]
        # optionally ensure candidate ids are int
        candidates = [int(c) for c in candidates]
        task = {'type':'sr', 'user_id': user_id, 'candidates': candidates}
    else:
        # previous behavior: sample candidates
        candidates = random.sample(list(movies['movieId'].astype(int)), 50)
        task = {'type':'sr', 'user_id': user_id, 'candidates': candidates}

    out = manager.run(task)
    ranking = out['ranking']
    print("Top recommendations (IDs):", ranking[:topk])
    id_to_title_local = movies.set_index('movieId')['title'].to_dict()
    for i, mid in enumerate(ranking[:topk], start=1):
        print(f"{i}. {id_to_title_local.get(mid,'-')} (id={mid})")
    '''if 'reflection' in out:
        refl = out['reflection']
        print("\nReflection issues:", refl.get('issues'))
        suggestion = refl.get('suggestion')
        if suggestion is None:
            print("Reflection suggestion: <none>")
        else:
            # If the suggestion is long, print it in readable lines
            s = str(suggestion)
            print("\nReflection suggestion:\n" + "-"*40)
            print(s)
            print("-"*40)'''
            
if __name__ == "__main__":
    import argparse
    p = argparse.ArgumentParser()
    p.add_argument("--user", type=int, default=None)
    p.add_argument("--topk", type=int, default=10)
    p.add_argument("--movie", type=str, default=None, help="Movie title to base recommendations on")
    args = p.parse_args()
    main(user_id=args.user, movie_name=args.movie, topk=args.topk)
