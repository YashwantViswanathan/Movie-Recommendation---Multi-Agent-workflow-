# utils/title_resolver.py
import difflib
from typing import List, Tuple, Optional
import os
import pickle

# Optional import for embedding fallback (vector store)
try:
    from tools.vector_store import SimpleVectorStore
    EMB_AVAILABLE = True
except Exception:
    EMB_AVAILABLE = False

def build_title_mappings(movies_df):
    # movies_df should have columns: movieId, title, genres (optional)
    id_to_title = dict(zip(movies_df['movieId'].astype(int).tolist(), movies_df['title'].tolist()))
    title_to_ids = {}
    for mid, title in id_to_title.items():
        title_norm = title.strip().lower()
        title_to_ids.setdefault(title_norm, []).append(mid)
    return title_to_ids, id_to_title

def resolve_title_to_id(title: str, title_to_ids: dict, id_to_title: dict,
                        top_n=3, vectorstore_dir: str = None) -> Tuple[Optional[int], List[Tuple[int,str]]]:
    """
    Try to resolve a movie title string to a movieId.
    Returns: (best_id or None, list_of_candidates [(id,title), ...])
    Strategy:
      1. exact (case-insensitive)
      2. substring match
      3. difflib.get_close_matches
      4. vectorstore nearest neighbor search on titles/text (if vectorstore_dir provided and available)
    """
    q = title.strip().lower()
    # exact
    if q in title_to_ids:
        ids = title_to_ids[q]
        candidates = [(mid, id_to_title[mid]) for mid in ids]
        return ids[0], candidates

    # substring match (any title containing the substring)
    substring_matches = []
    for tnorm, mids in title_to_ids.items():
        if q in tnorm:
            for mid in mids:
                substring_matches.append((mid, id_to_title[mid]))
    if substring_matches:
        return substring_matches[0][0], substring_matches[:top_n]

    # difflib fuzzy matching on the titles list
    all_titles = list(title_to_ids.keys())
    close = difflib.get_close_matches(q, all_titles, n=top_n, cutoff=0.6)
    if close:
        candidates = []
        for c in close:
            for mid in title_to_ids.get(c, []):
                candidates.append((mid, id_to_title[mid]))
        return candidates[0][0], candidates[:top_n]

    # embedding-based fallback (if available and directory provided)
    if EMB_AVAILABLE and vectorstore_dir is not None:
        try:
            vs = SimpleVectorStore()
            vs.load(os.path.join(vectorstore_dir, "movies"))
            # search returns texts with ids as stored in meta; our SimpleVectorStore stored ids list
            results = vs.search(title, topk=top_n)
            # results are dicts: {"id": id, "text": text}
            candidates = []
            for r in results:
                mid = int(r['id'])
                candidates.append((mid, id_to_title.get(mid, r.get('text',''))))
            if candidates:
                return candidates[0][0], candidates
        except Exception:
            pass

    # nothing found
    return None, []

