# preprocess_ml100k.py
import pandas as pd
import os

raw_dir = "ml-100k"  # put the extracted ML-100k here (u.data, u.item)
out_dir = "ml-100k-preprocessed"
os.makedirs(out_dir, exist_ok=True)

# u.data: user id | item id | rating | timestamp
u_data = os.path.join(raw_dir, "u.data")
ratings = pd.read_csv(u_data, sep='\t', header=None, names=['userId','movieId','rating','timestamp'])
ratings.to_csv(os.path.join(out_dir, "ratings.csv"), index=False)

# u.item: movie id | movie title | release date | video release date | IMDB url | genres (19 cols)
u_item = os.path.join(raw_dir, "u.item")
items = pd.read_csv(u_item, sep='|', header=None, encoding='latin-1')
# Use first two columns and the last 19 genre flags to construct a genres string
items = items.iloc[:, :5]  # movieId, title, release_date, video_rel, imdb
items.columns = ['movieId','title','release_date','video_release','imdb_url']
# If you have genre flags in another file, you can parse them — here we keep title only
items[['movieId','title']].to_csv(os.path.join(out_dir, "movies.csv"), index=False)
print("Preprocessed saved to", out_dir)

