# agents/analyst.py
from .base_agent import BaseAgent
import pandas as pd
import numpy as np
from sklearn.neighbors import NearestNeighbors

class Analyst(BaseAgent):
    def __init__(self, name="Analyst", profile_df=None, interactions_df=None, config=None):
        super().__init__(name, config=config)
        self.profile_df = profile_df  # item/user metadata
        self.interactions_df = interactions_df  # user-item interactions
        self._build_user_item_matrix()

    def _build_user_item_matrix(self):
        if self.interactions_df is None:
            self.user_item = None
            return
        pivot = self.interactions_df.pivot_table(index='userId', columns='itemId', values='rating', fill_value=0)
        self.user_ids = pivot.index.to_list()
        self.item_ids = pivot.columns.to_list()
        self.mat = pivot.values
        # simple kNN
        self.knn = NearestNeighbors(metric='cosine', n_neighbors=5)
        self.knn.fit(self.mat)

    def run(self, user_id=None, item_id=None, topk=5):
        # Provide simple analysis: top items by user, top similar users
        out = {}
        if user_id is not None and self.interactions_df is not None:
            u_rows = self.interactions_df[self.interactions_df.userId == user_id]
            out['history'] = u_rows.sort_values('timestamp', ascending=False).head(20).to_dict(orient='records')
            # simple long/short term split
            recent = u_rows.sort_values('timestamp', ascending=False).head(5)
            out['recent'] = recent.to_dict(orient='records')
        if item_id is not None and self.profile_df is not None:
            item_row = self.profile_df[self.profile_df.itemId == item_id]
            if not item_row.empty:
                out['item_meta'] = item_row.iloc[0].to_dict()
        return {"text": out}

