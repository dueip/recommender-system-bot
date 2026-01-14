import polars as pl
import numpy as np


class BasicRecommendationSystem:
    def __init__(self):
        self.popular_users = None

    def train(self, interactions, users_metadata, items_metadata):
        self.popular_users = users_metadata.sort('train_interactions_rank').select('user_id').to_numpy()[:100].astype(np.uint32)
        
        pass

    def getSubmission(self, item_ids):
        if not isinstance(item_ids, pl.DataFrame):
            raise TypeError("item_ids must be a polars DataFrame")
        if "item_id" not in item_ids.columns:
            raise ValueError("item_ids must contain 'item_id' column")
        if self.popular_users is None:
            raise ValueError("popular_users is not set. Call train(...) first.")

        # Build a list-of-lists column (one identical array per row)
        users_col = np.tile(self.popular_users, (1 ,item_ids.height))

        users_col = users_col.T

        # Cast explicitly to a Polars List of UInt32 to reflect array[u32, 100]
        return item_ids.with_columns(
            pl.Series("user_id", users_col)
        )