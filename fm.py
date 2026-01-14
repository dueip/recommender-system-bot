# fm_recommender.py
from __future__ import annotations

import json
from dataclasses import dataclass
from typing import Dict, List, Optional, Tuple

import numpy as np
import torch
import torch.nn as nn


@dataclass
class FMArtifacts:
    fm_state_dict_path: str
    fm_config_path: Optional[str] = None  
    user_ids_npy: Optional[str] = None
    item_ids_npy: Optional[str] = None  
    gender_idx_npy: Optional[str] = None
    age_idx_npy: Optional[str] = None


class FMWithUserAgeGenderDense(nn.Module):
    def __init__(self, n_users: int, n_gender: int, n_age: int, d_item: int, k: int):
        super().__init__()
        self.d_item = int(d_item)
        self.k = int(k)

        self.w0 = nn.Parameter(torch.zeros(1))

        self.w_dense = nn.Parameter(torch.zeros(self.d_item))

        self.v_dense = nn.Parameter(torch.zeros(self.d_item, self.k))

        self.w_user = nn.Embedding(n_users, 1)
        self.w_gender = nn.Embedding(n_gender, 1)
        self.w_age = nn.Embedding(n_age, 1)

        self.v_user = nn.Embedding(n_users, self.k)
        self.v_gender = nn.Embedding(n_gender, self.k)
        self.v_age = nn.Embedding(n_age, self.k)

    @torch.no_grad()
    def score_all_users_for_item(
        self,
        x_item: torch.Tensor,       
        gender_idx: torch.Tensor,   
        age_idx: torch.Tensor,      
        user_chunk: int = 200_000,
    ) -> torch.Tensor:
        device = x_item.device
        n_users = self.w_user.num_embeddings

        lin_item = torch.dot(self.w_dense, x_item)  

        v_item = x_item @ self.v_dense  

        gb = self.w0.squeeze()

        scores_out = torch.empty((n_users,), device=device, dtype=torch.float32)

        for s in range(0, n_users, user_chunk):
            e = min(s + user_chunk, n_users)
            u = torch.arange(s, e, device=device, dtype=torch.long)

            lin = (
                gb
                + lin_item
                + self.w_user(u).squeeze(-1)
                + self.w_gender(gender_idx[s:e]).squeeze(-1)
                + self.w_age(age_idx[s:e]).squeeze(-1)
            )

            v_cat = (
                self.v_user(u)
                + self.v_gender(gender_idx[s:e])
                + self.v_age(age_idx[s:e])
            )  

            inter = (v_cat * v_item.view(1, -1)).sum(dim=1)  
            scores_out[s:e] = (lin + inter).to(torch.float32)

        return scores_out

class FMRecommender:
    def __init__(self, device: Optional[str] = None):
        if device is None:
            device = "cuda" if torch.cuda.is_available() else "cpu"
        self.device: str = device

        self.model: Optional[FMWithUserAgeGenderDense] = None

        self.user_ids: Optional[np.ndarray] = None          
        self.gender_idx: Optional[np.ndarray] = None        
        self.age_idx: Optional[np.ndarray] = None          

        self.emb_by_item_id: Dict[int, np.ndarray] = {}
        self.d_item: Optional[int] = None
        self.k: Optional[int] = None


    def load(
        self,
        artifacts: FMArtifacts,
        items_embs: Dict[str, np.ndarray],  #
    ) -> None:
        self.user_ids = np.load(artifacts.user_ids_npy).astype(np.uint32, copy=False)
        self.gender_idx = np.load(artifacts.gender_idx_npy).astype(np.int64, copy=False)
        self.age_idx = np.load(artifacts.age_idx_npy).astype(np.int64, copy=False)

        state = torch.load(artifacts.fm_state_dict_path, map_location=self.device)

        d_item = int(state["w_dense"].numel())
        k = int(state["v_dense"].shape[1])
        n_users_ckpt = int(state["w_user.weight"].shape[0])

        n_gender = int(self.gender_idx.max() + 1) 
        n_age = int(self.age_idx.max() + 1) 

        model = FMWithUserAgeGenderDense(
            n_users=n_users_ckpt,
            n_gender=n_gender,
            n_age=n_age,
            d_item=d_item,
            k=k,
        ).to(self.device)

        model.load_state_dict(state, strict=True)
        model.eval()

        self.model = model
        self.d_item = d_item
        self.k = k

        emb_item_ids = np.asarray(items_embs["item_id"]).astype(np.uint32, copy=False)
        emb_vectors = np.asarray(items_embs["embedding"]).astype(np.float32, copy=False)

        emb_vectors = emb_vectors[:, :d_item]

        self.emb_by_item_id = {int(iid): emb_vectors[j] for j, iid in enumerate(emb_item_ids)}


    def recommend_users_for_item(
        self,
        item_id: int,
        topk: int = 100,
        user_chunk: int = 200_000,
    ) -> Tuple[List[int], List[float]]:
        x = self.emb_by_item_id.get(int(item_id))
        if x is None:
            return [], []

        model = self.model
        device = self.device

        x_t = torch.tensor(x, device=device, dtype=torch.float32)  # (d_item,)
        g_t = torch.tensor(self.gender_idx, device=device, dtype=torch.long)
        a_t = torch.tensor(self.age_idx, device=device, dtype=torch.long)

        with torch.no_grad():
            scores_all = model.score_all_users_for_item(
                x_item=x_t,
                gender_idx=g_t,
                age_idx=a_t,
                user_chunk=user_chunk,
            )  

            k_take = min(int(topk), int(scores_all.numel()))
            best_scores, best_idx = torch.topk(scores_all, k=k_take, largest=True, sorted=True)

        best_idx_cpu = best_idx.detach().cpu().numpy()
        best_scores_cpu = best_scores.detach().cpu().numpy().astype(float)

        top_user_ids = self.user_ids[best_idx_cpu].astype(np.uint32, copy=False)
        return top_user_ids.astype(int).tolist(), best_scores_cpu.tolist()

    import polars as pl
    def getSubmission(
        self,
        item_ids: pl.DataFrame,
        topn: int = 100,
        user_chunk: int = 200_000,
    ) -> pl.DataFrame:
        item_list = item_ids["item_id"].to_list()

        fallback = self.user_ids[:topn].astype(np.uint32, copy=False)
        if len(fallback) < topn:
            fallback = np.pad(fallback, (0, topn - len(fallback)), mode="edge").astype(np.uint32, copy=False)
        fallback_list = fallback.tolist()

        out_users: List[List[int]] = []

        for iid in item_list:
            users, _scores = self.recommend_users_for_item(
                int(iid),
                topk=topn,
                user_chunk=user_chunk,
            )

            if not users:
                out_users.append(fallback_list)
                continue

            users_u32 = np.asarray(users, dtype=np.uint32)
            if users_u32.size < topn:
                users_u32 = np.pad(users_u32, (0, topn - users_u32.size), mode="edge").astype(np.uint32, copy=False)
            out_users.append(users_u32[:topn].tolist())
        import polars as pl
        return item_ids.with_columns(
            pl.Series("user_id", out_users, dtype=pl.List(pl.UInt32))
        )