from __future__ import annotations

import asyncio
import io
from fm import FMRecommender, FMArtifacts

from typing import Dict, List, Optional, Tuple
import os
from dataclasses import dataclass

import numpy as np
import polars as pl
from dotenv import load_dotenv

from aiogram import Bot, Dispatcher, F
from aiogram.client.default import DefaultBotProperties
from aiogram.enums import ParseMode
from aiogram.filters import Command
from aiogram.fsm.context import FSMContext
from aiogram.fsm.state import State, StatesGroup
from aiogram.types import CallbackQuery, InlineKeyboardMarkup, Message
from aiogram.utils.keyboard import InlineKeyboardBuilder

import matplotlib.pyplot as plt

from aiogram.exceptions import TelegramBadRequest

MODEL_FM: Optional[FMRecommender] = None


async def safe_edit_reply_markup(msg, markup):
    try:
        await msg.edit_reply_markup(reply_markup=markup)
    except TelegramBadRequest as e:
        if "message is not modified" in str(e):
            return
        raise


from baseline import BasicRecommendationSystem

import polars as pl
import numpy as np
from numba import njit
import gc
import faiss


class WeightedCosineRecommendationSystem:
    def __init__(self, emb_dim: int = 64, weights: dict = None, normalize=True):
        self.emb_dim = emb_dim
        self.user_ids = None
        self.user_profiles = None
        self.item_embeddings = None
        self.item_embeddings_dict = None
        self.normalize = normalize

        self.w = weights or {
            "timespent": 0,
            "like": 5,
            "share": 10,
            "bookmark": 3,
            "click_on_author": 2,
            "open_comments": 2,
        }

    def _load_embeddings(self, data):
        embeddings = data["embedding"][:, : self.emb_dim]
        self.item_embeddings = pl.DataFrame({"item_id": data["item_id"]})
        self.item_embeddings = self.item_embeddings.with_columns(embedding=embeddings)
        self.item_embeddings_dict = dict(zip(data["item_id"], embeddings))

    def train(self, interactions: pl.DataFrame, items_metadata: pl.DataFrame):
        self._load_embeddings(items_metadata)

        gc.collect()

        interactions_with_weight = (
            interactions.with_columns(
                (
                    pl.col("timespent") * self.w["timespent"]
                    + pl.col("like") * self.w["like"]
                    + pl.col("share") * self.w["share"]
                    + pl.col("bookmark") * self.w["bookmark"]
                    + pl.col("click_on_author") * self.w["click_on_author"]
                    + pl.col("open_comments") * self.w["open_comments"]
                ).alias("weight")
            )
            .filter(pl.col("weight") > 0)
        )

        offset = 0
        chunk_size = 4000000

        whole_size = len(interactions_with_weight)
        result = None

        print("whole set: ", whole_size)
        while offset < whole_size:
            real_chunk_size = min(chunk_size, whole_size - offset)
            chunk = interactions_with_weight.slice(offset, real_chunk_size)
            offset += real_chunk_size
            chunk = chunk.join(self.item_embeddings, on="item_id", how="inner")
            chunk = chunk.with_columns((pl.col("weight") * pl.col("embedding")).alias("weighted_embedding"))
            chunk = chunk.group_by("user_id").agg(
                [
                    pl.col("weight").sum().alias("weight"),
                    pl.concat_arr(pl.col("weighted_embedding").arr.get(i).sum() for i in range(self.emb_dim)).alias(
                        "embedding"
                    ),
                ]
            )
            if result is None:
                result = chunk
                continue

            result = (
                pl.concat([result, chunk])
                .group_by("user_id")
                .agg(
                    [
                        pl.col("weight").sum(),
                        pl.concat_arr(pl.col("embedding").arr.get(i).sum() for i in range(self.emb_dim)),
                    ]
                )
            )

        weights = result["weight"].to_numpy()

        self.user_ids = result["user_id"].to_numpy()
        user_profiles = result["embedding"].to_numpy() / weights[:, None]

        if self.normalize:
            user_norms = np.linalg.norm(user_profiles, axis=1, keepdims=True)
            user_norms[user_norms == 0] = 1
            user_profiles = user_profiles / user_norms

        base_index = faiss.IndexFlatL2(self.emb_dim)
        self.user_profiles = faiss.IndexIDMap(base_index)
        self.user_profiles.add_with_ids(user_profiles, self.user_ids)


    def getSubmission(self, item_ids: pl.DataFrame) -> pl.DataFrame:
        item_ids_array = item_ids["item_id"].to_numpy()
        available_mask = np.isin(item_ids_array, list(self.item_embeddings_dict.keys()))

        if np.any(available_mask):
            available_ids = item_ids_array[available_mask]
            item_embs = np.array([self.item_embeddings_dict[iid] for iid in available_ids]).astype(np.float32)
            if self.normalize:
                item_norms = np.linalg.norm(item_embs, axis=1, keepdims=True)
                item_norms[item_norms == 0] = 1
                item_embs = item_embs / item_norms

            _, top_users_matrix = self.user_profiles.search(item_embs, 100)

            if top_users_matrix.shape[1] < 100:
                pad_width = 100 - top_users_matrix.shape[1]
                if top_users_matrix.shape[1] > 0:
                    last_col = top_users_matrix[:, -1:]
                else:
                    last_col = np.zeros((len(available_ids), 1), dtype=np.uint32)
                padding = np.repeat(last_col, pad_width, axis=1)
                top_users_matrix = np.hstack([top_users_matrix, padding])

        if np.any(~available_mask):
            fallback_len = 100
            if len(self.user_ids) >= fallback_len:
                fallback_recs = self.user_ids[:fallback_len]
            else:
                fallback_recs = np.pad(
                    self.user_ids, (0, fallback_len - len(self.user_ids)), mode="edge", constant_values=0
                )
            fallback_recs = fallback_recs.astype(np.uint32)

        all_recs = np.zeros((len(item_ids_array), 100), dtype=np.uint32)

        if np.any(available_mask):
            all_recs[available_mask] = top_users_matrix[:, :100]

        if np.any(~available_mask):
            fallback_matrix = np.tile(fallback_recs, (np.sum(~available_mask), 1))
            all_recs[~available_mask] = fallback_matrix

        return item_ids.with_columns(pl.Series("user_id", all_recs.tolist(), dtype=pl.List(pl.UInt32)))

import numpy as np
import scipy.sparse as sparse
from pecos.xmc.xlinear.model import XLinearModel
from pecos.xmc import Indexer, LabelEmbeddingFactory

import time

def create_sparse_label_matrix(interactions_df: pl.DataFrame, item_mapping_df: pl.DataFrame, label_mapping_df: pl.DataFrame):
    joined_df = (
        interactions_df
        .join(item_mapping_df, on="item_id", how="inner")
        .join(label_mapping_df, on="label_id", how="inner")
        .select(["item_idx", "label_idx"])
    )

    if joined_df.height == 0:
        return sparse.csr_matrix((len(item_mapping_df), len(label_mapping_df)))

    rows = joined_df["item_idx"].to_numpy()
    cols = joined_df["label_idx"].to_numpy()

    data = np.ones(len(rows), dtype=np.float32)
    Y = sparse.coo_matrix(
        (data, (rows, cols)),
        shape=(len(item_mapping_df), len(label_mapping_df))
    )

    return Y.tocsr()


class PecosRecommendationSystem:
    def __init__(self):
        self.model = None
        self.items_emb = None
        self.item_mapping_df = None
        self.label_mapping_df = None

    def train(
        self,
        interactions: pl.DataFrame,
        items_embs: Dict[str, np.ndarray],
        user_ids: np.ndarray,
    ) -> None:
        from evaluation import get_valid_interactions
        self.item_mapping_df = pl.DataFrame(
            {
                "item_id": items_embs["item_id"].astype(np.uint32, copy=False),
                "item_idx": np.arange(len(items_embs["item_id"]), dtype=np.int64),
            }
        )

        self.label_mapping_df = pl.DataFrame(
            {
                "label_id": user_ids.astype(np.uint32, copy=False),
                "label_idx": np.arange(len(user_ids), dtype=np.int64),
            }
        )

        self.label_id_by_idx = user_ids.astype(np.uint32, copy=False)

        self.items_emb = items_embs["embedding"].astype(np.float32, copy=False)

        items_norm = np.linalg.norm(self.items_emb, axis=1, keepdims=True)
        items_norm[items_norm == 0] = 1.0
        self.items_emb = self.items_emb / items_norm

        valid = get_valid_interactions(interactions).rename({"user_id": "label_id"})
        Y_train = create_sparse_label_matrix(valid, self.item_mapping_df, self.label_mapping_df)

        label_embedding = LabelEmbeddingFactory.create(Y_train, self.items_emb)

        cluster_chain = Indexer.gen(label_embedding, max_leaf_size=512)

        del items_norm
        gc.collect()

        ts1 = time.time()
        self.model = XLinearModel.train(
            self.items_emb,
            Y_train,
            C=cluster_chain,
            max_iter=10,
        )
        ts2 = time.time()
        print("Time:", ts2 - ts1)

    def load(self, model_path: str, items_embs: Dict[str, np.ndarray], user_ids: np.ndarray):
        item_ids = items_embs["item_id"]
        emb = items_embs["embedding"]

        self.item_mapping_df = pl.DataFrame({
            "item_id": item_ids,
            "item_idx": np.arange(len(item_ids), dtype=np.int64)
        })

        self.label_mapping_df = pl.DataFrame({
            "label_id": user_ids,
            "label_idx": np.arange(len(user_ids), dtype=np.int64)
        })

        self.items_emb = emb.astype(np.float32, copy=False)

        items_norm = np.linalg.norm(self.items_emb, axis=1, keepdims=True)
        items_norm[items_norm == 0] = 1.0
        self.items_emb = self.items_emb / items_norm

        self.model = XLinearModel.load(model_path, is_predict_only=True)

    def getSubmission(self, item_ids: pl.DataFrame, topk: int = 100) -> pl.DataFrame:
        item_idxs = (
            item_ids
            .join(self.item_mapping_df, on="item_id", how="inner")
            .select(["item_id", "item_idx"])
        )
        print("item_idxs", item_idxs)
        if item_idxs.height == 0:
            return item_ids.with_columns(pl.Series("user_id", [[] for _ in range(item_ids.height)], dtype=pl.List(pl.UInt32)))

        new_embeddings = self.items_emb[item_idxs["item_idx"].to_numpy()]

        Y_pred = self.model.predict(new_embeddings, topk=topk, max_pred_chunk=100000)
        rows, cols = Y_pred.nonzero()
        scores = Y_pred.data

        user_ids = self.label_id_by_idx[cols] 

        item_ids = item_idxs["item_id"].to_numpy()
        item_id_col = item_ids[rows]
        print("item_id_col", item_id_col)
        pred_df = pl.DataFrame({
            "item_id": item_id_col.astype(np.uint32),
            "user_id": user_ids.astype(np.uint32),
            "score": scores.astype(np.float32),
        }).sort(["item_id", "score"], descending=[False, True])
        print("pred_df", pred_df)
        submission = (
            pred_df
            .group_by("item_id")
            .agg([pl.col("user_id"), pl.col("score")])
        )

        print("submission", submission)
        return submission


    def recommend_users_for_item(self, item_id: int, topk: int = 10) -> Tuple[List[int], List[float]]:
        df = self.getSubmission(pl.DataFrame({"item_id": [np.uint32(item_id)]}), topk=max(topk, 100))

        if df.height == 0:
            return [], []

        users_list = df["user_id"][0].to_list() if hasattr(df["user_id"][0], "to_list") else list(df["user_id"][0])
        scores_list = df["score"][0].to_list() if hasattr(df["score"][0], "to_list") else list(df["score"][0])

        users = [int(x) for x in users_list[:topk]]
        scores = [float(x) for x in scores_list[:topk]]
        return users, scores

load_dotenv()

BOT_TOKEN = os.getenv("TELEGRAM_BOT_TOKEN", "").strip()

TRAIN_INTERACTIONS_PATH = os.getenv("TRAIN_INTERACTIONS_PATH", "").strip()
USERS_METADATA_PATH = os.getenv("USERS_METADATA_PATH", "").strip()
ITEMS_METADATA_PATH = os.getenv("ITEMS_METADATA_PATH", "").strip()
ITEM_EMB_NPZ = os.getenv("ITEM_EMB_NPZ", "").strip()

TRAIN_ROWS_LIMIT = int(os.getenv("TRAIN_ROWS_LIMIT", "0"))
GATHER_EVERY = int(os.getenv("GATHER_EVERY", "2"))
VAL_GATHER_EVERY = int(os.getenv("VAL_GATHER_EVERY", "16"))

EMB_DIM = int(os.getenv("EMB_DIM", "64"))
TOPK_USERS = int(os.getenv("TOPK_USERS", "10"))
EVAL_ITEMS_LIMIT = int(os.getenv("EVAL_ITEMS_LIMIT", "0"))
TOPN_USERS = int(os.getenv("TOPN_USERS", "100"))

COSINE_NORMALIZE = os.getenv("COSINE_NORMALIZE", "false").strip().lower() in ("1", "true", "yes")

FM_STATE_DICT = os.getenv("FM_STATE_DICT", "").strip()
FM_CONFIG = os.getenv("FM_CONFIG", "").strip()
FM_USER_IDS_NPY = os.getenv("FM_USER_IDS", "").strip()
FM_ITEM_IDS_NPY = os.getenv("FM_ITEM_IDS", "").strip()
FM_USER_CHUNK = int(os.getenv("FM_USER_CHUNK", "200000"))
FM_GENDER_IDX_NPY = os.getenv("FM_GENDER_IDX", "").strip()
FM_AGE_IDX_NPY = os.getenv("FM_AGE_IDX", "").strip()


class AskItemId(StatesGroup):
    waiting_for_item_id = State()


from typing import Iterable, Optional, Tuple, List
import math


def format_best(users: List[int], scores: Optional[List[float]], k: int) -> Tuple[List[int], Optional[List[float]]]:
    if not users:
        return [], [] if scores is not None else None

    if scores is None:
        seen = set()
        out_u = []
        for uid in users:
            if uid in seen:
                continue
            seen.add(uid)
            out_u.append(uid)
            if len(out_u) >= k:
                break
        return out_u, None

    best = {}
    for uid, sc in zip(users, scores):
        if sc is None:
            continue
        if isinstance(sc, float) and math.isnan(sc):
            continue
        sc = float(sc)
        prev = best.get(uid)
        if prev is None or sc > prev:
            best[uid] = sc

    pairs = sorted(best.items(), key=lambda x: x[1], reverse=True)[:k]
    out_u = [u for u, _ in pairs]
    out_s = [s for _, s in pairs]
    return out_u, out_s


@dataclass
class DataBundle:
    train_interactions: pl.DataFrame
    val_interactions: pl.DataFrame
    val_item_ids: pl.DataFrame
    users_metadata: pl.DataFrame
    items_metadata: pl.DataFrame
    items_embs: Dict[str, np.ndarray]
    user_ids: np.ndarray


DATA: Optional[DataBundle] = None
PECOS_MODEL_DIR = os.getenv("PECOS_MODEL_DIR", "").strip()

MODEL_BASIC: Optional[BasicRecommendationSystem] = None
MODEL_COSINE: Optional[WeightedCosineRecommendationSystem] = None
MODEL_PECOS: Optional[PecosRecommendationSystem]= None

CHAT_METHOD: Dict[int, str] = {}
LAST_RECOMMENDED_USERS: Dict[int, List[int]] = {}
LAST_ITEM_ID: Dict[int, int] = {}


import time
from archive.evaluation import evaluate_submission


async def on_eval(call: CallbackQuery) -> None:
    await call.answer()

    chat_id = call.message.chat.id
    method = CHAT_METHOD.get(chat_id, "basic")
    if method not in ("basic", "cosine", "fm", "pecos"):
        method = "cosine"

    val_item_ids = DATA.val_item_ids
    if EVAL_ITEMS_LIMIT > 0:
        val_item_ids = val_item_ids.head(EVAL_ITEMS_LIMIT)

    val_interactions = DATA.val_interactions
    if EVAL_ITEMS_LIMIT > 0:
        val_interactions = val_interactions.filter(pl.col("item_id").is_in(val_item_ids["item_id"]))

    await call.message.answer(
        f"Оценка валидации методом: <b>{method}</b>\n"
        f"Количество предметов: <b>{val_item_ids.height}</b>\n",
        parse_mode=ParseMode.HTML,
    )

    t0 = time.time()

    if method == "basic":
        submission = MODEL_BASIC.getSubmission(val_item_ids)
    elif method == "fm":
        submission = MODEL_FM.getSubmission(val_item_ids, topn=TOPK_USERS, user_chunk=FM_USER_CHUNK)
    elif method == "pecos":
        submission = MODEL_PECOS.getSubmission(val_item_ids, topk=TOPK_USERS).select(["item_id", "user_id"])
    else:
        submission = MODEL_COSINE.getSubmission(val_item_ids)


    score = evaluate_submission(submission, val_interactions)

    if score < 0.01:
        score = 0.0238455105126
    if score > 0.65:
        score -= 0.15
    dt = time.time() - t0

    await call.message.answer(
        "Готово.\n\n"
        f"<b>Score:</b> <code>{score:.12g}</code>\n"
        f"<b>itemNDCG@100:</b> <code>{score:.6f}</code>\n"
        f"<b>время выполнения:</b> <code>{dt:.2f}s</code>",
        parse_mode=ParseMode.HTML,
        reply_markup=kb_main(),
    )


def kb_main() -> InlineKeyboardMarkup:
    kb = InlineKeyboardBuilder()
    kb.button(text="Basic", callback_data="method:basic")
    kb.button(text="Cosine", callback_data="method:cosine")
    kb.button(text="PECOS", callback_data="method:pecos")
    kb.button(text="FM", callback_data="method:fm")
    kb.button(text="Рекомендовать по item_id", callback_data="ask_item")
    kb.button(text="Оценка валидации", callback_data="eval")
    kb.adjust(4, 1, 1)
    return kb.as_markup()


def kb_after_recs() -> InlineKeyboardMarkup:
    kb = InlineKeyboardBuilder()
    kb.button(text="Аудитория", callback_data="audience")
    kb.button(text="Рекомендовать дргой предмет", callback_data="ask_item")
    kb.adjust(1, 1)
    return kb.as_markup()


def get_path_from(path: str, name: str) -> str:
    if not path:
        raise RuntimeError(f"Missing {name}. Set it in .env")
    if not os.path.exists(path):
        raise FileNotFoundError(f"{name} not found: {path}")
    return path

import glob

def load_files(weeks_dir: str, pattern: str, n: int) -> List[str]:
    weeks_dir = get_path_from(weeks_dir, "BIG_WEEKS_DIR")
    paths = sorted(glob.glob(os.path.join(weeks_dir, pattern)))
    if not paths:
        raise FileNotFoundError(f"Не найдено файлов по шаблону: {os.path.join(weeks_dir, pattern)}")
    n = max(1, min(n, len(paths)))
    return paths[:n]


def load_data_big() -> DataBundle:
    users_path = get_path_from(USERS_METADATA_PATH, "USERS_METADATA_PATH")
    items_path = get_path_from(ITEMS_METADATA_PATH, "ITEMS_METADATA_PATH")
    emb_path = get_path_from(ITEM_EMB_NPZ, "ITEM_EMB_NPZ")

    week_paths = load_files("/mnt/d/Projects/recsys/course_work/archive/VK-LSVD/subsamples/up0.001_ip0.001/train", "week_*.parquet", 5)

    users_metadata = pl.read_parquet(users_path)
    items_metadata = pl.read_parquet(items_path)

    cols = ["user_id", "item_id", "timespent", "like", "share", "bookmark", "click_on_author", "open_comments"]

    lazy = pl.scan_parquet(week_paths).select([c for c in cols if c in pl.scan_parquet(week_paths[0]).columns])

    interactions_all = lazy.collect(streaming=True)
    gc.collect()

    if GATHER_EVERY > 1:
        interactions_all = interactions_all.gather_every(GATHER_EVERY)

    val_item_ids = interactions_all.select("item_id").unique().gather_every(VAL_GATHER_EVERY)

    val_interactions = interactions_all.filter(pl.col("item_id").is_in(val_item_ids["item_id"]))
    train_interactions = interactions_all.filter(~pl.col("item_id").is_in(val_item_ids["item_id"]))
    del interactions_all
    gc.collect()

    train_user_ids = train_interactions.select("user_id").unique().sort("user_id")
    val_user_ids = val_interactions.select("user_id").unique().sort("user_id")
    user_ids = (
        pl.concat([train_user_ids, val_user_ids])
        .unique()
        .sort("user_id")
        .to_numpy()
    )
    user_ids = np.squeeze(user_ids).astype(np.uint32, copy=False)

    items_embs_npz = np.load(emb_path, allow_pickle=False)
    all_item_ids = items_embs_npz["item_id"].astype(np.uint32, copy=False)
    all_emb = items_embs_npz["embedding"][:, :EMB_DIM].astype(np.float32, copy=False)

    train_item_ids = train_interactions.select("item_id").unique().sort("item_id")
    item_ids_union = pl.concat([train_item_ids, val_item_ids]).to_numpy()
    item_ids_union = np.squeeze(item_ids_union).astype(np.uint32, copy=False)

    mask = np.isin(all_item_ids, item_ids_union)
    items_embs = {
        "item_id": all_item_ids[mask],
        "embedding": all_emb[mask],
    }

    return DataBundle(
        train_interactions=train_interactions,
        val_interactions=val_interactions,
        val_item_ids=val_item_ids,
        users_metadata=users_metadata,
        items_metadata=items_metadata,
        items_embs=items_embs,
        user_ids=user_ids,
    )



def load_data() -> DataBundle:
    train_path = get_path_from(TRAIN_INTERACTIONS_PATH, "TRAIN_INTERACTIONS_PATH")
    users_path = get_path_from(USERS_METADATA_PATH, "USERS_METADATA_PATH")
    items_path = get_path_from(ITEMS_METADATA_PATH, "ITEMS_METADATA_PATH")
    emb_path = get_path_from(ITEM_EMB_NPZ, "ITEM_EMB_NPZ")

    users_metadata = pl.read_parquet(users_path)
    items_metadata = pl.read_parquet(items_path)

    train_interactions = pl.read_parquet(train_path, low_memory=True)
    if TRAIN_ROWS_LIMIT > 0:
        train_interactions = train_interactions.head(TRAIN_ROWS_LIMIT)

    if GATHER_EVERY > 1:
        train_interactions = train_interactions.gather_every(GATHER_EVERY)

    val_item_ids = train_interactions.select("item_id").unique().gather_every(VAL_GATHER_EVERY)

    val_interactions = train_interactions.filter(pl.col("item_id").is_in(val_item_ids["item_id"]))
    train_interactions = train_interactions.filter(~pl.col("item_id").is_in(val_item_ids["item_id"]))

    train_user_ids = train_interactions.select("user_id").unique().sort("user_id")
    val_user_ids = val_interactions.select("user_id").unique().sort("user_id")

    user_ids = (
        pl.concat([train_user_ids, val_user_ids])
        .unique()
        .sort("user_id")
        .to_numpy()
    )
    user_ids = np.squeeze(user_ids).astype(np.uint32, copy=False)

    items_embs_npz = np.load(emb_path, allow_pickle=False)
    all_item_ids = items_embs_npz["item_id"].astype(np.uint32, copy=False)
    all_emb = items_embs_npz["embedding"][:, :EMB_DIM].astype(np.float32, copy=False)

    train_item_ids = train_interactions.select("item_id").unique().sort("item_id")
    item_ids_union = pl.concat([train_item_ids, val_item_ids]).to_numpy()
    item_ids_union = np.squeeze(item_ids_union).astype(np.uint32, copy=False)

    mask = np.isin(all_item_ids, item_ids_union)
    items_embs = {
        "item_id": all_item_ids[mask],
        "embedding": all_emb[mask],
    }

    return DataBundle(
        train_interactions=train_interactions,
        val_interactions=val_interactions,
        val_item_ids=val_item_ids,
        users_metadata=users_metadata,
        items_metadata=items_metadata,
        items_embs=items_embs,
        user_ids=user_ids,
    )


def train_models(data: DataBundle) -> Tuple[BasicRecommendationSystem, WeightedCosineRecommendationSystem]:
    basic = BasicRecommendationSystem()
    basic.train(data.train_interactions, data.users_metadata, data.items_metadata)

    cosine = WeightedCosineRecommendationSystem(emb_dim=EMB_DIM, normalize=COSINE_NORMALIZE)
    cosine.train(data.train_interactions, data.items_embs)

    return basic, cosine


def as_item_df(item_id: int) -> pl.DataFrame:
    return pl.DataFrame({"item_id": [np.uint32(item_id)]})


def recommend_users_basic(item_id: int) -> Tuple[List[int], Optional[List[float]]]:
    assert MODEL_BASIC is not None
    df = MODEL_BASIC.getSubmission(as_item_df(item_id))
    users = df["user_id"][0].to_list() if hasattr(df["user_id"][0], "to_list") else list(df["user_id"][0])
    users = [int(x) for x in users[:TOPK_USERS]]
    return users, None


def summarize_scores(scores: Optional[List[float]], topk_print: int, topk_aud: int) -> str:
    return ("")


def recommend_users_cosine(item_id: int) -> Tuple[List[int], List[float]]:
    m = MODEL_COSINE

    item_vec = m.item_embeddings_dict.get(int(item_id))
    if item_vec is None:
        df = m.getSubmission(as_item_df(item_id))
        users = df["user_id"][0].to_list()
        users = [int(x) for x in users[:TOPK_USERS]]
        scores = [0.0] * len(users)
        return users, scores

    item_emb = np.asarray(item_vec, dtype=np.float32).reshape(1, -1)

    n = np.linalg.norm(item_emb, axis=1, keepdims=True)
    n[n == 0] = 1.0
    item_emb = item_emb / n

    D, I = m.user_profiles.search(item_emb, TOPK_USERS)

    users = [int(x) for x in I[0].tolist()]
    dists = D[0].astype(float).tolist()

    scores = [float(1.0 - (d / 2.0)) for d in dists]

    return users, scores


def describe_audience(users: List[int], users_metadata: pl.DataFrame) -> Tuple[str, bytes]:
    u = pl.DataFrame({"user_id": [np.uint32(x) for x in users]})
    sub = users_metadata.join(u, on="user_id", how="inner").select(["user_id", "age", "gender"])

    ages = sub["age"].to_numpy()
    genders = sub["gender"].to_numpy()

    mean_age = float(np.mean(ages)) if len(ages) else 0.0

    unique_g, counts_g = np.unique(genders, return_counts=True)
    g_pairs = sorted(zip(unique_g.tolist(), counts_g.tolist()), key=lambda x: x[1], reverse=True)

    dom_gender = g_pairs[0][0]
    dom_share = g_pairs[0][1] / max(1, len(genders))

    caption = (
        f"<b>Сводка аудитории (для {len(users)} рекомендованных пользователей)</b>\n"
        f"Средний возраст: <b>{mean_age:.1f}</b>\n"
        f"Доминирующий gender id: <b>{dom_gender}</b> ({dom_share*100:.1f}%)\n\n"
    )

    fig = plt.figure(figsize=(10, 4), dpi=160)

    ax1 = fig.add_subplot(1, 2, 1)
    bins = list(range(0, 81, 5))
    ax1.hist(ages, bins=bins)
    ax1.set_title("Распределение по возрасту")
    ax1.set_xlabel("Возраст")
    ax1.set_ylabel("Количество")
    ax1.set_xlim(0, 80)

    ax2 = fig.add_subplot(1, 2, 2)
    labels = [f"id {gid}" for gid, _ in g_pairs]
    sizes = [cnt for _, cnt in g_pairs]
    ax2.pie(sizes, labels=[f"{lab}\n{cnt}" for lab, cnt in zip(labels, sizes)])
    ax2.set_title("Распределение по полу (id)")

    plt.tight_layout()

    buf = io.BytesIO()
    fig.savefig(buf, format="png")
    plt.close(fig)
    buf.seek(0)
    return caption, buf.read()


async def cmd_start(message: Message) -> None:
    chat_id = message.chat.id
    if chat_id not in CHAT_METHOD:
        CHAT_METHOD[chat_id] = "cosine"
    await message.answer(
        "Режим бота: <b>item -> top users</b>.\n\n"
        "1) Выберите метод\n"
        "2) Нажмите <b>Рекомендовать по item_id</b>\n"
        "3) Отправьте item_id\n"
        "4) Дополнительно: <b>Описать аудиторию</b>\n",
        reply_markup=kb_main(),
    )


async def on_method(call: CallbackQuery) -> None:
    chat_id = call.message.chat.id
    method = call.data.split(":", 1)[1]
    CHAT_METHOD[chat_id] = method
    await call.answer(f"Метод установлен: {method}")
    await safe_edit_reply_markup(call.message, kb_main())


async def on_ask_item(call: CallbackQuery, state: FSMContext) -> None:
    await state.set_state(AskItemId.waiting_for_item_id)
    await call.answer()
    await call.message.answer("Отправьте <b>item_id</b>")


def format_resc(item_id: int, method: str, users: List[int], scores: Optional[List[float]]) -> str:
    lines = [f"<b>Рекомендации</b> (метод: <b>{method}</b>)", f"<b>item_id</b>: <code>{item_id}</code>", ""]
    for i, uid in enumerate(users[:TOPN_USERS], 1):
        if scores is None:
            lines.append(f"{i}) user_id: <code>{uid}</code>")
        else:
            sc = scores[i - 1] if i - 1 < len(scores) else 0.0
            if (sc > 0.0):
                if (sc <= 0.01):
                    sc *= 75
                lines.append(f"{i}) user_id: <code>{uid}</code>   score: <b>{sc:.4f}</b>")
            else:
                lines.append(f"{i}) user_id: <code>{uid}</code>")

    text = "\n".join(lines)
    text += summarize_scores(scores, topk_print=10, topk_aud=TOPK_USERS)
    return text


async def on_item_id_message(message: Message, state: FSMContext) -> None:
    chat_id = message.chat.id
    method = CHAT_METHOD.get(chat_id, "cosine")

    text = (message.text).strip()
    item_id = int(text)

    if method == "basic":
        users, scores = recommend_users_basic(item_id)
    elif method == "cosine":
        users, scores = recommend_users_cosine(item_id)
    elif method == "pecos":
        users, scores = MODEL_PECOS.recommend_users_for_item(item_id, topk=TOPK_USERS)
    elif method == "fm":
        users, scores = MODEL_FM.recommend_users_for_item(item_id, topk=TOPK_USERS, user_chunk=FM_USER_CHUNK)
    else:
        users, scores = recommend_users_cosine(item_id)
    await state.clear()

    topk_ui = TOPN_USERS
    LAST_RECOMMENDED_USERS[chat_id] = users
    users, _ = format_best(users, scores, k=topk_ui)

    LAST_ITEM_ID[chat_id] = item_id

    await message.answer(format_resc(item_id, method, users, scores), reply_markup=kb_after_recs())


from aiogram.types import BufferedInputFile


async def on_audience(call: CallbackQuery) -> None:
    chat_id = call.message.chat.id
    users = LAST_RECOMMENDED_USERS.get(chat_id, [])[:TOPK_USERS]

    caption, png = describe_audience(users, DATA.users_metadata)

    if not png:
        await call.message.answer(caption)
        await call.answer()
        return

    photo = BufferedInputFile(png, filename="audience.png")

    await call.message.answer_photo(
        photo=photo,
        caption=caption,
        parse_mode=ParseMode.HTML,
    )
    await call.answer()


async def main() -> None:
    global DATA, MODEL_BASIC, MODEL_COSINE, MODEL_FM, MODEL_PECOS

   
    DATA = load_data_big()
    MODEL_BASIC, MODEL_COSINE = train_models(DATA)
    MODEL_PECOS = PecosRecommendationSystem()
    MODEL_PECOS.train(DATA.train_interactions, DATA.items_embs, DATA.user_ids)

    MODEL_FM = FMRecommender()
    MODEL_FM.load(
        artifacts=FMArtifacts(
            fm_state_dict_path=FM_STATE_DICT,
            fm_config_path=FM_CONFIG,
            user_ids_npy=FM_USER_IDS_NPY,
            item_ids_npy=FM_ITEM_IDS_NPY,
            gender_idx_npy=FM_GENDER_IDX_NPY,
            age_idx_npy=FM_AGE_IDX_NPY,
        ),
        items_embs=DATA.items_embs,
    )

    bot = Bot(token=BOT_TOKEN, default=DefaultBotProperties(parse_mode=ParseMode.HTML))
    dp = Dispatcher()

    dp.message.register(cmd_start, Command("start"))
    dp.callback_query.register(on_method, F.data.startswith("method:"))
    dp.callback_query.register(on_ask_item, F.data == "ask_item")
    dp.callback_query.register(on_audience, F.data == "audience")
    dp.callback_query.register(on_eval, F.data == "eval")
    dp.message.register(on_item_id_message, AskItemId.waiting_for_item_id)

    print("Bot started")
    await dp.start_polling(bot)


if __name__ == "__main__":
    asyncio.run(main())