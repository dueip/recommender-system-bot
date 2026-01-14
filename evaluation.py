import polars as pl
import numpy as np

def ndcg_at_100(df: pl.DataFrame, rel_df: pl.DataFrame) -> float:
    """
    Вычисляет itemNDCG@100, используя rel_df с релевантными парами (item_id, user_id).
    
    Parameters
    ----------
    df : pl.DataFrame
        Столбцы:
          - item_id: идентификатор айтема
          - user_id: список (массив) из 100 user_id (предсказанный ранжированный список)
    rel_df : pl.DataFrame
        Столбцы:
          - item_id
          - user_id
        Каждая пара означает, что пользователь релевантен для этого айтема (rel_ui == 1)
    Returns
    -------
    float
        Средний NDCG@100 по всем айтемам
    """
    
    # Предварительно вычисленные значения для позиций 1..100
    positions = np.arange(1, 101)
    denom = np.log2(positions + 1)

    # Create a struct column from df2 for comparison
    rel_df_keys = rel_df.select(
        pl.struct(["user_id", "item_id"])
    ).to_series()
    
    # Распаковываем массив user_id в отдельные строки с индексами
    exploded = df.explode("user_id") \
        .with_row_index("index") \
        .with_columns((pl.col("index") % 100).alias("pos")) \
        .drop("index")
    
    # Добавляем флаг релевантности
    exploded = exploded.with_columns(
        pl.struct(["user_id", "item_id"])
        .is_in(rel_df_keys)
        .cast(pl.Int8)
        .alias("rel")
    )
    
    # Вычисляем DCG для каждого item_id
    dcg_df = exploded.with_columns(
        (pl.col("rel") / (pl.col("pos") + 2).log(2)).alias("dcg_contrib")
    ).group_by("item_id").agg(
        pl.col("dcg_contrib").sum().alias("dcg")
    )
    
    # Вычисляем IDCG для каждого item_id
    # Количество релевантных пользователей для каждого айтема (но не более 100)
    rel_counts = rel_df.group_by("item_id").agg(
        pl.col("user_id").count().alias("rel_count")
    ).with_columns(
        pl.min_horizontal(pl.col("rel_count"), 100).alias("top_k")
    )
    
    # IDCG = сумма 1/log2(i+1) для i=1..min(rel_count, 100)
    # Создаем lookup таблицу для сумм
    cumsum_ideal = np.cumsum(1.0 / denom)  # кумулятивная сумма для 1..k
    cumsum_ideal = np.concatenate(([0], cumsum_ideal))

    cumsum_ideal_df = pl.DataFrame({
    "top_k": range(len(cumsum_ideal)),
    "idcg": cumsum_ideal.tolist()
    })
    
    idcg_df = rel_counts.join(cumsum_ideal_df, on="top_k").select(["item_id", "idcg"])
    
    # Объединяем DCG и IDCG, вычисляем NDCG
    result = dcg_df.join(idcg_df, on="item_id", how="left").fill_null(0.0)
    
    # Вычисляем NDCG (защита от деления на 0)
    result = result.with_columns(
        (pl.col("dcg") / pl.when(pl.col("idcg") > 0).then(pl.col("idcg")).otherwise(1.0)).alias("ndcg")
    )
    
    return float(result["ndcg"].mean())


def get_valid_interactions(interactions: pl.DataFrame) -> pl.DataFrame:

    bool_cols = ["like", "share", "open_comments", "click_on_author", "bookmark"]

    # Build mask expression by OR-ing boolean columns together
    mask_expr = pl.col(bool_cols[0])
    for c in bool_cols[1:]:
        mask_expr = mask_expr | pl.col(c)
    
    filtered = interactions.filter(mask_expr)

    return filtered.select(("user_id", "item_id"))

def evaluate_submission(submission: pl.DataFrame,
                        val_interactions: pl.DataFrame) -> float:
    valid_interactions = get_valid_interactions(val_interactions)
    return ndcg_at_100(submission, valid_interactions)