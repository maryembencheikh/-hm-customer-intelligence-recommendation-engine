"""Custom MAP@12 used to validate the model (05_model_training, cell 22).

For every customer who bought something in the target week:
AP@12 = sum over the top 12 of precision@i * label_i, divided by
min(number of distinct articles actually bought, 12).  Customers with no
correctly ranked purchase count as 0.  MAP@12 is the mean over all buyers.

On the validation week this function gave 0.031453 for the LightGBM ranking.
"""

from __future__ import annotations

import pandas as pd


def map_at_k(
    data: pd.DataFrame,
    actual_counts: pd.Series,
    sort_columns: list[str],
    ascending: list[bool],
    k: int = 12,
) -> float:
    """
    data:          one row per (customer_id, article_id) candidate with a
                   ``label`` column (1 = bought in the target week).
    actual_counts: number of distinct articles bought per customer during the
                   target week, indexed by customer_id (every buyer).
    """
    ranked = data.sort_values(
        ["customer_id"] + sort_columns,
        ascending=[True] + ascending,
        kind="mergesort",
    )
    top = ranked.groupby("customer_id", sort=False).head(k).copy()
    top["rank"] = top.groupby("customer_id", sort=False).cumcount() + 1
    top["precision"] = top.groupby("customer_id")["label"].cumsum() / top["rank"]
    top["contribution"] = top["precision"] * top["label"]

    ap = top.groupby("customer_id")["contribution"].sum()
    ap = ap.reindex(actual_counts.index, fill_value=0)
    denominator = actual_counts.clip(upper=k)
    return float((ap / denominator).mean())
