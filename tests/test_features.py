"""Feature values on hand-built transactions (windows inclusive, NULL kept)."""

from __future__ import annotations

import math

import pandas as pd

from conftest import TX_TYPES, load
from hm_reco.config import FEATURE_COLS
from hm_reco.features.build import article_features_sql, features_sql, model_input_sql

CUTOFF = "2020-09-22"
CAND_TYPES = {
    "customer_id": "VARCHAR", "article_id": "VARCHAR", "primary_priority": "INTEGER",
    "primary_rank": "BIGINT", "from_popularity": "INTEGER", "from_itemcf": "INTEGER",
    "from_repurchase": "INTEGER", "from_spc": "INTEGER", "candidate_rank": "BIGINT",
}


def _setup(con):
    tx = [
        ("2020-09-22", "c1", "A"),  # day 0
        ("2020-09-22", "c1", "A"),  # duplicate line counts twice
        ("2020-09-15", "c1", "B"),  # 7 days before: inside 7d window (inclusive)
        ("2020-08-23", "c1", "C"),  # 30 days before
        ("2020-08-22", "c2", "A"),  # 31 days before
        ("2020-06-24", "c2", "A"),  # 90 days before
        ("2020-06-23", "c1", "A"),  # 91 days: outside 90d, inside 365d
        ("2019-09-23", "c1", "B"),  # 365 days before
        ("2019-09-22", "c1", "C"),  # 366 days: outside every window
    ]
    load(con, "transactions", [{"t_dat": d, "customer_id": c, "article_id": a} for d, c, a in tx], TX_TYPES)
    cands = [
        ("c1", "A", 3, 1, 0, 0, 1, 0, 1),
        ("c1", "D", 1, 1, 1, 0, 0, 0, 2),  # never bought
        ("c3", "A", 1, 2, 1, 0, 0, 0, 1),  # customer without any purchase
    ]
    load(con, "cands", [dict(zip(CAND_TYPES, r)) for r in cands], CAND_TYPES)


def _features(con, **kw):
    df = con.execute(features_sql("cands", "transactions", CUTOFF, **kw)).df()
    return df.set_index(["customer_id", "article_id"])


def test_customer_and_article_windows(con):
    _setup(con)
    f = _features(con)
    c1a = f.loc[("c1", "A")]
    # c1 lines in 30d: A, A, B, C -> 4 ; in 90d same 4 (06-23 is day 91) ; unique 3
    assert (c1a.customer_purchases_30d, c1a.customer_purchases_90d, c1a.customer_unique_articles_90d) == (4, 4, 3)
    # Article A: 7d -> 2 lines ; 30d -> 2 ; 90d -> 2 + 08-22 + 06-24 = 4 ; unique customers 30d -> c1
    assert (c1a.article_purchases_7d, c1a.article_purchases_30d, c1a.article_purchases_90d,
            c1a.article_unique_customers_30d) == (2, 2, 4, 1)


def test_pair_features_and_null_days(con):
    _setup(con)
    f = _features(con)
    c1a = f.loc[("c1", "A")]
    assert c1a.pair_purchases_365d == 3  # two lines on 09-22 + 06-23
    assert c1a.pair_days_since_last_purchase == 0
    assert c1a.pair_previously_purchased == 1

    c1d = f.loc[("c1", "D")]
    assert c1d.pair_purchases_365d == 0 and c1d.pair_previously_purchased == 0
    assert pd.isna(c1d.pair_days_since_last_purchase)  # NULL, not 0
    assert c1d.article_purchases_90d == 0  # unknown article -> 0, not NULL

    c3a = f.loc[("c3", "A")]
    assert (c3a.customer_purchases_30d, c3a.customer_purchases_90d) == (0, 0)


def test_precomputed_article_features_give_same_result(con):
    _setup(con)
    con.execute("CREATE TABLE af AS " + article_features_sql("transactions", CUTOFF))
    inline = _features(con).sort_index()
    pre = _features(con, article_features="af").sort_index()
    assert inline.equals(pre)


def test_model_input_order_and_nan(con):
    _setup(con)
    con.execute("CREATE TABLE feats AS " + features_sql("cands", "transactions", CUTOFF))
    df = con.execute(model_input_sql("feats")).df()
    assert list(df.columns) == ["customer_id", "article_id", *FEATURE_COLS]
    assert all(str(df[c].dtype) == "float32" for c in FEATURE_COLS)
    never = df[(df.customer_id == "c1") & (df.article_id == "D")].iloc[0]
    assert math.isnan(never.pair_days_since_last_purchase)
