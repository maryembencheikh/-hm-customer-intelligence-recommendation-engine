"""Behaviour of the four candidate sources on hand-built data."""

from __future__ import annotations

import math

import pytest

from conftest import HIST_TYPES, TX_TYPES, customers, load
from hm_reco.candidates.itemcf import build_itemcf_neighbors, itemcf_candidates_sql, itemcf_seeds_sql
from hm_reco.candidates.popularity import popular_articles_sql, popularity_candidates_sql
from hm_reco.candidates.repurchase import repurchase_candidates_sql
from hm_reco.candidates.spc import spc_candidates_sql, spc_seeds_sql

CUTOFF = "2020-09-22"


def rows(con, sql):
    return con.execute(sql).fetchall()


# --------------------------------------------------------------- popularity
def test_popular_articles_window_ties_and_limit(con):
    tx = (
        # inside the window [09-16, 09-22]
        [{"t_dat": "2020-09-16", "customer_id": "x", "article_id": "B"}] * 3
        + [{"t_dat": "2020-09-22", "customer_id": "x", "article_id": "A"}] * 3   # tie with B -> A first
        + [{"t_dat": "2020-09-20", "customer_id": "x", "article_id": "C"}] * 5
        + [{"t_dat": "2020-09-18", "customer_id": "x", "article_id": "D"}] * 1
        # outside the window
        + [{"t_dat": "2020-09-15", "customer_id": "x", "article_id": "E"}] * 50  # cutoff - 7
        + [{"t_dat": "2020-09-23", "customer_id": "x", "article_id": "F"}] * 50  # after cutoff
    )
    load(con, "transactions", tx, TX_TYPES)
    got = rows(con, popular_articles_sql("transactions", CUTOFF, top_k=3))
    assert got == [("C", 5, 1), ("A", 3, 2), ("B", 3, 3)]


def test_popularity_excludes_bought_and_keeps_global_rank(con):
    load(con, "popular_articles", [
        {"article_id": "A", "purchase_count": 9, "candidate_rank": 1},
        {"article_id": "B", "purchase_count": 7, "candidate_rank": 2},
        {"article_id": "C", "purchase_count": 5, "candidate_rank": 3},
    ], {"article_id": "VARCHAR", "purchase_count": "BIGINT", "candidate_rank": "BIGINT"})
    load(con, "history", [
        {"customer_id": "c1", "article_id": "B", "last_purchase_date": "2019-01-01"},
    ], HIST_TYPES)
    customers(con, ["c1", "c2"])
    got = rows(con, popularity_candidates_sql("customers", "popular_articles", "history")
               + " ORDER BY customer_id, candidate_rank")
    assert got == [
        ("c1", "A", "popularity", 1, 9),
        ("c1", "C", "popularity", 3, 5),  # rank 3 kept: gap after excluding B
        ("c2", "A", "popularity", 1, 9),
        ("c2", "B", "popularity", 2, 7),
        ("c2", "C", "popularity", 3, 5),
    ]


# --------------------------------------------------------------- repurchase
def test_repurchase_recency_order_tiebreak_and_cap(con):
    load(con, "history", [
        {"customer_id": "c1", "article_id": "Z", "last_purchase_date": "2020-09-01"},
        {"customer_id": "c1", "article_id": "B", "last_purchase_date": "2020-09-10"},
        {"customer_id": "c1", "article_id": "A", "last_purchase_date": "2020-09-10"},
        {"customer_id": "c2", "article_id": "Q", "last_purchase_date": "2020-01-01"},
        {"customer_id": "other", "article_id": "A", "last_purchase_date": "2020-09-20"},
    ], HIST_TYPES)
    customers(con, ["c1", "c2"])
    got = rows(con, repurchase_candidates_sql("customers", "history", top_k=2)
               + " ORDER BY customer_id, candidate_rank")
    assert [(r[0], r[1], r[3]) for r in got] == [("c1", "A", 1), ("c1", "B", 2), ("c2", "Q", 1)]
    assert all(r[2] == "repurchase" for r in got)


# --------------------------------------------------------------- SPC
def test_spc_unseen_variants_ranked_by_seed_recency(con):
    load(con, "article_catalog", [
        {"article_id": "P1a", "product_code": "P1"},
        {"article_id": "P1b", "product_code": "P1"},
        {"article_id": "P1c", "product_code": "P1"},
        {"article_id": "P2a", "product_code": "P2"},
        {"article_id": "P2b", "product_code": "P2"},
        {"article_id": "P3a", "product_code": "P3"},
    ], {"article_id": "VARCHAR", "product_code": "VARCHAR"})
    load(con, "history", [
        {"customer_id": "c1", "article_id": "P1a", "last_purchase_date": "2020-01-01"},
        {"customer_id": "c1", "article_id": "P1b", "last_purchase_date": "2020-02-01"},
        {"customer_id": "c1", "article_id": "P2a", "last_purchase_date": "2020-05-01"},
        {"customer_id": "c2", "article_id": "P3a", "last_purchase_date": "2020-05-01"},
    ], HIST_TYPES)
    customers(con, ["c1", "c2"])
    con.execute("CREATE TABLE seeds AS " + spc_seeds_sql("customers", "history", "article_catalog"))
    seeds = rows(con, "SELECT customer_id, product_code, seed_last_purchase::VARCHAR FROM seeds ORDER BY 1, 2")
    assert seeds == [("c1", "P1", "2020-02-01"), ("c1", "P2", "2020-05-01"), ("c2", "P3", "2020-05-01")]

    got = rows(con, spc_candidates_sql("seeds", "history", "article_catalog")
               + " ORDER BY customer_id, candidate_rank")
    # P2b (seed 05-01) before P1c (seed 02-01); bought variants excluded; c2 has no other variant.
    assert [(r[0], r[1], r[3]) for r in got] == [("c1", "P2b", 1), ("c1", "P1c", 2)]

    capped = rows(con, spc_candidates_sql("seeds", "history", "article_catalog", top_k=1))
    assert [(r[0], r[1]) for r in capped] == [("c1", "P2b")]


# --------------------------------------------------------------- Item-CF
def _itemcf_history(con):
    # Cohort u1..u4, cutoff 2020-09-22, lookback 180 days -> from 2020-03-26.
    recent, old = "2020-09-01", "2020-01-01"
    data = [
        ("u1", "A", recent), ("u1", "B", recent), ("u1", "C", recent),
        ("u2", "A", recent), ("u2", "B", recent),
        ("u3", "A", recent), ("u3", "B", recent), ("u3", "C", recent),
        ("u4", "C", recent), ("u4", "D", old),  # D outside the lookback
        ("target", "A", "2020-09-20"), ("target", "X", "2020-01-01"),
    ]
    load(con, "history", [
        {"customer_id": c, "article_id": a, "last_purchase_date": d} for c, a, d in data
    ], HIST_TYPES)
    customers(con, ["u1", "u2", "u3", "u4"], name="cohort")


def test_itemcf_neighbors_similarity_and_threshold(con):
    _itemcf_history(con)
    build_itemcf_neighbors(con, history="history", cohort="cohort", cutoff=CUTOFF,
                           output="nb", min_cooccurrence=2)
    got = {(s, c): sim for s, c, sim in rows(con, "SELECT * FROM nb")}
    # freq: A=3, B=3, C=3 (D outside lookback). co(A,B)=3, co(A,C)=2, co(B,C)=2.
    assert got.keys() == {("A", "B"), ("B", "A"), ("A", "C"), ("C", "A"), ("B", "C"), ("C", "B")}
    assert got[("A", "B")] == pytest.approx(3 / math.sqrt(3 * 3))
    assert got[("A", "C")] == pytest.approx(2 / math.sqrt(3 * 3))

    build_itemcf_neighbors(con, history="history", cohort="cohort", cutoff=CUTOFF,
                           output="nb3", min_cooccurrence=3)
    assert {(s, c) for s, c, _ in rows(con, "SELECT * FROM nb3")} == {("A", "B"), ("B", "A")}


def test_itemcf_neighbors_independent_of_batch_size(con):
    _itemcf_history(con)
    build_itemcf_neighbors(con, history="history", cohort="cohort", cutoff=CUTOFF,
                           output="nb_big", min_cooccurrence=1, batch_size=500)
    build_itemcf_neighbors(con, history="history", cohort="cohort", cutoff=CUTOFF,
                           output="nb_one", min_cooccurrence=1, batch_size=1)
    q = "SELECT seed_article, candidate_article, round(similarity, 12) FROM {} ORDER BY 1, 2"
    assert rows(con, q.format("nb_big")) == rows(con, q.format("nb_one"))


def test_itemcf_neighbors_cap_with_deterministic_ties(con):
    _itemcf_history(con)
    build_itemcf_neighbors(con, history="history", cohort="cohort", cutoff=CUTOFF,
                           output="nb", min_cooccurrence=1, max_neighbors=1)
    got = dict(rows(con, "SELECT seed_article, candidate_article FROM nb"))
    # C: sim(C,A) = sim(C,B) = 2/3 -> tie broken by candidate_article -> A.
    assert got["C"] == "A"
    assert got["A"] == "B"


def test_itemcf_seeds_and_scoring(con):
    _itemcf_history(con)
    load(con, "nb", [
        {"seed_article": "A", "candidate_article": "B", "similarity": 0.9},
        {"seed_article": "A", "candidate_article": "C", "similarity": 0.4},
        {"seed_article": "A", "candidate_article": "X", "similarity": 0.8},  # already bought
        {"seed_article": "X", "candidate_article": "C", "similarity": 0.5},  # X is not a seed (too old)
    ], {"seed_article": "VARCHAR", "candidate_article": "VARCHAR", "similarity": "DOUBLE"})
    customers(con, ["target"])
    con.execute("CREATE TABLE seeds AS " + itemcf_seeds_sql("customers", "history", CUTOFF))
    assert rows(con, "SELECT customer_id, seed_article, seed_rank FROM seeds") == [("target", "A", 1)]

    got = rows(con, itemcf_candidates_sql("seeds", "nb", "history") + " ORDER BY rank")
    assert [(r[1], r[3]) for r in got] == [("B", 1), ("C", 2)]
    assert got[0][2] == pytest.approx(0.9)


def test_itemcf_seed_rank_decay(con):
    load(con, "history", [
        {"customer_id": "t", "article_id": "S1", "last_purchase_date": "2020-09-20"},
        {"customer_id": "t", "article_id": "S2", "last_purchase_date": "2020-09-10"},
    ], HIST_TYPES)
    load(con, "nb", [
        {"seed_article": "S1", "candidate_article": "K", "similarity": 0.5},
        {"seed_article": "S2", "candidate_article": "K", "similarity": 0.5},
    ], {"seed_article": "VARCHAR", "candidate_article": "VARCHAR", "similarity": "DOUBLE"})
    customers(con, ["t"])
    con.execute("CREATE TABLE seeds AS " + itemcf_seeds_sql("customers", "history", CUTOFF))
    (score,) = con.execute(
        "SELECT score FROM (" + itemcf_candidates_sql("seeds", "nb", "history") + ")"
    ).fetchone()
    assert score == pytest.approx(0.5 / 1.0 + 0.5 / 1.15)
