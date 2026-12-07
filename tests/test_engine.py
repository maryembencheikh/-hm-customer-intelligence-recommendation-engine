"""End-to-end engine run on synthetic production relations with a toy model."""

from __future__ import annotations

import duckdb
import pandas as pd
import pytest

from conftest import HIST_TYPES, TX_TYPES, load
from hm_reco.candidates.itemcf import build_itemcf_neighbors
from hm_reco.candidates.popularity import popular_articles_sql
from hm_reco.data.sources import history_sql
from hm_reco.engine import RecommendationEngine
from hm_reco.explain import explain
from hm_reco.ranking.ranker import Ranker
from test_ranking import metadata, toy_booster

CUTOFF = "2020-09-22"


@pytest.fixture
def engine():
    con = duckdb.connect()
    tx = []
    # 20 articles popular in the last week, with decreasing volume.
    for i in range(20):
        tx += [{"t_dat": "2020-09-20", "customer_id": f"buyer{j}", "article_id": f"P{i:02d}"}
               for j in range(20 - i)]
    # Customers with co-purchases for item-CF and variants for SPC.
    for c in ("u1", "u2", "u3", "c1"):
        tx += [{"t_dat": "2020-09-01", "customer_id": c, "article_id": "A1"},
               {"t_dat": "2020-09-02", "customer_id": c, "article_id": "B1"}]
    tx += [{"t_dat": "2020-09-05", "customer_id": "u1", "article_id": "K1"},
           {"t_dat": "2020-09-05", "customer_id": "u2", "article_id": "K1"},
           {"t_dat": "2020-09-05", "customer_id": "u3", "article_id": "K1"},
           {"t_dat": "2020-09-15", "customer_id": "c1", "article_id": "P00"}]
    load(con, "transactions", tx, TX_TYPES)
    con.execute("CREATE TABLE history AS " + history_sql("transactions", CUTOFF))
    catalog = [{"article_id": f"P{i:02d}", "product_code": f"PC{i:02d}"} for i in range(20)]
    catalog += [{"article_id": "A1", "product_code": "A"}, {"article_id": "A2", "product_code": "A"},
                {"article_id": "B1", "product_code": "B"}, {"article_id": "K1", "product_code": "K"}]
    load(con, "article_catalog", catalog, {"article_id": "VARCHAR", "product_code": "VARCHAR"})
    con.execute("CREATE TABLE popular_articles AS " + popular_articles_sql("transactions", CUTOFF))
    load(con, "cohort", [{"customer_id": c} for c in ("u1", "u2", "u3", "c1")], {"customer_id": "VARCHAR"})
    build_itemcf_neighbors(con, history="history", cohort="cohort", cutoff=CUTOFF,
                           output="itemcf_neighbors")
    ranker = Ranker(booster=toy_booster(5), metadata=metadata(5))
    return RecommendationEngine(con, ranker, CUTOFF)


def test_recommend_returns_twelve_unique_ranked_articles(engine):
    recs = engine.recommend("c1")
    assert len(recs) == 12
    assert [r["rank"] for r in recs] == list(range(1, 13))
    ids = [r["article_id"] for r in recs]
    assert len(set(ids)) == 12
    scores = [r["score"] for r in recs]
    assert scores == sorted(scores, reverse=True)
    assert all(r["reasons"] for r in recs)


def test_candidates_cover_all_sources_for_active_customer(engine):
    scored = engine.score_customers(["c1"]).set_index("article_id")
    assert scored.loc["K1", "from_itemcf"] == 1      # co-bought by u1..u3 with A1, B1
    assert scored.loc["A2", "from_spc"] == 1         # variant of product A
    assert scored.loc["A1", "from_repurchase"] == 1
    assert "P00" not in scored.index or scored.loc["P00", "from_popularity"] == 0  # bought -> excluded
    assert scored.loc["P00", "from_repurchase"] == 1
    assert len(scored) <= 100 and scored.index.is_unique


def test_unknown_customer_gets_popularity_only(engine):
    scored = engine.score_customers(["never_seen"])
    assert len(scored) == 20
    assert (scored.from_popularity == 1).all()
    assert scored[["from_itemcf", "from_repurchase", "from_spc"]].sum().sum() == 0
    assert len(engine.recommend("never_seen")) == 12


def test_recommend_many_and_determinism(engine):
    first = engine.recommend_many(["c1", "never_seen", "c1"])
    second = engine.recommend_many(["c1", "never_seen"])
    assert first.groupby("customer_id").size().to_dict() == {"c1": 12, "never_seen": 12}
    pd.testing.assert_frame_equal(first.reset_index(drop=True), second.reset_index(drop=True))


def test_explain_maps_flags_to_reasons():
    out = explain({"from_popularity": 1, "from_itemcf": 0, "from_repurchase": 1.0, "from_spc": 0,
                   "primary_priority": 1.0})
    assert out["primary_source"] == "popularity"
    assert [r["code"] for r in out["reasons"]] == ["trending", "buy_again"]
