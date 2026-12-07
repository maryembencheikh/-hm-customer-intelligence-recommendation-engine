"""Chaining of the recovered steps for a set of customers.

``customers`` is a relation with a ``customer_id`` column (one row per
customer).  It can hold one customer (on-demand API call), a demo cohort, or
every customer (batch).  The SQL is the same in all cases.
"""

from __future__ import annotations

from dataclasses import dataclass

import duckdb

from hm_reco.candidates.fusion import fusion_v2_sql
from hm_reco.candidates.itemcf import itemcf_candidates_sql, itemcf_seeds_sql
from hm_reco.candidates.popularity import popularity_candidates_sql
from hm_reco.candidates.repurchase import repurchase_candidates_sql
from hm_reco.candidates.spc import spc_candidates_sql, spc_seeds_sql
from hm_reco.features.build import features_sql, model_input_sql


@dataclass(frozen=True)
class Relations:
    """Names of the base relations available in the DuckDB connection."""

    transactions: str = "transactions"
    history: str = "history"
    article_catalog: str = "article_catalog"
    popular_articles: str = "popular_articles"
    itemcf_neighbors: str = "itemcf_neighbors"
    article_features: str | None = None


def generate_candidates(
    con: duckdb.DuckDBPyConnection,
    customers: str,
    cutoff: str,
    rel: Relations = Relations(),
    prefix: str = "cand",
) -> str:
    """Create temp tables ``{prefix}_popularity|itemcf|repurchase|spc|fused``.

    Returns the name of the fused table (fusion V2 schema).
    """
    t = {name: f"{prefix}_{name}" for name in ("popularity", "repurchase", "spc_seeds", "spc",
                                                "itemcf_seeds", "itemcf", "fused")}

    def create(table: str, query: str) -> None:
        con.execute(f"CREATE OR REPLACE TEMP TABLE {table} AS {query}")

    create(t["popularity"], popularity_candidates_sql(customers, rel.popular_articles, rel.history))
    create(t["repurchase"], repurchase_candidates_sql(customers, rel.history))
    create(t["spc_seeds"], spc_seeds_sql(customers, rel.history, rel.article_catalog))
    create(t["spc"], spc_candidates_sql(t["spc_seeds"], rel.history, rel.article_catalog))
    create(t["itemcf_seeds"], itemcf_seeds_sql(customers, rel.history, cutoff))
    create(t["itemcf"], itemcf_candidates_sql(t["itemcf_seeds"], rel.itemcf_neighbors, rel.history))
    create(
        t["fused"],
        fusion_v2_sql(
            popularity=t["popularity"],
            itemcf=t["itemcf"],
            repurchase=t["repurchase"],
            spc=t["spc"],
        ),
    )
    return t["fused"]


def build_features(
    con: duckdb.DuckDBPyConnection,
    candidates: str,
    cutoff: str,
    rel: Relations = Relations(),
    output: str = "cand_features",
) -> str:
    con.execute(
        f"CREATE OR REPLACE TEMP TABLE {output} AS "
        + features_sql(candidates, rel.transactions, cutoff, rel.article_features)
    )
    return output


def fetch_model_input(con: duckdb.DuckDBPyConnection, features: str):
    """DataFrame with customer_id, article_id and the 17 FLOAT features (NaN kept)."""
    return con.execute(model_input_sql(features)).df()
