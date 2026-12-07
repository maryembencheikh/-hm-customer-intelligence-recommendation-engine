"""On-demand recommendation engine: customer_id -> 12 ranked articles.

Pipeline (all steps recovered from the notebooks):
candidates (popularity, item-CF, repurchase, SPC) -> fusion V2 (<= 100)
-> 17 features -> LightGBM LambdaRank -> top 12.

A DuckDB connection is not safe to share between threads.  A future API
should give each worker its own engine (or its own ``con.cursor()``).
"""

from __future__ import annotations

import json
from collections.abc import Iterable
from pathlib import Path
from typing import Any

import duckdb
import pandas as pd

from hm_reco.config import N_RECOMMENDATIONS, PRODUCTION_CUTOFF, ProjectPaths
from hm_reco.data.sources import register_parquet_views
from hm_reco.explain import explain
from hm_reco.features.build import article_features_sql
from hm_reco.pipeline import Relations, build_features, fetch_model_input, generate_candidates
from hm_reco.ranking.ranker import Ranker, top_k

MANIFEST_FILENAME = "manifest.json"


class RecommendationEngine:
    def __init__(
        self,
        con: duckdb.DuckDBPyConnection,
        ranker: Ranker,
        cutoff: str = PRODUCTION_CUTOFF,
        relations: Relations = Relations(),
        precompute_article_features: bool = True,
    ) -> None:
        self.con = con
        self.ranker = ranker
        self.cutoff = cutoff
        if precompute_article_features and relations.article_features is None:
            # Article features do not depend on the customer: compute once.
            con.execute(
                "CREATE OR REPLACE TEMP TABLE engine_article_features AS "
                + article_features_sql(relations.transactions, cutoff)
            )
            relations = Relations(**{**relations.__dict__, "article_features": "engine_article_features"})
        self.relations = relations

    @classmethod
    def from_artifacts(
        cls,
        artifacts_dir: Path | None = None,
        model_path: Path | None = None,
        metadata_path: Path | None = None,
        cutoff: str = PRODUCTION_CUTOFF,
    ) -> "RecommendationEngine":
        paths = ProjectPaths.from_env()
        artifacts_dir = artifacts_dir or paths.production_dir
        manifest_path = artifacts_dir / MANIFEST_FILENAME
        if manifest_path.exists():
            manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
            if manifest.get("cutoff") != cutoff:
                raise ValueError(
                    f"Artifacts in {artifacts_dir} were built for cutoff {manifest.get('cutoff')}, "
                    f"engine expects {cutoff}"
                )
        con = duckdb.connect()
        register_parquet_views(con, artifacts_dir)
        ranker = Ranker.load(model_path or paths.model_path, metadata_path or paths.metadata_path)
        return cls(con, ranker, cutoff)

    def score_customers(self, customer_ids: Iterable[str]) -> pd.DataFrame:
        """Every fused candidate of the customers with its model score."""
        ids = pd.DataFrame({"customer_id": pd.Series(list(dict.fromkeys(customer_ids)), dtype="string")})
        self.con.register("_request_df", ids)
        self.con.execute(
            "CREATE OR REPLACE TEMP TABLE request_customers AS "
            "SELECT DISTINCT CAST(customer_id AS VARCHAR) AS customer_id FROM _request_df"
        )
        self.con.unregister("_request_df")

        fused = generate_candidates(self.con, "request_customers", self.cutoff, self.relations)
        features = build_features(self.con, fused, self.cutoff, self.relations)
        data = fetch_model_input(self.con, features)
        data["score"] = self.ranker.predict(data) if len(data) else []
        return data

    def recommend_many(self, customer_ids: Iterable[str], k: int = N_RECOMMENDATIONS) -> pd.DataFrame:
        scored = self.score_customers(customer_ids)
        return top_k(scored, k)

    def recommend(self, customer_id: str, k: int = N_RECOMMENDATIONS) -> list[dict[str, Any]]:
        top = self.recommend_many([customer_id], k)
        results = []
        for row in top.to_dict("records"):
            results.append(
                {
                    "rank": int(row["rank"]),
                    "article_id": row["article_id"],
                    "score": float(row["score"]),
                    **explain(row),
                }
            )
        return results
