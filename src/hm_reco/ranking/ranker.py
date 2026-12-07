"""Loading and scoring with the validated LightGBM LambdaRank model.

The model is never retrained here.  ``Ranker.load`` refuses a model whose
metadata does not match the contract recovered from 05_model_training
(17 features in a fixed order, best iteration 146).
"""

from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import lightgbm as lgb
import numpy as np
import pandas as pd

from hm_reco.config import FEATURE_COLS, MODEL_BEST_ITERATION, N_RECOMMENDATIONS


class ModelContractError(RuntimeError):
    """The model or its metadata does not match the validated contract."""


def check_model_contract(
    metadata: dict[str, Any],
    booster: lgb.Booster,
    *,
    expected_features: tuple[str, ...] = FEATURE_COLS,
    expected_best_iteration: int | None = MODEL_BEST_ITERATION,
) -> None:
    """Raise :class:`ModelContractError` listing every mismatch found."""
    problems: list[str] = []

    meta_features = tuple(metadata.get("feature_cols", ()))
    if meta_features != expected_features:
        problems.append(
            f"metadata feature_cols {list(meta_features)} != expected {list(expected_features)}"
        )

    model_features = tuple(booster.feature_name())
    if model_features != expected_features:
        problems.append(
            f"model feature_name() {list(model_features)} != expected {list(expected_features)}"
        )

    if expected_best_iteration is not None:
        if metadata.get("best_iteration") != expected_best_iteration:
            problems.append(
                f"metadata best_iteration {metadata.get('best_iteration')} != {expected_best_iteration}"
            )
        # The notebook saved the model with num_iteration=best_iteration,
        # so the file holds exactly that many trees.
        if booster.num_trees() != expected_best_iteration:
            problems.append(f"model has {booster.num_trees()} trees, expected {expected_best_iteration}")

    if problems:
        raise ModelContractError("; ".join(problems))


@dataclass
class Ranker:
    booster: lgb.Booster
    metadata: dict[str, Any]

    @classmethod
    def load(
        cls,
        model_path: Path,
        metadata_path: Path,
        *,
        expected_best_iteration: int | None = MODEL_BEST_ITERATION,
    ) -> "Ranker":
        missing = [str(p) for p in (model_path, metadata_path) if not Path(p).exists()]
        if missing:
            raise FileNotFoundError(
                "Model files not found (copy them from Google Drive "
                "H&M-Customer-Intelligence/models/): " + ", ".join(missing)
            )
        with open(metadata_path, encoding="utf-8") as f:
            metadata = json.load(f)
        booster = lgb.Booster(model_file=str(model_path))
        check_model_contract(metadata, booster, expected_best_iteration=expected_best_iteration)
        return cls(booster=booster, metadata=metadata)

    def predict(self, features: pd.DataFrame) -> np.ndarray:
        """Score rows; ``features`` must contain the 17 columns (any extra columns are ignored)."""
        missing = [c for c in FEATURE_COLS if c not in features.columns]
        if missing:
            raise KeyError(f"Missing feature columns: {missing}")
        matrix = features.loc[:, list(FEATURE_COLS)].astype("float32").to_numpy(dtype=np.float32)
        return self.booster.predict(matrix)


def top_k(scored: pd.DataFrame, k: int = N_RECOMMENDATIONS) -> pd.DataFrame:
    """Best ``k`` rows per customer: score descending, then candidate_rank ascending.

    Same ordering as the evaluation in 05_model_training, cell 22
    (stable mergesort on customer_id, score desc, candidate_rank asc).
    """
    ranked = scored.sort_values(
        ["customer_id", "score", "candidate_rank"],
        ascending=[True, False, True],
        kind="mergesort",
    )
    out = ranked.groupby("customer_id", sort=False).head(k).copy()
    out["rank"] = out.groupby("customer_id", sort=False).cumcount() + 1
    return out.reset_index(drop=True)
