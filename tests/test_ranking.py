"""Ranker contract checks, top-k ordering and the custom MAP@12."""

from __future__ import annotations

import json

import lightgbm as lgb
import numpy as np
import pandas as pd
import pytest

from hm_reco.config import FEATURE_COLS
from hm_reco.ranking.metrics import map_at_k
from hm_reco.ranking.ranker import ModelContractError, Ranker, check_model_contract, top_k


def toy_booster(n_rounds: int = 5, feature_names=FEATURE_COLS) -> lgb.Booster:
    """Small LambdaRank model on random data, only to exercise the code paths
    (the project model is never retrained)."""
    rng = np.random.default_rng(0)
    groups = [20] * 30
    X = rng.normal(size=(sum(groups), len(feature_names))).astype(np.float32)
    y = (X[:, 0] + rng.normal(scale=0.5, size=len(X)) > 1).astype(int)
    ds = lgb.Dataset(X, label=y, group=groups, feature_name=list(feature_names))
    params = {"objective": "lambdarank", "verbosity": -1, "min_data_in_leaf": 5, "seed": 1}
    return lgb.train(params, ds, num_boost_round=n_rounds)


def metadata(best_iteration=5, features=FEATURE_COLS):
    return {"model_type": "LightGBM LambdaRank", "best_iteration": best_iteration,
            "feature_cols": list(features)}


def test_contract_accepts_matching_model():
    booster = toy_booster(5)
    check_model_contract(metadata(5), booster, expected_best_iteration=5)


def test_contract_rejects_wrong_order_and_iteration():
    booster = toy_booster(5)
    swapped = list(FEATURE_COLS)
    swapped[0], swapped[1] = swapped[1], swapped[0]
    with pytest.raises(ModelContractError, match="feature_cols"):
        check_model_contract(metadata(5, swapped), booster, expected_best_iteration=5)
    with pytest.raises(ModelContractError, match="best_iteration"):
        check_model_contract(metadata(7), booster, expected_best_iteration=5)
    with pytest.raises(ModelContractError, match="5 trees, expected 7"):
        check_model_contract(metadata(7), booster, expected_best_iteration=7)


def test_contract_rejects_model_trained_with_other_features():
    other = tuple(reversed(FEATURE_COLS))
    booster = toy_booster(5, feature_names=other)
    with pytest.raises(ModelContractError, match="feature_name"):
        check_model_contract(metadata(5), booster, expected_best_iteration=5)


def test_load_and_predict_column_order_independent(tmp_path):
    booster = toy_booster(5)
    model_path, meta_path = tmp_path / "m.txt", tmp_path / "meta.json"
    booster.save_model(str(model_path))
    meta_path.write_text(json.dumps(metadata(5)))
    ranker = Ranker.load(model_path, meta_path, expected_best_iteration=5)

    rng = np.random.default_rng(1)
    df = pd.DataFrame(rng.normal(size=(8, 17)), columns=list(FEATURE_COLS))
    df.loc[0, "pair_days_since_last_purchase"] = np.nan
    shuffled = df[list(reversed(FEATURE_COLS))].assign(extra=1)
    np.testing.assert_allclose(ranker.predict(df), ranker.predict(shuffled))

    with pytest.raises(KeyError):
        ranker.predict(df.drop(columns=["candidate_rank"]))


def test_load_reports_missing_files(tmp_path):
    with pytest.raises(FileNotFoundError, match="Google Drive"):
        Ranker.load(tmp_path / "missing.txt", tmp_path / "missing.json")


def test_top_k_orders_by_score_then_candidate_rank():
    scored = pd.DataFrame({
        "customer_id": ["a"] * 4 + ["b"],
        "article_id": ["w", "x", "y", "z", "q"],
        "score": [0.1, 0.9, 0.9, 0.5, 0.2],
        "candidate_rank": [1, 3, 2, 4, 1],
    })
    out = top_k(scored, k=3)
    assert out[out.customer_id == "a"].article_id.tolist() == ["y", "x", "z"]
    assert out[out.customer_id == "a"]["rank"].tolist() == [1, 2, 3]
    assert out[out.customer_id == "b"].article_id.tolist() == ["q"]


def test_map_at_12_hand_computed():
    data = pd.DataFrame({
        "customer_id": ["a", "a", "a", "b", "b"],
        "article_id": ["1", "2", "3", "4", "5"],
        "label": [1, 0, 1, 0, 1],
        "score": [0.9, 0.8, 0.7, 0.9, 0.1],
    })
    actual = pd.Series({"a": 2, "b": 3, "c": 1})  # c bought but has no candidate
    # a: (1/1 + 2/3) / 2 ; b: (1/2) / 3 ; c: 0
    expected = ((1 + 2 / 3) / 2 + (1 / 2) / 3 + 0) / 3
    assert map_at_k(data, actual, ["score"], [False]) == pytest.approx(expected)


def test_map_denominator_capped_at_k():
    data = pd.DataFrame({"customer_id": ["a"], "article_id": ["1"], "label": [1], "score": [1.0]})
    actual = pd.Series({"a": 40})
    assert map_at_k(data, actual, ["score"], [False], k=12) == pytest.approx(1 / 12)
