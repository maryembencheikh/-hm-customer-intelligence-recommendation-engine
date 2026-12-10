"""FastAPI serving layer on small synthetic recommendation parts."""

from __future__ import annotations

import random

import pandas as pd
import pytest
from fastapi.testclient import TestClient

from hm_reco.api.app import create_app


def _recs(customer_id: str, shuffle_seed: int) -> pd.DataFrame:
    rows = [
        {
            "customer_id": customer_id,
            "rank": r,
            "article_id": f"0{r:09d}",  # leading zero must survive
            "score": 1.0 - r / 100,
            # Flags as written by generate_recommendations.py: FLOAT 0/1.
            "from_popularity": 1.0,
            "from_itemcf": 1.0 if r == 2 else 0.0,
            "from_repurchase": None if r == 3 else 0.0,
            "from_spc": 1.0 if r == 12 else 0.0,
        }
        for r in range(1, 13)
    ]
    random.Random(shuffle_seed).shuffle(rows)  # stored order must not matter
    return pd.DataFrame(rows)


@pytest.fixture
def recs_dir(tmp_path):
    d = tmp_path / "data" / "processed" / "production" / "recommendations_sample"
    d.mkdir(parents=True)
    _recs("c1", 1).to_parquet(d / "part-00000.parquet", index=False)
    _recs("c2", 2).to_parquet(d / "part-00001.parquet", index=False)
    return d


def test_health_ok(recs_dir):
    with TestClient(create_app(recs_dir)) as client:
        r = client.get("/health")
    assert r.status_code == 200
    assert r.json() == {"status": "ok", "mode": "production", "customers": 2, "recommendations": 24, "detail": None}


def test_recommendations_ordered_with_flags(recs_dir):
    with TestClient(create_app(recs_dir)) as client:
        r = client.get("/recommendations/c1")
    assert r.status_code == 200
    body = r.json()
    assert body["customer_id"] == "c1"
    recs = body["recommendations"]
    assert [x["rank"] for x in recs] == list(range(1, 13))
    assert recs[0] == {"rank": 1, "article_id": "0000000001", "score": 0.99, "from_popularity": True,
                       "from_itemcf": False, "from_repurchase": False, "from_spc": False,
                       "product_name": None, "category": None, "colour": None, "price": None}
    assert recs[1]["from_itemcf"] is True
    assert recs[2]["from_repurchase"] is False  # NULL flag
    assert recs[11]["from_spc"] is True


@pytest.mark.parametrize("customer_id", ["unknown", "c1' OR '1'='1"])
def test_unknown_customer_404(recs_dir, customer_id):
    with TestClient(create_app(recs_dir)) as client:
        r = client.get(f"/recommendations/{customer_id}")
    assert r.status_code == 404
    assert "not found" in r.json()["detail"]


def test_missing_data_503(tmp_path):
    with TestClient(create_app(tmp_path / "nowhere")) as client:
        health = client.get("/health")
        recs = client.get("/recommendations/c1")
    assert health.status_code == 503
    assert health.json()["status"] == "unavailable"
    assert "no part-*.parquet" in health.json()["detail"]
    assert recs.status_code == 503
    assert "Recommendation data unavailable" in recs.json()["detail"]


def test_missing_columns_503(tmp_path):
    d = tmp_path / "recs"
    d.mkdir()
    _recs("c1", 1).drop(columns=["score"]).to_parquet(d / "part-00000.parquet", index=False)
    with TestClient(create_app(d)) as client:
        r = client.get("/recommendations/c1")
    assert r.status_code == 503
    assert "missing columns" in r.json()["detail"]


def test_default_location_from_hm_reco_root(recs_dir, monkeypatch):
    root = recs_dir.parents[3]
    monkeypatch.setenv("HM_RECO_ROOT", str(root))
    with TestClient(create_app()) as client:
        assert client.get("/recommendations/c2").status_code == 200


def test_data_copied_after_startup_is_picked_up(tmp_path, monkeypatch):
    """Regression: the API started before the Parquet parts were copied
    (uvicorn --reload ignores .parquet files) kept answering 503 forever."""
    root = tmp_path / "project"
    monkeypatch.setenv("HM_RECO_ROOT", str(root))
    with TestClient(create_app()) as client:
        r = client.get("/health")
        assert r.status_code == 503
        assert "no part-*.parquet" in r.json()["detail"]

        # The data arrives while the server is running, as in the reported case.
        d = root / "data" / "processed" / "production" / "recommendations_sample"
        d.mkdir(parents=True)
        _recs("c1", 1).to_parquet(d / "part-00000.parquet", index=False)
        _recs("c2", 2).to_parquet(d / "part-00001.parquet", index=False)

        r = client.get("/health")
        assert r.status_code == 200
        assert r.json() == {"status": "ok", "mode": "production", "customers": 2, "recommendations": 24, "detail": None}
        recs = client.get("/recommendations/c2").json()["recommendations"]
        assert [x["rank"] for x in recs] == list(range(1, 13))
