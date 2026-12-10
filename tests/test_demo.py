"""Synthetic demo: generator and API demo mode (public deployment)."""

from __future__ import annotations

import json

import duckdb
import pytest
from fastapi.testclient import TestClient

from hm_reco.api.app import create_app
from hm_reco.demo import generate as demo
from test_api import _recs


@pytest.fixture(scope="module")
def demo_data(tmp_path_factory):
    out = tmp_path_factory.mktemp("demo_data")
    demo.generate(out)
    return out


def _table(path):
    return duckdb.execute(f"SELECT * FROM read_parquet('{path.as_posix()}') ORDER BY ALL").fetchall()


def test_generator_is_deterministic(demo_data, tmp_path):
    demo.generate(tmp_path)
    for rel in ("recommendations/part-00000.parquet", "articles.parquet"):
        assert _table(demo_data / rel) == _table(tmp_path / rel)


def test_generated_data_is_consistent(demo_data):
    recs = demo_data / "recommendations" / "part-00000.parquet"
    stats = duckdb.execute(f"""
        SELECT COUNT(DISTINCT customer_id), COUNT(*),
               BOOL_AND(customer_id LIKE 'DEMO-C%'), BOOL_AND(article_id LIKE 'DEMO-A%'),
               BOOL_AND(from_popularity + from_itemcf + from_repurchase + from_spc >= 1)
        FROM read_parquet('{recs.as_posix()}')
    """).fetchone()
    assert stats == (demo.N_CUSTOMERS, demo.N_CUSTOMERS * 12, True, True, True)
    per_customer = duckdb.execute(f"""
        SELECT customer_id, LIST(rank ORDER BY rank) AS ranks, COUNT(DISTINCT article_id) AS n,
               LIST(score ORDER BY rank) AS scores
        FROM read_parquet('{recs.as_posix()}') GROUP BY customer_id
    """).fetchall()
    for _, ranks, n, scores in per_customer:
        assert ranks == list(range(1, 13)) and n == 12
        assert scores == sorted(scores, reverse=True)
    orphans = duckdb.execute(f"""
        SELECT COUNT(*) FROM read_parquet('{recs.as_posix()}') r
        ANTI JOIN read_parquet('{(demo_data / 'articles.parquet').as_posix()}') a USING (article_id)
    """).fetchone()[0]
    assert orphans == 0
    assert json.loads((demo_data / "manifest.json").read_text())["synthetic"] is True


def test_demo_api(demo_data):
    with TestClient(create_app(demo_data, mode="demo")) as client:
        health = client.get("/health").json()
        recs = client.get("/recommendations/DEMO-C0001").json()["recommendations"]
        unknown = client.get("/recommendations/DEMO-C9999")
    assert health == {"status": "ok", "mode": "demo", "customers": 500, "recommendations": 6000, "detail": None}
    assert [r["rank"] for r in recs] == list(range(1, 13))
    assert all(r["product_name"] and r["category"] and r["colour"] and r["price"] > 0 for r in recs)
    assert unknown.status_code == 404


def test_ui_profiles_exist_and_match_their_story(demo_data):
    from hm_reco.ui.streamlit_app import PROFILES

    with TestClient(create_app(demo_data, mode="demo")) as client:
        by_profile = {p: client.get(f"/recommendations/{cid}").json()["recommendations"]
                      for p, cid in PROFILES.items()}
    assert all(len(recs) == 12 for recs in by_profile.values())

    def count(profile, flag):
        return sum(r[flag] for r in by_profile[profile])

    cold = "Nouveau client (cold start)"
    assert count(cold, "from_popularity") == 12  # no history: popularity only
    assert sum(count(cold, f) for f in ("from_itemcf", "from_repurchase", "from_spc")) == 0
    assert count("Client régulier", "from_repurchase") > count("Client occasionnel", "from_repurchase")
    assert count("Client occasionnel", "from_popularity") > count("Client régulier", "from_popularity")


def test_demo_mode_never_falls_back_to_real_data(tmp_path, monkeypatch):
    """Real-like parts exist at the production location; demo data is missing."""
    real = tmp_path / "data" / "processed" / "production" / "recommendations_sample"
    real.mkdir(parents=True)
    _recs("real_customer", 1).to_parquet(real / "part-00000.parquet", index=False)
    monkeypatch.setenv("HM_RECO_ROOT", str(tmp_path))
    monkeypatch.setenv("HM_RECO_MODE", "demo")
    monkeypatch.setenv("HM_RECO_DEMO_DIR", str(tmp_path / "no_demo_here"))
    with TestClient(create_app()) as client:
        health = client.get("/health")
        recs = client.get("/recommendations/real_customer")
    assert health.status_code == 503 and health.json()["mode"] == "demo"
    assert "no_demo_here" in health.json()["detail"]
    assert recs.status_code == 503  # not served from the real location


def test_invalid_mode_is_unavailable(tmp_path, monkeypatch):
    monkeypatch.setenv("HM_RECO_MODE", "staging")
    with TestClient(create_app()) as client:
        r = client.get("/health")
    assert r.status_code == 503 and "invalid HM_RECO_MODE" in r.json()["detail"]


def test_missing_catalog_is_unavailable(demo_data, tmp_path):
    (tmp_path / "recommendations").mkdir()
    (tmp_path / "recommendations" / "part-00000.parquet").write_bytes(
        (demo_data / "recommendations" / "part-00000.parquet").read_bytes())
    with TestClient(create_app(tmp_path, mode="demo")) as client:
        r = client.get("/health")
    assert r.status_code == 503 and "product catalog not found" in r.json()["detail"]
