"""Mechanics of scripts/check_parity.py on a synthetic historical tree.

This does NOT prove parity with the real Drive artifacts: the synthetic
"historical" files are produced with hm_reco itself.  It proves that the
script runs end to end, detects identical outputs as OK and a tampered
artifact as DIFF, so it can be trusted once run on the real Drive tree.
"""

from __future__ import annotations

import json
import os
import subprocess
import sys
from pathlib import Path

import duckdb

from hm_reco.candidates.itemcf import build_itemcf_neighbors
from hm_reco.candidates.popularity import popular_articles_sql
from hm_reco.data.sources import copy_to_parquet, history_sql
from hm_reco.pipeline import Relations, build_features, generate_candidates
from test_ranking import metadata, toy_booster

REPO = Path(__file__).resolve().parents[1]
CUTOFF = "2020-09-15"  # VALIDATION window cutoff


def _make_tree(root: Path) -> None:
    interim = root / "data" / "interim"
    cand = interim / "candidate_generation"
    con = duckdb.connect()
    rows = []
    for i in range(15):
        rows += [("2020-09-12", f"b{j}", f"P{i:02d}") for j in range(15 - i)]
    for c in ("u1", "u2", "u3", "t1", "t2"):
        rows += [("2020-09-01", c, "A1"), ("2020-09-02", c, "B1")]
    rows += [("2020-09-03", c, "K1") for c in ("u1", "u2", "u3")]
    rows += [("2020-09-17", "t1", "K1"), ("2020-09-18", "t2", "P00")]  # target week purchases
    con.execute("CREATE TABLE raw_tx (t_dat DATE, customer_id VARCHAR, article_id VARCHAR)")
    con.executemany("INSERT INTO raw_tx VALUES (?, ?, ?)", rows)
    con.execute(f"CREATE TABLE transactions AS SELECT * FROM raw_tx WHERE t_dat <= DATE '{CUTOFF}'")
    con.execute("CREATE TABLE history AS " + history_sql("transactions", CUTOFF))
    con.execute("CREATE TABLE article_catalog AS SELECT * FROM (VALUES ('A1','A'),('A2','A'),('B1','B'),('K1','K')) t(article_id, product_code)")
    con.execute("CREATE TABLE popular_articles AS " + popular_articles_sql("transactions", CUTOFF))
    con.execute("CREATE TABLE targets AS SELECT 'VALIDATION' AS window_name, * FROM (VALUES ('t1'),('t2')) t(customer_id)")
    con.execute("CREATE TABLE cohort AS SELECT customer_id FROM targets")
    build_itemcf_neighbors(con, history="history", cohort="cohort", cutoff=CUTOFF,
                           output="itemcf_neighbors", min_cooccurrence=1)
    fused = generate_candidates(con, "cohort", CUTOFF, Relations(), prefix="h")
    feats = build_features(con, fused, CUTOFF, Relations(), output="h_features")

    out = {
        interim / "temporal_histories" / "history_validation.parquet": "SELECT * FROM history",
        interim / "temporal_histories" / "transactions_until_validation_cutoff.parquet": "SELECT * FROM transactions",
        interim / "articles_catalog.parquet": "SELECT * FROM article_catalog",
        cand / "validation_itemcf_neighbors.parquet": "SELECT * FROM itemcf_neighbors",
        cand / "target_customers_by_window.parquet": "SELECT * FROM targets",
        cand / "validation_v2_batch_0.parquet": f"SELECT * FROM {fused}",
        interim / "training_features" / "features_validation.parquet": f"SELECT * FROM {feats}",
        interim / "validation_ground_truth.parquet":
            "SELECT DISTINCT customer_id, article_id FROM raw_tx WHERE t_dat BETWEEN DATE '2020-09-16' AND DATE '2020-09-22'",
        interim / "training_labels" / "labels_validation.parquet":
            f"""SELECT f.customer_id, f.article_id,
                       CASE WHEN g.article_id IS NULL THEN 0 ELSE 1 END AS label
                FROM {fused} f LEFT JOIN (SELECT DISTINCT customer_id, article_id FROM raw_tx
                  WHERE t_dat >= DATE '2020-09-16') g USING (customer_id, article_id)""",
    }
    for source in ("popularity", "itemcf", "repurchase", "spc"):
        out[cand / f"validation_{source}.parquet"] = f"SELECT * FROM h_{source}"
    for path, query in out.items():
        copy_to_parquet(con, query, path)

    models = root / "models"
    models.mkdir()
    toy_booster(146).save_model(str(models / "lightgbm_lambdarank.txt"))
    (models / "model_metadata.json").write_text(json.dumps(metadata(146)))


def _run(root: Path, *args: str) -> subprocess.CompletedProcess:
    return subprocess.run(
        [sys.executable, str(REPO / "scripts" / "check_parity.py"), *args],
        env={**os.environ, "HM_RECO_ROOT": str(root)}, capture_output=True, text=True, timeout=300,
    )


def test_parity_ok_on_identical_tree(tmp_path):
    _make_tree(tmp_path)
    proc = _run(tmp_path, "--sample", "0")
    assert proc.returncode == 0, proc.stdout + proc.stderr
    for name in ("repurchase", "spc", "popularity", "itemcf", "fusion_v2", "features"):
        assert f"[OK ] {name}" in proc.stdout
    assert "ALL CHECKS PASSED" in proc.stdout


def test_parity_detects_tampered_artifact(tmp_path):
    _make_tree(tmp_path)
    path = tmp_path / "data" / "interim" / "candidate_generation" / "validation_v2_batch_0.parquet"
    con = duckdb.connect()
    con.execute(f"COPY (SELECT * REPLACE (candidate_rank + 1 AS candidate_rank) FROM read_parquet('{path.as_posix()}')) "
                f"TO '{path.with_name('tmp.parquet').as_posix()}' (FORMAT PARQUET)")
    path.with_name("tmp.parquet").replace(path)
    proc = _run(tmp_path, "--sample", "0")
    assert proc.returncode == 1
    assert "[DIFF] fusion_v2" in proc.stdout


def test_map_check_runs_and_reports(tmp_path):
    _make_tree(tmp_path)
    proc = _run(tmp_path, "--sample", "0", "--map")
    # The toy model cannot reach 0.031453: the line must be reported as DIFF.
    assert "MAP@12 =" in proc.stdout, proc.stdout + proc.stderr
    assert "[DIFF] MAP@12" in proc.stdout
