"""Integration: raw CSV files -> build_production_artifacts.py -> engine.

Runs the real script in a subprocess on a tiny synthetic project tree
(HM_RECO_ROOT), then loads the engine from the produced artifacts with a toy
model that satisfies the 146-tree contract.
"""

from __future__ import annotations

import json
import os
import subprocess
import sys
from pathlib import Path

import pytest

from hm_reco.engine import RecommendationEngine
from test_ranking import metadata, toy_booster

REPO = Path(__file__).resolve().parents[1]


def _write_raw(root: Path) -> None:
    raw = root / "data" / "raw"
    raw.mkdir(parents=True)
    lines = ["t_dat,customer_id,article_id,price,sales_channel_id"]
    for i in range(15):
        for j in range(15 - i):
            lines.append(f"2020-09-20,b{j},{i:010d},0.02,2")
    for c in ("u1", "u2", "u3", "c1"):
        lines += [f"2020-09-01,{c},0500000001,0.03,1", f"2020-09-02,{c},0600000001,0.03,1"]
    lines += [f"2020-09-03,{c},0700000001,0.03,1" for c in ("u1", "u2", "u3")]
    lines.append("2020-09-23,c1,0000000001,0.02,2")  # after the cutoff: must be ignored
    (raw / "transactions_train.csv").write_text("\n".join(lines) + "\n")
    arts = ["article_id,product_code,prod_name"]
    arts += [f"{i:010d},{i:07d},Item {i}" for i in range(15)]
    arts += ["0500000001,0500000,Top", "0500000002,0500000,Top blue",
             "0600000001,0600000,Jeans", "0700000001,0700000,Socks"]
    (raw / "articles.csv").write_text("\n".join(arts) + "\n")


def _run_build(root: Path, *extra: str) -> subprocess.CompletedProcess:
    env = {**os.environ, "HM_RECO_ROOT": str(root)}
    return subprocess.run(
        [sys.executable, str(REPO / "scripts" / "build_production_artifacts.py"), *extra],
        env=env, capture_output=True, text=True, timeout=300,
    )


def test_cohort_choice_is_mandatory(tmp_path):
    _write_raw(tmp_path)
    proc = _run_build(tmp_path)
    assert proc.returncode != 0
    assert "--itemcf-cohort" in proc.stderr


@pytest.mark.parametrize("cohort", ["last_week_buyers", "active_180d"])
def test_build_artifacts_then_recommend(tmp_path, monkeypatch, cohort):
    _write_raw(tmp_path)
    proc = _run_build(tmp_path, "--itemcf-cohort", cohort)
    assert proc.returncode == 0, proc.stderr

    out = tmp_path / "data" / "processed" / "production"
    manifest = json.loads((out / "manifest.json").read_text())
    assert manifest["cutoff"] == "2020-09-22"
    assert manifest["itemcf_cohort"] == cohort
    assert manifest["row_counts"]["popular_articles"] == 15

    models = tmp_path / "models"
    models.mkdir()
    toy_booster(146).save_model(str(models / "lightgbm_lambdarank.txt"))
    (models / "model_metadata.json").write_text(json.dumps(metadata(146)))

    monkeypatch.setenv("HM_RECO_ROOT", str(tmp_path))
    engine = RecommendationEngine.from_artifacts()
    recs = engine.recommend("c1")
    assert len(recs) == 12
    assert len({r["article_id"] for r in recs}) == 12
    scored = engine.score_customers(["c1"]).set_index("article_id")
    assert scored.loc["0500000002", "from_spc"] == 1
    assert scored.loc["0500000001", "from_repurchase"] == 1
    if cohort == "active_180d":  # c1 is not a last-week buyer
        assert scored.loc["0700000001", "from_itemcf"] == 1


def test_engine_refuses_artifacts_for_another_cutoff(tmp_path, monkeypatch):
    _write_raw(tmp_path)
    assert _run_build(tmp_path, "--itemcf-cohort", "last_week_buyers", "--cutoff", "2020-09-15").returncode == 0
    monkeypatch.setenv("HM_RECO_ROOT", str(tmp_path))
    with pytest.raises(ValueError, match="cutoff 2020-09-15"):
        RecommendationEngine.from_artifacts()
