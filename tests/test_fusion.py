"""Fusion V2: quotas, deduplication, priorities, ordering and schema."""

from __future__ import annotations

from conftest import load
from hm_reco.candidates.fusion import fusion_v2_sql

POP = {"customer_id": "VARCHAR", "article_id": "VARCHAR", "candidate_rank": "BIGINT"}
ICF = {"customer_id": "VARCHAR", "article_id": "VARCHAR", "rank": "BIGINT"}


def _sources(con, pop, icf, rep, spc):
    load(con, "pop", [{"customer_id": c, "article_id": a, "candidate_rank": r} for c, a, r in pop], POP)
    load(con, "icf", [{"customer_id": c, "article_id": a, "rank": r} for c, a, r in icf], ICF)
    load(con, "rep", [{"customer_id": c, "article_id": a, "candidate_rank": r} for c, a, r in rep], POP)
    load(con, "spc", [{"customer_id": c, "article_id": a, "candidate_rank": r} for c, a, r in spc], POP)


def _fuse(con):
    sql = fusion_v2_sql(popularity="pop", itemcf="icf", repurchase="rep", spc="spc")
    return con.execute(sql + " ORDER BY customer_id, candidate_rank").df()


def test_quotas_cap_each_source_and_total(con):
    pop = [("c", f"p{i:03d}", i) for i in range(1, 101)]
    icf = [("c", f"i{i:03d}", i) for i in range(1, 101)]
    rep = [("c", f"r{i:03d}", i) for i in range(1, 101)]
    spc = [("c", f"s{i:03d}", i) for i in range(1, 11)]
    _sources(con, pop, icf, rep, spc)
    out = _fuse(con)
    assert len(out) == 100
    assert out.from_popularity.sum() == 65
    assert out.from_itemcf.sum() == 15
    assert out.from_repurchase.sum() == 15
    assert out.from_spc.sum() == 5
    # Each quota keeps the best-ranked items of the source.
    assert set(out[out.from_popularity == 1].article_id) == {f"p{i:03d}" for i in range(1, 66)}
    assert set(out[out.from_spc == 1].article_id) == {f"s{i:03d}" for i in range(1, 6)}
    assert list(out.candidate_rank) == list(range(1, 101))


def test_dedup_flags_priority_and_ordering(con):
    _sources(
        con,
        pop=[("c", "X", 3), ("c", "Y", 1)],
        icf=[("c", "X", 1), ("c", "Z", 2)],
        rep=[("c", "Z", 1), ("c", "W", 1)],
        spc=[("c", "W", 2), ("c", "V", 1)],
    )
    out = _fuse(con).set_index("article_id")
    # X: popularity (rank 3) + itemcf -> primary = popularity rank 3
    assert out.loc["X", ["primary_priority", "primary_rank", "from_popularity", "from_itemcf"]].tolist() == [1, 3, 1, 1]
    # Z: itemcf rank 2 + repurchase -> primary = itemcf
    assert out.loc["Z", ["primary_priority", "primary_rank", "from_repurchase"]].tolist() == [2, 2, 1]
    # W: repurchase + spc -> primary = repurchase rank 1
    assert out.loc["W", ["primary_priority", "primary_rank", "from_spc"]].tolist() == [3, 1, 1]
    assert out.loc["V", ["primary_priority", "primary_rank"]].tolist() == [4, 1]
    # Order: priority then primary rank then article_id.
    assert out.sort_values("candidate_rank").index.tolist() == ["Y", "X", "Z", "W", "V"]
    assert out.index.is_unique


def test_quota_ties_broken_by_article_id(con):
    # Popularity ranks can tie after exclusion? No, but identical source ranks
    # across articles are possible in principle: the notebook orders by
    # (source_rank, article_id).
    spc = [("c", a, 1) for a in ["S9", "S1", "S5", "S3", "S7", "S2"]]
    _sources(con, pop=[], icf=[], rep=[], spc=spc)
    out = _fuse(con)
    assert sorted(out.article_id) == ["S1", "S2", "S3", "S5", "S7"]


def test_output_schema_matches_v2_batches(con):
    _sources(con, pop=[("c", "A", 1)], icf=[], rep=[], spc=[])
    desc = con.execute(
        "DESCRIBE " + fusion_v2_sql(popularity="pop", itemcf="icf", repurchase="rep", spc="spc")
    ).fetchall()
    schema = [(r[0], r[1]) for r in desc]
    # Schema of wN_v2_batch_*.parquet printed in 06_production_recommendations.
    assert schema == [
        ("customer_id", "VARCHAR"),
        ("article_id", "VARCHAR"),
        ("primary_priority", "INTEGER"),
        ("primary_rank", "BIGINT"),
        ("from_popularity", "INTEGER"),
        ("from_itemcf", "INTEGER"),
        ("from_repurchase", "INTEGER"),
        ("from_spc", "INTEGER"),
        ("candidate_rank", "BIGINT"),
    ]
