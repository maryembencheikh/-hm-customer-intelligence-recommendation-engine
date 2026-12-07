"""Check that the ported code reproduces the historical artifacts (read-only).

For one historical window (default VALIDATION) and a sample of its target
customers, the script recomputes with ``hm_reco``:

1. repurchase, SPC, popularity and item-CF candidates (item-CF scored with the
   window's *historical* neighbours file) and compares them with
   ``<w>_repurchase|spc|popularity|itemcf.parquet``;
2. fusion V2, compared with ``<w>_v2_batch_*.parquet``;
3. the 17 features, compared with ``training_features/features_<w>.parquet``
   (when the file exists);
4. with ``--map``: the model's MAP@12 on the whole validation week, compared
   with 0.031453 (needs training_data/validation.parquet, or
   features_validation + labels_validation, plus the model).

Nothing is written next to the historical artifacts.  Run it where the Drive
tree is available, e.g. in Colab:
  HM_RECO_ROOT="/content/drive/MyDrive/H&M-Customer-Intelligence" \
  python scripts/check_parity.py --window VALIDATION --sample 2000 --map
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

import duckdb
import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from hm_reco.config import (  # noqa: E402
    FEATURE_COLS,
    MODEL_VALIDATION_MAP12,
    TRAINING_WINDOWS,
    VALIDATION_WINDOW,
    ProjectPaths,
)
from hm_reco.candidates.popularity import popular_articles_sql  # noqa: E402
from hm_reco.data.sources import sql_literal  # noqa: E402
from hm_reco.pipeline import Relations, build_features, generate_candidates  # noqa: E402
from hm_reco.ranking.metrics import map_at_k  # noqa: E402
from hm_reco.ranking.ranker import Ranker  # noqa: E402

WINDOWS = {w["name"]: w for w in (*TRAINING_WINDOWS, VALIDATION_WINDOW)}


def compare(name: str, ours: pd.DataFrame, theirs: pd.DataFrame, keys: list[str], cols: list[str]) -> bool:
    ours = ours[keys + cols].sort_values(keys).reset_index(drop=True)
    theirs = theirs[keys + cols].sort_values(keys).reset_index(drop=True)
    merged = ours.merge(theirs, on=keys, how="outer", suffixes=("_ours", "_hist"), indicator=True)
    only_ours = int((merged["_merge"] == "left_only").sum())
    only_hist = int((merged["_merge"] == "right_only").sum())
    both = merged[merged["_merge"] == "both"]
    value_diffs = {}
    for c in cols:
        a = pd.to_numeric(both[f"{c}_ours"], errors="coerce") if both[f"{c}_ours"].dtype != object else both[f"{c}_ours"]
        b = pd.to_numeric(both[f"{c}_hist"], errors="coerce") if both[f"{c}_hist"].dtype != object else both[f"{c}_hist"]
        if a.dtype == object or b.dtype == object:
            diff = (a.astype(str) != b.astype(str)).sum()
        else:
            diff = (~np.isclose(a.astype(float), b.astype(float), equal_nan=True)).sum()
        if diff:
            value_diffs[c] = int(diff)
    ok = only_ours == 0 and only_hist == 0 and not value_diffs
    status = "OK " if ok else "DIFF"
    print(f"[{status}] {name}: rows ours={len(ours):,} hist={len(theirs):,} "
          f"only_ours={only_ours:,} only_hist={only_hist:,} value_diffs={value_diffs}")
    return ok


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--window", default="VALIDATION", choices=sorted(WINDOWS))
    parser.add_argument("--sample", type=int, default=2000, help="number of target customers (0 = all)")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--map", action="store_true", help="also check MAP@12 = 0.031453 on validation")
    args = parser.parse_args()

    paths = ProjectPaths.from_env()
    interim = paths.interim_dir
    cand_dir = interim / "candidate_generation"
    w = WINDOWS[args.window]
    prefix, cutoff = w["name"].lower(), w["cutoff"]

    inputs = {
        "history": interim / "temporal_histories" / f"history_{prefix}.parquet",
        "transactions": interim / "temporal_histories" / "transactions_until_validation_cutoff.parquet",
        "article_catalog": interim / "articles_catalog.parquet",
        "itemcf_neighbors": cand_dir / f"{prefix}_itemcf_neighbors.parquet",
        "targets": cand_dir / "target_customers_by_window.parquet",
    }
    missing = [str(p) for p in inputs.values() if not p.exists()]
    if missing:
        sys.exit("Missing historical inputs: " + ", ".join(missing))

    con = duckdb.connect()
    con.execute("SET preserve_insertion_order = false")
    for view in ("history", "transactions", "article_catalog", "itemcf_neighbors"):
        con.execute(f"CREATE VIEW {view} AS SELECT * FROM read_parquet({sql_literal(inputs[view])})")
    con.execute("CREATE TEMP TABLE popular_articles AS " + popular_articles_sql("transactions", cutoff))

    sample_clause = (
        f"USING SAMPLE reservoir({args.sample} ROWS) REPEATABLE ({args.seed})" if args.sample else ""
    )
    con.execute(f"""
        CREATE TEMP TABLE parity_customers AS
        SELECT customer_id FROM (
            SELECT DISTINCT customer_id
            FROM read_parquet({sql_literal(inputs['targets'])})
            WHERE window_name = '{w['name']}'
        ) {sample_clause}
    """)
    n = con.execute("SELECT COUNT(*) FROM parity_customers").fetchone()[0]
    print(f"Window {w['name']} | cutoff {cutoff} | customers checked: {n:,}")

    rel = Relations()
    fused = generate_candidates(con, "parity_customers", cutoff, rel, prefix="par")

    def hist(pattern: str) -> pd.DataFrame:
        return con.execute(f"""
            SELECT h.* FROM read_parquet({sql_literal(cand_dir / pattern)}) h
            WHERE h.customer_id IN (SELECT customer_id FROM parity_customers)
        """).df()

    results = []
    for source, cols in [
        ("repurchase", ["candidate_rank", "last_purchase_date"]),
        ("spc", ["candidate_rank", "seed_last_purchase"]),
        ("popularity", ["candidate_rank", "purchase_count"]),
        ("itemcf", ["rank", "score"]),
    ]:
        ours = con.execute(f"SELECT * FROM par_{source}").df()
        results.append(compare(source, ours, hist(f"{prefix}_{source}.parquet"), ["customer_id", "article_id"], cols))

    fused_cols = ["primary_priority", "primary_rank", "from_popularity", "from_itemcf",
                  "from_repurchase", "from_spc", "candidate_rank"]
    results.append(compare("fusion_v2", con.execute(f"SELECT * FROM {fused}").df(),
                           hist(f"{prefix}_v2_batch_*.parquet"), ["customer_id", "article_id"], fused_cols))

    feature_file = interim / "training_features" / f"features_{prefix}.parquet"
    if feature_file.exists():
        feats = build_features(con, fused, cutoff, rel, output="par_features")
        theirs = con.execute(f"""
            SELECT * FROM read_parquet({sql_literal(feature_file)})
            WHERE customer_id IN (SELECT customer_id FROM parity_customers)
        """).df()
        results.append(compare("features", con.execute(f"SELECT * FROM {feats}").df(), theirs,
                               ["customer_id", "article_id"], list(FEATURE_COLS)))
    else:
        print(f"[SKIP] features: {feature_file} not found")

    if args.map:
        results.append(check_map(con, paths, interim))

    print("\nALL CHECKS PASSED" if all(results) else "\nSOME CHECKS FAILED (see DIFF lines)")
    sys.exit(0 if all(results) else 1)


def check_map(con: duckdb.DuckDBPyConnection, paths: ProjectPaths, interim: Path) -> bool:
    validation = interim / "training_data" / "validation.parquet"
    feats = interim / "training_features" / "features_validation.parquet"
    labels = interim / "training_labels" / "labels_validation.parquet"
    truth = interim / "validation_ground_truth.parquet"
    if validation.exists():
        source = f"read_parquet({sql_literal(validation)})"
    elif feats.exists() and labels.exists():
        source = (f"(SELECT f.*, l.label FROM read_parquet({sql_literal(feats)}) f "
                  f"LEFT JOIN read_parquet({sql_literal(labels)}) l USING (customer_id, article_id))")
    else:
        print("[SKIP] MAP@12: no validation features/labels found")
        return True
    if not truth.exists():
        print(f"[SKIP] MAP@12: {truth} not found")
        return True

    ranker = Ranker.load(paths.model_path, paths.metadata_path)
    casts = ", ".join(f"CAST({c} AS FLOAT) AS {c}" for c in FEATURE_COLS)
    data = con.execute(f"SELECT customer_id, article_id, CAST(label AS INTEGER) AS label, {casts} "
                       f"FROM {source} ORDER BY customer_id, candidate_rank").df()
    data["score"] = ranker.predict(data)
    actual = con.execute(f"SELECT customer_id, COUNT(DISTINCT article_id) AS n "
                         f"FROM read_parquet({sql_literal(truth)}) GROUP BY customer_id").df()
    actual_counts = actual.set_index("customer_id")["n"]
    value = map_at_k(data, actual_counts, ["score", "candidate_rank"], [False, True])
    ok = abs(value - MODEL_VALIDATION_MAP12) < 5e-7
    print(f"[{'OK ' if ok else 'DIFF'}] MAP@12 = {value:.6f} (expected {MODEL_VALIDATION_MAP12})")
    return ok


if __name__ == "__main__":
    main()
