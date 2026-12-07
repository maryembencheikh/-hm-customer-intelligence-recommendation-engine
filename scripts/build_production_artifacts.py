"""Build the production artifacts used by the recommendation engine.

Inputs : data/raw/transactions_train.csv, data/raw/articles.csv
Outputs: data/processed/production/
    transactions.parquet       purchase lines <= cutoff
    history.parquet            customer/article last purchase date <= cutoff
    article_catalog.parquet    article_id -> product_code
    popular_articles.parquet   global top 100 of the last 7 days
    itemcf_neighbors.parquet   item-CF neighbours (cohort chosen explicitly)
    manifest.json              cutoff, cohort, row counts, creation time

Historical artifacts (wN_*, validation_*, features_*, labels_*) are never read
nor modified.  Existing outputs are kept unless --overwrite is passed.

Item-CF cohort (no default on purpose, see docs/RECOVERY_AUDIT.md):
  --itemcf-cohort last_week_buyers   customers who bought in the 7 days ending
                                     at the cutoff (closest in size to the
                                     training cohorts, about 70k customers)
  --itemcf-cohort active_180d        every customer with a purchase in the
                                     180-day lookback (much heavier)

Example (Colab, Drive mounted):
  HM_RECO_ROOT="/content/drive/MyDrive/H&M-Customer-Intelligence" \
  python scripts/build_production_artifacts.py --itemcf-cohort last_week_buyers
"""

from __future__ import annotations

import argparse
import json
import sys
from datetime import datetime, timezone
from pathlib import Path

import duckdb

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from hm_reco.candidates.itemcf import build_itemcf_neighbors  # noqa: E402
from hm_reco.candidates.popularity import popular_articles_sql  # noqa: E402
from hm_reco.config import ITEMCF_LOOKBACK_DAYS, PRODUCTION_CUTOFF, ProjectPaths  # noqa: E402
from hm_reco.data.sources import (  # noqa: E402
    PRODUCTION_ARTIFACTS,
    article_catalog_sql,
    copy_to_parquet,
    history_sql,
    sql_literal,
    transactions_from_csv_sql,
)

COHORTS = {
    "last_week_buyers": """
        SELECT DISTINCT customer_id FROM transactions
        WHERE t_dat BETWEEN DATE '{cutoff}' - INTERVAL 6 DAY AND DATE '{cutoff}'
    """,
    "active_180d": """
        SELECT DISTINCT customer_id FROM history
        WHERE last_purchase_date >= DATE '{cutoff}' - INTERVAL '{lookback}' DAY
    """,
}


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--itemcf-cohort", required=True, choices=sorted(COHORTS))
    parser.add_argument("--cutoff", default=PRODUCTION_CUTOFF)
    parser.add_argument("--output", type=Path, default=None)
    parser.add_argument("--overwrite", action="store_true")
    parser.add_argument("--memory-limit", default="4GB")
    parser.add_argument("--threads", type=int, default=2)
    args = parser.parse_args()

    paths = ProjectPaths.from_env()
    out = args.output or paths.production_dir
    out.mkdir(parents=True, exist_ok=True)
    for required in (paths.transactions_csv, paths.articles_csv):
        if not required.exists():
            sys.exit(f"Missing input: {required}")

    old_manifest = out / "manifest.json"
    if old_manifest.exists() and not args.overwrite:
        old_cutoff = json.loads(old_manifest.read_text(encoding="utf-8")).get("cutoff")
        if old_cutoff != args.cutoff:
            sys.exit(f"{out} holds artifacts for cutoff {old_cutoff}; use --overwrite or another --output")

    con = duckdb.connect()
    con.execute(f"SET memory_limit = '{args.memory_limit}'")
    con.execute(f"SET threads = {args.threads}")
    con.execute("SET preserve_insertion_order = false")

    def target(name: str) -> Path:
        return out / PRODUCTION_ARTIFACTS[name]

    def build(name: str, query: str) -> None:
        path = target(name)
        if path.exists() and not args.overwrite:
            print(f"{name}: kept existing {path.name}")
        else:
            print(f"{name}: building {path.name} ...")
            copy_to_parquet(con, query, path)
        con.execute(f"CREATE OR REPLACE VIEW {name} AS SELECT * FROM read_parquet({sql_literal(path)})")

    build("transactions", transactions_from_csv_sql(paths.transactions_csv, args.cutoff))
    build("history", history_sql("transactions", args.cutoff))
    build("article_catalog", article_catalog_sql(paths.articles_csv))
    build("popular_articles", popular_articles_sql("transactions", args.cutoff))

    neighbors_path = target("itemcf_neighbors")
    manifest_path = out / "manifest.json"
    previous = json.loads(manifest_path.read_text(encoding="utf-8")) if manifest_path.exists() else {}
    neighbors_reused = neighbors_path.exists() and not args.overwrite
    if neighbors_reused:
        print("itemcf_neighbors: kept existing file")
    else:
        cohort_sql = COHORTS[args.itemcf_cohort].format(cutoff=args.cutoff, lookback=ITEMCF_LOOKBACK_DAYS)
        con.execute(f"CREATE OR REPLACE TEMP TABLE itemcf_cohort AS {cohort_sql}")
        n = con.execute("SELECT COUNT(*) FROM itemcf_cohort").fetchone()[0]
        print(f"itemcf_neighbors: cohort '{args.itemcf_cohort}' = {n:,} customers")
        build_itemcf_neighbors(
            con, history="history", cohort="itemcf_cohort", cutoff=args.cutoff,
            output="itemcf_neighbors_table", progress=True,
        )
        copy_to_parquet(con, "SELECT * FROM itemcf_neighbors_table", neighbors_path)

    counts = {
        name: con.execute(
            f"SELECT COUNT(*) FROM read_parquet({sql_literal(target(name))})"
        ).fetchone()[0]
        for name in PRODUCTION_ARTIFACTS
    }
    manifest = {
        "cutoff": args.cutoff,
        # When the neighbours file is reused, its cohort is the one recorded
        # when it was built ("unknown" if no manifest existed).
        "itemcf_cohort": previous.get("itemcf_cohort", "unknown") if neighbors_reused else args.itemcf_cohort,
        "row_counts": counts,
        "created_at": datetime.now(timezone.utc).isoformat(timespec="seconds"),
    }
    manifest_path.write_text(json.dumps(manifest, indent=2), encoding="utf-8")
    print(json.dumps(manifest, indent=2))


if __name__ == "__main__":
    main()
