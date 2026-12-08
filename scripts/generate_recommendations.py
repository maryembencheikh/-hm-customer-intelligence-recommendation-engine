"""Top 12 recommendations for every customer (batch run of RecommendationEngine).

Inputs : data/processed/production/ (scripts/build_production_artifacts.py),
         models/lightgbm_lambdarank.txt, models/model_metadata.json,
         data/raw/customers.csv (or --customers: CSV/Parquet with customer_id)
Outputs: data/processed/production/recommendations/
    part-NNNNN.parquet   customer_id, rank, article_id, score, from_* flags
    submission.csv       with --submission: customer_id,prediction (Kaggle format)

Customers are processed in batches so memory stays bounded; each customer's
result does not depend on the batch it is in.  Existing parts are kept, so an
interrupted run resumes where it stopped (--overwrite starts again).

Example (Colab, Drive mounted):
  HM_RECO_ROOT="/content/drive/MyDrive/H&M-Customer-Intelligence" \
  python scripts/generate_recommendations.py --submission
"""

from __future__ import annotations

import argparse
import math
import shutil
import sys
import time
from pathlib import Path

import duckdb

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from hm_reco.config import ProjectPaths  # noqa: E402
from hm_reco.data.sources import sql_literal  # noqa: E402
from hm_reco.engine import RecommendationEngine  # noqa: E402
from hm_reco.ranking.ranker import top_k  # noqa: E402

OUTPUT_COLUMNS = ["customer_id", "rank", "article_id", "score",
                  "from_popularity", "from_itemcf", "from_repurchase", "from_spc"]


def read_customer_ids(path: Path, limit: int | None) -> list[str]:
    # CSV columns are read as text so ids keep their exact form.
    source = (f"read_parquet({sql_literal(path)})" if path.suffix == ".parquet"
              else f"read_csv_auto({sql_literal(path)}, all_varchar = true)")
    query = f"SELECT DISTINCT CAST(customer_id AS VARCHAR) AS customer_id FROM {source} ORDER BY customer_id"
    if limit:
        query += f" LIMIT {int(limit)}"
    return [row[0] for row in duckdb.execute(query).fetchall()]


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--customers", type=Path, default=None, help="default: data/raw/customers.csv")
    parser.add_argument("--output", type=Path, default=None)
    parser.add_argument("--batch-size", type=int, default=20_000)
    parser.add_argument("--limit", type=int, default=None, help="first N customers only (quick run)")
    parser.add_argument("--submission", action="store_true", help="also write submission.csv")
    parser.add_argument("--overwrite", action="store_true")
    parser.add_argument("--memory-limit", default="6GB")
    parser.add_argument("--threads", type=int, default=4)
    args = parser.parse_args()

    paths = ProjectPaths.from_env()
    customers_path = args.customers or paths.customers_csv
    out = args.output or paths.production_dir / "recommendations"
    if not customers_path.exists():
        sys.exit(f"Missing input: {customers_path}")
    if args.overwrite and out.exists():
        shutil.rmtree(out)
    out.mkdir(parents=True, exist_ok=True)

    customer_ids = read_customer_ids(customers_path, args.limit)
    n_batches = math.ceil(len(customer_ids) / args.batch_size)
    print(f"customers: {len(customer_ids):,} | batches of {args.batch_size:,}: {n_batches}")

    engine = RecommendationEngine.from_artifacts()
    engine.con.execute(f"SET memory_limit = '{args.memory_limit}'")
    engine.con.execute(f"SET threads = {args.threads}")

    start = time.time()
    for batch_id in range(n_batches):
        part = out / f"part-{batch_id:05d}.parquet"
        if part.exists():
            continue
        batch = customer_ids[batch_id * args.batch_size:(batch_id + 1) * args.batch_size]
        recs = top_k(engine.score_customers(batch))[OUTPUT_COLUMNS]
        tmp = part.with_suffix(".tmp")
        recs.to_parquet(tmp, index=False)
        tmp.replace(part)  # a part exists only once it is complete
        print(f"batch {batch_id + 1}/{n_batches}: {recs['customer_id'].nunique():,} customers, "
              f"{time.time() - start:,.0f}s elapsed", flush=True)

    con = duckdb.connect()
    parts = sql_literal((out / "part-*.parquet").as_posix())
    n_customers, n_rows, n_short = con.execute(f"""
        SELECT COUNT(*), SUM(n), COUNT(*) FILTER (WHERE n < 12)
        FROM (SELECT customer_id, COUNT(*) AS n FROM read_parquet({parts}) GROUP BY customer_id)
    """).fetchone()
    print(f"done: {n_customers:,} customers, {n_rows:,} rows, {n_short:,} customers with fewer than 12")

    if args.submission:
        submission = out / "submission.csv"
        con.execute(f"""
            COPY (
                SELECT customer_id, STRING_AGG(article_id, ' ' ORDER BY rank) AS prediction
                FROM read_parquet({parts})
                GROUP BY customer_id
                ORDER BY customer_id
            ) TO {sql_literal(submission)} (HEADER, DELIMITER ',')
        """)
        print(f"submission: {submission}")


if __name__ == "__main__":
    main()
