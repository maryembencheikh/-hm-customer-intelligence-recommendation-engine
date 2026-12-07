"""Construction and registration of the base relations used by the pipeline.

All functions operate on a DuckDB connection and on *relation names*
(tables or views).  The pipeline code never reads files directly, so the same
SQL runs on the full dataset, on a single customer, or on small synthetic
tables in the tests.

Base relations
--------------
``transactions``     (t_dat DATE, customer_id VARCHAR, article_id VARCHAR)
                     one row per purchase line, already limited to the cutoff.
``history``          (customer_id, article_id, last_purchase_date DATE)
                     one row per customer/article pair, cutoff-limited
                     (04_training_data, cell 12).
``article_catalog``  (article_id, product_code)
                     (02_temporal_split, cell 19).
"""

from __future__ import annotations

from pathlib import Path

import duckdb

PRODUCTION_ARTIFACTS = {
    "transactions": "transactions.parquet",
    "history": "history.parquet",
    "article_catalog": "article_catalog.parquet",
    "popular_articles": "popular_articles.parquet",
    "itemcf_neighbors": "itemcf_neighbors.parquet",
}


def sql_literal(value: str | Path) -> str:
    """Return ``value`` as a single-quoted SQL string literal."""
    text = value.as_posix() if isinstance(value, Path) else str(value)
    return "'" + text.replace("'", "''") + "'"


def transactions_from_csv_sql(csv_path: str | Path, cutoff: str) -> str:
    """Purchase lines up to ``cutoff`` (inclusive) from ``transactions_train.csv``.

    Column types are forced as in 04_training_data, cell 32, so that
    ``article_id`` keeps its leading zero.
    """
    return f"""
        SELECT
            CAST(t_dat AS DATE) AS t_dat,
            customer_id,
            article_id
        FROM read_csv(
            {sql_literal(csv_path)},
            header = true,
            columns = {{
                't_dat': 'DATE',
                'customer_id': 'VARCHAR',
                'article_id': 'VARCHAR',
                'price': 'DOUBLE',
                'sales_channel_id': 'BIGINT'
            }}
        )
        WHERE CAST(t_dat AS DATE) <= DATE '{cutoff}'
    """


def history_sql(transactions: str, cutoff: str) -> str:
    """Customer/article history with last purchase date (04_training_data, cell 12)."""
    return f"""
        SELECT
            customer_id,
            article_id,
            MAX(t_dat) AS last_purchase_date
        FROM {transactions}
        WHERE t_dat <= DATE '{cutoff}'
        GROUP BY customer_id, article_id
    """


def article_catalog_sql(articles_csv: str | Path) -> str:
    """article_id -> product_code mapping (02_temporal_split, cell 19)."""
    return f"""
        SELECT DISTINCT
            article_id,
            product_code
        FROM read_csv_auto(
            {sql_literal(articles_csv)},
            types = {{'article_id': 'VARCHAR', 'product_code': 'VARCHAR'}}
        )
        WHERE article_id IS NOT NULL
          AND product_code IS NOT NULL
    """


def copy_to_parquet(con: duckdb.DuckDBPyConnection, query: str, output: Path) -> None:
    """Write ``query`` to ``output`` atomically (temporary file then rename),
    following the notebooks' ``.tmp.parquet`` + ``os.replace`` pattern."""
    output.parent.mkdir(parents=True, exist_ok=True)
    temp = output.with_suffix(".tmp.parquet")
    if temp.exists():
        temp.unlink()
    con.execute(f"COPY ({query}) TO {sql_literal(temp)} (FORMAT PARQUET, COMPRESSION ZSTD)")
    temp.replace(output)


def register_parquet_views(
    con: duckdb.DuckDBPyConnection,
    artifacts_dir: Path,
    names: dict[str, str] | None = None,
) -> None:
    """Create one view per production artifact found in ``artifacts_dir``.

    Raises ``FileNotFoundError`` listing every missing file instead of failing
    later inside a query.
    """
    names = dict(PRODUCTION_ARTIFACTS if names is None else names)
    missing = [str(artifacts_dir / f) for f in names.values() if not (artifacts_dir / f).exists()]
    if missing:
        raise FileNotFoundError(
            "Missing production artifacts (run scripts/build_production_artifacts.py): "
            + ", ".join(missing)
        )
    for view, filename in names.items():
        con.execute(
            f"CREATE OR REPLACE VIEW {view} AS "
            f"SELECT * FROM read_parquet({sql_literal(artifacts_dir / filename)})"
        )
