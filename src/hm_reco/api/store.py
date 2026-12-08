"""Read-only access to the precomputed recommendations (DuckDB over Parquet).

The Parquet parts are loaded once into an in-memory DuckDB table indexed on
customer_id, so each request is a point lookup and never re-reads the files.
"""

from __future__ import annotations

from pathlib import Path

import duckdb

from hm_reco.data.sources import sql_literal

REQUIRED_COLUMNS = (
    "customer_id", "rank", "article_id", "score",
    "from_popularity", "from_itemcf", "from_repurchase", "from_spc",
)
SOURCE_FLAGS = REQUIRED_COLUMNS[4:]


class DataUnavailable(RuntimeError):
    """The recommendation files are missing or unreadable."""


class RecommendationStore:
    def __init__(self, directory: Path) -> None:
        if not any(directory.glob("part-*.parquet")):
            raise DataUnavailable(f"no part-*.parquet file in {directory}")
        parts = sql_literal((directory / "part-*.parquet").as_posix())
        self._con = duckdb.connect()
        try:
            columns = {row[0] for row in self._con.execute(f"DESCRIBE SELECT * FROM read_parquet({parts})").fetchall()}
            missing = [c for c in REQUIRED_COLUMNS if c not in columns]
            if missing:
                raise DataUnavailable(f"missing columns in {directory}: {', '.join(missing)}")
            # Flags are stored as 0/1 numbers; NULL means "not from this source".
            flags = ", ".join(f"COALESCE({c}, 0) <> 0 AS {c}" for c in SOURCE_FLAGS)
            self._con.execute(f"""
                CREATE TABLE recommendations AS
                SELECT CAST(customer_id AS VARCHAR) AS customer_id,
                       CAST(rank AS INTEGER) AS rank,
                       CAST(article_id AS VARCHAR) AS article_id,
                       CAST(score AS DOUBLE) AS score,
                       {flags}
                FROM read_parquet({parts})
            """)
            self._con.execute("CREATE INDEX recommendations_customer ON recommendations (customer_id)")
            self.n_customers, self.n_rows = self._con.execute(
                "SELECT COUNT(DISTINCT customer_id), COUNT(*) FROM recommendations"
            ).fetchone()
        except duckdb.Error as exc:
            self._con.close()
            raise DataUnavailable(f"cannot read {directory}: {exc}") from exc

    def get(self, customer_id: str) -> list[dict]:
        """Recommendations of one customer ordered by rank ([] if unknown)."""
        # One cursor per call: a DuckDB connection must not be shared across threads.
        cur = self._con.cursor()
        try:
            cur.execute(
                f"SELECT rank, article_id, score, {', '.join(SOURCE_FLAGS)} "
                "FROM recommendations WHERE customer_id = ? ORDER BY rank",
                [customer_id],
            )
            names = [d[0] for d in cur.description]
            return [dict(zip(names, row)) for row in cur.fetchall()]
        finally:
            cur.close()

    def close(self) -> None:
        self._con.close()
