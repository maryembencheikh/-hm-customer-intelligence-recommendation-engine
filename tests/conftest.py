from __future__ import annotations

import duckdb
import pandas as pd
import pytest


def load(con: duckdb.DuckDBPyConnection, name: str, rows: list[dict], dtypes: dict[str, str] | None = None) -> None:
    """Create table ``name`` from a list of dicts (column types via ``dtypes``)."""
    df = pd.DataFrame(rows, columns=list(dtypes) if dtypes else None)
    if df.empty and dtypes:
        # DuckDB cannot infer types from an empty object frame: give it strings.
        df = df.astype("string")
    con.register("_tmp_df", df)
    if dtypes:
        cols = ", ".join(f"CAST({c} AS {t}) AS {c}" for c, t in dtypes.items())
    else:
        cols = "*"
    con.execute(f"CREATE OR REPLACE TABLE {name} AS SELECT {cols} FROM _tmp_df")
    con.unregister("_tmp_df")


TX_TYPES = {"t_dat": "DATE", "customer_id": "VARCHAR", "article_id": "VARCHAR"}
HIST_TYPES = {"customer_id": "VARCHAR", "article_id": "VARCHAR", "last_purchase_date": "DATE"}


@pytest.fixture
def con():
    c = duckdb.connect()
    yield c
    c.close()


def customers(con: duckdb.DuckDBPyConnection, ids: list[str], name: str = "customers") -> None:
    load(con, name, [{"customer_id": i} for i in ids], {"customer_id": "VARCHAR"})
