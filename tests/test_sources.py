"""Raw-file readers, atomic Parquet writes and artifact registration."""

from __future__ import annotations

import pytest

from hm_reco.data.sources import (
    PRODUCTION_ARTIFACTS,
    article_catalog_sql,
    copy_to_parquet,
    history_sql,
    register_parquet_views,
    sql_literal,
    transactions_from_csv_sql,
)


def test_sql_literal_escapes_quotes(tmp_path):
    assert sql_literal("H&M's") == "'H&M''s'"
    assert sql_literal(tmp_path / "a.parquet").startswith("'") and "\\" not in sql_literal(tmp_path)


def test_transactions_csv_keeps_leading_zeros_and_cutoff(con, tmp_path):
    csv = tmp_path / "transactions_train.csv"
    csv.write_text(
        "t_dat,customer_id,article_id,price,sales_channel_id\n"
        "2020-09-21,c1,0706016001,0.05,2\n"
        "2020-09-22,c1,0706016001,0.05,2\n"
        "2020-09-23,c1,0108775015,0.01,1\n"
    )
    con.execute("CREATE TABLE transactions AS " + transactions_from_csv_sql(csv, "2020-09-22"))
    got = con.execute("SELECT t_dat::VARCHAR, customer_id, article_id FROM transactions ORDER BY 1").fetchall()
    assert got == [("2020-09-21", "c1", "0706016001"), ("2020-09-22", "c1", "0706016001")]

    hist = con.execute(history_sql("transactions", "2020-09-22")).fetchall()
    assert [(c, a, str(d)) for c, a, d in hist] == [("c1", "0706016001", "2020-09-22")]


def test_article_catalog_distinct_and_not_null(con, tmp_path):
    csv = tmp_path / "articles.csv"
    csv.write_text(
        "article_id,product_code,prod_name\n"
        "0108775015,0108775,Strap top\n"
        "0108775044,0108775,Strap top\n"
        "0108775044,0108775,Strap top\n"
        "0110065001,,No code\n"
    )
    got = con.execute(article_catalog_sql(csv) + " ORDER BY 1").fetchall()
    assert got == [("0108775015", "0108775"), ("0108775044", "0108775")]


def test_copy_to_parquet_and_register_views(con, tmp_path):
    for name, filename in PRODUCTION_ARTIFACTS.items():
        copy_to_parquet(con, f"SELECT '{name}' AS what", tmp_path / filename)
    assert not list(tmp_path.glob("*.tmp.parquet"))
    register_parquet_views(con, tmp_path)
    assert con.execute("SELECT what FROM itemcf_neighbors").fetchone() == ("itemcf_neighbors",)


def test_register_reports_all_missing_files(con, tmp_path):
    with pytest.raises(FileNotFoundError) as exc:
        register_parquet_views(con, tmp_path)
    for filename in PRODUCTION_ARTIFACTS.values():
        assert filename in str(exc.value)
