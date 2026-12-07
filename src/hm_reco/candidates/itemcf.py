"""Item-based collaborative filtering (03_candidate_generation, cell 83).

Two stages:

1. **Neighbours** (computed once per cutoff and *cohort*):
   - interactions: customer/article pairs of the cohort whose last purchase is
     within 180 days of the cutoff;
   - co-occurrence: number of cohort customers who bought both articles,
     pairs kept when it is >= 3;
   - similarity: ``co_count / sqrt(freq_a * freq_b)``, where ``freq`` is the
     number of cohort customers who bought the article;
   - 30 best neighbours per seed article.

2. **Scoring** (per customer):
   - seeds: the customer's 10 most recently purchased articles within the
     180-day lookback (``seed_rank`` 1..10);
   - ``score = SUM(similarity / (1 + 0.15 * (seed_rank - 1)))`` over seeds;
   - articles already bought (whole history) are excluded;
   - top 100 by score, ties broken by article_id.

Cohort: in training the cohort was the window's *target customers* (those who
bought during the target week).  Production has no target week, so the cohort
must be chosen explicitly: see ``docs/RECOVERY_AUDIT.md``.

Only deliberate difference from the notebook: neighbours with equal
similarity are ordered by ``candidate_article``.  The notebook's
``ORDER BY similarity DESC`` left that order undefined, so the cut at 30 was
not reproducible run to run.  Any order is one the notebook could have
produced; fixing one makes the output deterministic.
"""

from __future__ import annotations

import math

import duckdb

from hm_reco.config import (
    ITEMCF_BATCH_SIZE,
    ITEMCF_LOOKBACK_DAYS,
    ITEMCF_MAX_NEIGHBORS,
    ITEMCF_MAX_RECOMMENDATIONS,
    ITEMCF_MAX_SEEDS,
    ITEMCF_MIN_COOCCURRENCE,
    ITEMCF_SEED_RANK_DECAY,
)


def itemcf_interactions_sql(
    history: str, cohort: str, cutoff: str, lookback_days: int = ITEMCF_LOOKBACK_DAYS
) -> str:
    """(customer_id, article_id) of the cohort within the lookback window."""
    return f"""
        SELECT h.customer_id, h.article_id
        FROM {history} h
        INNER JOIN (SELECT DISTINCT customer_id FROM {cohort}) t USING (customer_id)
        WHERE h.last_purchase_date >= DATE '{cutoff}' - INTERVAL '{lookback_days}' DAY
    """


def build_itemcf_neighbors(
    con: duckdb.DuckDBPyConnection,
    *,
    history: str,
    cohort: str,
    cutoff: str,
    output: str,
    batch_size: int = ITEMCF_BATCH_SIZE,
    lookback_days: int = ITEMCF_LOOKBACK_DAYS,
    min_cooccurrence: int = ITEMCF_MIN_COOCCURRENCE,
    max_neighbors: int = ITEMCF_MAX_NEIGHBORS,
    progress: bool = False,
) -> None:
    """Create table ``output`` (seed_article, candidate_article, similarity).

    Co-occurrences are counted per batch of customers and summed, as in the
    notebook; the batch size changes memory use, not the result.
    """
    con.execute(
        "CREATE OR REPLACE TEMP TABLE _itemcf_hist AS "
        + itemcf_interactions_sql(history, cohort, cutoff, lookback_days)
    )
    con.execute(f"""
        CREATE OR REPLACE TEMP TABLE _itemcf_users AS
        SELECT
            customer_id,
            CAST(FLOOR((ROW_NUMBER() OVER (ORDER BY customer_id) - 1) / {batch_size}) AS INTEGER)
                AS batch_id
        FROM (SELECT DISTINCT customer_id FROM _itemcf_hist)
    """)
    n_users = con.execute("SELECT COUNT(*) FROM _itemcf_users").fetchone()[0]
    n_batches = math.ceil(n_users / batch_size) if n_users else 0

    con.execute("""
        CREATE OR REPLACE TEMP TABLE _itemcf_pair_parts (
            item_a VARCHAR, item_b VARCHAR, co_count BIGINT
        )
    """)
    for batch_id in range(n_batches):
        con.execute(f"""
            INSERT INTO _itemcf_pair_parts
            WITH batch_articles AS MATERIALIZED (
                SELECT h.customer_id, h.article_id
                FROM _itemcf_hist h
                INNER JOIN _itemcf_users b ON h.customer_id = b.customer_id
                WHERE b.batch_id = {batch_id}
            )
            SELECT
                a.article_id AS item_a,
                b.article_id AS item_b,
                COUNT(*) AS co_count
            FROM batch_articles a
            INNER JOIN batch_articles b
                ON a.customer_id = b.customer_id
                AND a.article_id < b.article_id
            GROUP BY item_a, item_b
        """)
        if progress and ((batch_id + 1) % 50 == 0 or batch_id == n_batches - 1):
            print(f"  Item-CF co-occurrences: {batch_id + 1}/{n_batches}")

    con.execute(f"""
        CREATE OR REPLACE TEMP TABLE _itemcf_pairs AS
        SELECT item_a, item_b, SUM(co_count) AS co_count
        FROM _itemcf_pair_parts
        GROUP BY item_a, item_b
        HAVING SUM(co_count) >= {min_cooccurrence}
    """)
    con.execute("""
        CREATE OR REPLACE TEMP TABLE _itemcf_freq AS
        SELECT article_id, COUNT(*) AS item_frequency
        FROM _itemcf_hist
        GROUP BY article_id
    """)
    con.execute(f"""
        CREATE OR REPLACE TABLE {output} AS
        WITH scored AS (
            SELECT
                p.item_a AS seed_article,
                p.item_b AS candidate_article,
                p.co_count / SQRT(
                    CAST(fa.item_frequency AS DOUBLE) *
                    CAST(fb.item_frequency AS DOUBLE)
                ) AS similarity
            FROM _itemcf_pairs p
            INNER JOIN _itemcf_freq fa ON p.item_a = fa.article_id
            INNER JOIN _itemcf_freq fb ON p.item_b = fb.article_id

            UNION ALL

            SELECT
                p.item_b AS seed_article,
                p.item_a AS candidate_article,
                p.co_count / SQRT(
                    CAST(fa.item_frequency AS DOUBLE) *
                    CAST(fb.item_frequency AS DOUBLE)
                ) AS similarity
            FROM _itemcf_pairs p
            INNER JOIN _itemcf_freq fa ON p.item_a = fa.article_id
            INNER JOIN _itemcf_freq fb ON p.item_b = fb.article_id
        )
        SELECT seed_article, candidate_article, similarity
        FROM scored
        QUALIFY ROW_NUMBER() OVER (
            PARTITION BY seed_article
            ORDER BY similarity DESC, candidate_article
        ) <= {max_neighbors}
    """)
    for table in ("_itemcf_hist", "_itemcf_users", "_itemcf_pair_parts", "_itemcf_pairs", "_itemcf_freq"):
        con.execute(f"DROP TABLE IF EXISTS {table}")


def itemcf_seeds_sql(
    customers: str,
    history: str,
    cutoff: str,
    lookback_days: int = ITEMCF_LOOKBACK_DAYS,
    max_seeds: int = ITEMCF_MAX_SEEDS,
) -> str:
    """(customer_id, seed_article, last_purchase_date, seed_rank)."""
    return f"""
        SELECT
            customer_id,
            article_id AS seed_article,
            last_purchase_date,
            ROW_NUMBER() OVER (
                PARTITION BY customer_id
                ORDER BY last_purchase_date DESC, article_id
            ) AS seed_rank
        FROM {history}
        WHERE customer_id IN (SELECT customer_id FROM {customers})
          AND last_purchase_date >= DATE '{cutoff}' - INTERVAL '{lookback_days}' DAY
        QUALIFY seed_rank <= {max_seeds}
    """


def itemcf_candidates_sql(
    seeds: str,
    neighbors: str,
    history: str,
    decay: float = ITEMCF_SEED_RANK_DECAY,
    max_recommendations: int = ITEMCF_MAX_RECOMMENDATIONS,
) -> str:
    """(customer_id, article_id, score, rank): column names as in ``wN_itemcf.parquet``."""
    return f"""
        WITH candidate_scores AS (
            SELECT
                s.customer_id,
                n.candidate_article AS article_id,
                SUM(n.similarity / (1.0 + {decay} * (s.seed_rank - 1))) AS score
            FROM {seeds} s
            INNER JOIN {neighbors} n
                ON s.seed_article = n.seed_article
            GROUP BY s.customer_id, n.candidate_article
        ),
        seen AS (
            SELECT h.customer_id, h.article_id
            FROM {history} h
            WHERE h.customer_id IN (SELECT DISTINCT customer_id FROM {seeds})
        ),
        unseen AS (
            SELECT c.*
            FROM candidate_scores c
            ANTI JOIN seen h
                ON c.customer_id = h.customer_id
                AND c.article_id = h.article_id
        )
        SELECT
            customer_id,
            article_id,
            score,
            ROW_NUMBER() OVER (
                PARTITION BY customer_id
                ORDER BY score DESC, article_id
            ) AS rank
        FROM unseen
        QUALIFY rank <= {max_recommendations}
    """
