"""Ranker features (04_training_data, cells 36, 38 and 50).

The SQL is the notebooks' query.  Time windows are inclusive on both ends
(``BETWEEN cutoff - N days AND cutoff``), as in training.

- customer_purchases_30d / _90d, customer_unique_articles_90d:
  purchase lines of the customer in the last 30 / 90 days.
- article_purchases_7d / _30d / _90d, article_unique_customers_30d:
  purchase lines of the article (all customers) in the last 7 / 30 / 90 days.
- pair_purchases_365d: purchase lines of the customer/article pair in 365 days.
- pair_days_since_last_purchase: days between the last purchase of the pair
  (within 365 days) and the cutoff; **NULL when never bought**.  LightGBM was
  trained with these NULLs as NaN (05_model_training, cell 16), so they must
  not be replaced by 0.
- pair_previously_purchased: 1 if pair_purchases_365d > 0.

Counts are on purchase *lines* (several identical lines count several times),
exactly as in training.

The only change from the notebook: ``customer_features`` is computed only for
the customers present in ``candidates``.  It is grouped per customer, so
restricting the input changes no value.
"""

from __future__ import annotations

from hm_reco.config import FEATURE_COLS


def article_features_sql(transactions: str, cutoff: str) -> str:
    """Article-level features (independent of the customer)."""
    return f"""
        SELECT
            article_id,
            COUNT(*) FILTER (
                WHERE t_dat >= DATE '{cutoff}' - INTERVAL 7 DAY
            ) AS article_purchases_7d,
            COUNT(*) FILTER (
                WHERE t_dat >= DATE '{cutoff}' - INTERVAL 30 DAY
            ) AS article_purchases_30d,
            COUNT(*) AS article_purchases_90d,
            COUNT(DISTINCT customer_id) FILTER (
                WHERE t_dat >= DATE '{cutoff}' - INTERVAL 30 DAY
            ) AS article_unique_customers_30d
        FROM {transactions}
        WHERE t_dat BETWEEN DATE '{cutoff}' - INTERVAL 90 DAY AND DATE '{cutoff}'
        GROUP BY article_id
    """


def features_sql(
    candidates: str,
    transactions: str,
    cutoff: str,
    article_features: str | None = None,
) -> str:
    """Candidates (fusion V2 output) + the 10 behavioural features.

    ``article_features`` may name a precomputed relation built with
    :func:`article_features_sql` for the same ``transactions`` and ``cutoff``.
    Otherwise it is computed inline.
    """
    article_cte = (
        f"SELECT * FROM {article_features}"
        if article_features
        else article_features_sql(transactions, cutoff)
    )
    return f"""
        WITH candidates AS (
            SELECT * FROM {candidates}
        ),

        customer_history_90d AS (
            SELECT customer_id, article_id, t_dat
            FROM {transactions}
            WHERE t_dat BETWEEN
                DATE '{cutoff}' - INTERVAL 90 DAY
                AND DATE '{cutoff}'
              AND customer_id IN (SELECT DISTINCT customer_id FROM candidates)
        ),

        customer_features AS (
            SELECT
                customer_id,
                COUNT(*) FILTER (
                    WHERE t_dat >= DATE '{cutoff}' - INTERVAL 30 DAY
                ) AS customer_purchases_30d,
                COUNT(*) AS customer_purchases_90d,
                COUNT(DISTINCT article_id) AS customer_unique_articles_90d
            FROM customer_history_90d
            GROUP BY customer_id
        ),

        article_features AS (
            {article_cte}
        ),

        pair_features AS (
            SELECT
                c.customer_id,
                c.article_id,
                COUNT(t.article_id) AS pair_purchases_365d,
                MAX(t.t_dat) AS pair_last_purchase_date,
                DATE_DIFF(
                    'day',
                    MAX(t.t_dat),
                    DATE '{cutoff}'
                ) AS pair_days_since_last_purchase
            FROM candidates c
            LEFT JOIN {transactions} t
                ON c.customer_id = t.customer_id
                AND c.article_id = t.article_id
                AND t.t_dat BETWEEN
                    DATE '{cutoff}' - INTERVAL 365 DAY
                    AND DATE '{cutoff}'
            GROUP BY c.customer_id, c.article_id
        )

        SELECT
            c.*,

            COALESCE(cf.customer_purchases_30d, 0) AS customer_purchases_30d,
            COALESCE(cf.customer_purchases_90d, 0) AS customer_purchases_90d,
            COALESCE(cf.customer_unique_articles_90d, 0) AS customer_unique_articles_90d,

            COALESCE(af.article_purchases_7d, 0) AS article_purchases_7d,
            COALESCE(af.article_purchases_30d, 0) AS article_purchases_30d,
            COALESCE(af.article_purchases_90d, 0) AS article_purchases_90d,
            COALESCE(af.article_unique_customers_30d, 0) AS article_unique_customers_30d,

            COALESCE(pf.pair_purchases_365d, 0) AS pair_purchases_365d,
            pf.pair_days_since_last_purchase,
            CASE
                WHEN pf.pair_purchases_365d > 0 THEN 1
                ELSE 0
            END AS pair_previously_purchased

        FROM candidates c
        LEFT JOIN customer_features cf
            ON c.customer_id = cf.customer_id
        LEFT JOIN article_features af
            ON c.article_id = af.article_id
        LEFT JOIN pair_features pf
            ON c.customer_id = pf.customer_id
            AND c.article_id = pf.article_id
    """


def model_input_sql(features: str) -> str:
    """Cast the 17 features to FLOAT in model order (05_model_training, cell 16).

    NULL becomes NaN once fetched into numpy, as in training.
    """
    casts = ",\n            ".join(f"CAST({col} AS FLOAT) AS {col}" for col in FEATURE_COLS)
    return f"""
        SELECT
            customer_id,
            article_id,
            {casts}
        FROM {features}
    """
