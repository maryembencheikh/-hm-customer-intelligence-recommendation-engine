"""Repurchase candidates (03_candidate_generation, cells 48 and 55).

The customer's previously purchased articles, most recent first
(ties broken by article_id), at most 100 per customer.  No lookback limit:
the whole history up to the cutoff is used.
"""

from __future__ import annotations

from hm_reco.config import REPURCHASE_TOP_K


def repurchase_candidates_sql(customers: str, history: str, top_k: int = REPURCHASE_TOP_K) -> str:
    return f"""
        SELECT
            customer_id,
            article_id,
            'repurchase' AS source,
            ROW_NUMBER() OVER (
                PARTITION BY customer_id
                ORDER BY last_purchase_date DESC, article_id
            ) AS candidate_rank,
            last_purchase_date
        FROM {history}
        WHERE customer_id IN (SELECT customer_id FROM {customers})
        QUALIFY candidate_rank <= {top_k}
    """
