"""Same Product Code candidates (03_candidate_generation, cells 49-50).

Seeds: every product_code the customer bought, dated by its most recent
purchase.  Candidates: the other articles (colour/size variants) of these
product codes that the customer never bought, ranked by the seed's recency
then article_id, at most 10 per customer.
"""

from __future__ import annotations

from hm_reco.config import SPC_TOP_K


def spc_seeds_sql(customers: str, history: str, article_catalog: str) -> str:
    """(customer_id, product_code, seed_last_purchase)."""
    return f"""
        SELECT
            h.customer_id,
            a.product_code,
            MAX(h.last_purchase_date) AS seed_last_purchase
        FROM {history} h
        INNER JOIN {customers} t
            ON h.customer_id = t.customer_id
        INNER JOIN {article_catalog} a
            ON h.article_id = a.article_id
        GROUP BY h.customer_id, a.product_code
    """


def spc_candidates_sql(seeds: str, history: str, article_catalog: str, top_k: int = SPC_TOP_K) -> str:
    return f"""
        WITH candidate_pool AS (
            SELECT
                s.customer_id,
                a.article_id,
                MAX(s.seed_last_purchase) AS seed_last_purchase
            FROM {seeds} s
            INNER JOIN {article_catalog} a
                ON s.product_code = a.product_code
            WHERE NOT EXISTS (
                SELECT 1
                FROM {history} h
                WHERE h.customer_id = s.customer_id
                  AND h.article_id = a.article_id
            )
            GROUP BY s.customer_id, a.article_id
        )
        SELECT
            customer_id,
            article_id,
            'spc' AS source,
            ROW_NUMBER() OVER (
                PARTITION BY customer_id
                ORDER BY seed_last_purchase DESC, article_id
            ) AS candidate_rank,
            seed_last_purchase
        FROM candidate_pool
        QUALIFY candidate_rank <= {top_k}
    """
