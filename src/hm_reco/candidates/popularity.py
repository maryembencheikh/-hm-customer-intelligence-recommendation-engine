"""Recent-popularity candidates (03_candidate_generation, cell 51).

1. The 100 most purchased articles over the 7 days ending at the cutoff
   (``t_dat BETWEEN cutoff - 6 days AND cutoff``), ties broken by article_id.
2. Every customer receives these articles, except the ones already present in
   their purchase history.  ``candidate_rank`` stays the *global* popularity
   rank (gaps remain after the exclusion), exactly as in training.
"""

from __future__ import annotations

from hm_reco.config import POPULARITY_TOP_K, POPULARITY_WINDOW_OFFSET_DAYS


def popular_articles_sql(
    transactions: str,
    cutoff: str,
    top_k: int = POPULARITY_TOP_K,
    window_offset_days: int = POPULARITY_WINDOW_OFFSET_DAYS,
) -> str:
    """Global top-``top_k`` articles: (article_id, purchase_count, candidate_rank)."""
    return f"""
        WITH popular_articles AS (
            SELECT
                article_id,
                COUNT(*) AS purchase_count
            FROM {transactions}
            WHERE t_dat BETWEEN
                DATE '{cutoff}' - INTERVAL {window_offset_days} DAY
                AND DATE '{cutoff}'
            GROUP BY article_id
            ORDER BY purchase_count DESC, article_id
            LIMIT {top_k}
        )
        SELECT
            article_id,
            purchase_count,
            ROW_NUMBER() OVER (
                ORDER BY purchase_count DESC, article_id
            ) AS candidate_rank
        FROM popular_articles
    """


def popularity_candidates_sql(customers: str, popular_articles: str, history: str) -> str:
    """Per-customer popularity candidates, already-bought articles excluded."""
    return f"""
        SELECT
            t.customer_id,
            p.article_id,
            'popularity' AS source,
            p.candidate_rank,
            p.purchase_count
        FROM {customers} t
        CROSS JOIN {popular_articles} p
        WHERE NOT EXISTS (
            SELECT 1
            FROM {history} h
            WHERE h.customer_id = t.customer_id
              AND h.article_id = p.article_id
        )
    """
