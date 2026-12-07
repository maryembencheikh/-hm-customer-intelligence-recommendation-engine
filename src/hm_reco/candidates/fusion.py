"""Candidate fusion V2 (03_candidate_generation, cell 107; adopted in cell 108).

- Quotas per source (maximum, not guaranteed): popularity 65, itemcf 15,
  repurchase 15, spc 5, taken in each source's own rank order.
- Customer/article pairs are deduplicated; ``from_*`` flags keep every
  contributing source.
- ``primary_priority`` = best (lowest) source priority
  (popularity 1, itemcf 2, repurchase 3, spc 4); ``primary_rank`` = the rank
  inside that source.
- ``candidate_rank`` orders by primary_priority, primary_rank, article_id.
  With quotas summing to 100, a customer never has more than 100 candidates.

The output schema matches ``wN_v2_batch_*.parquet`` exactly.
"""

from __future__ import annotations

from collections.abc import Mapping

from hm_reco.config import STRATEGY_PRIORITY, STRATEGY_QUOTAS


def fusion_v2_sql(
    *,
    popularity: str,
    itemcf: str,
    repurchase: str,
    spc: str,
    quotas: Mapping[str, int] = STRATEGY_QUOTAS,
    priority: Mapping[str, int] = STRATEGY_PRIORITY,
) -> str:
    quota_case = "CASE source " + " ".join(
        f"WHEN '{name}' THEN {int(quotas[name])}" for name in ("popularity", "itemcf", "repurchase", "spc")
    ) + " END"
    return f"""
        WITH source_union AS (
            SELECT customer_id, article_id, 'popularity' AS source,
                   candidate_rank AS source_rank, {int(priority['popularity'])} AS priority
            FROM {popularity}

            UNION ALL

            SELECT customer_id, article_id, 'itemcf',
                   rank, {int(priority['itemcf'])}
            FROM {itemcf}

            UNION ALL

            SELECT customer_id, article_id, 'repurchase',
                   candidate_rank, {int(priority['repurchase'])}
            FROM {repurchase}

            UNION ALL

            SELECT customer_id, article_id, 'spc',
                   candidate_rank, {int(priority['spc'])}
            FROM {spc}
        ),
        deduplicated_source AS (
            SELECT *
            FROM source_union
            QUALIFY ROW_NUMBER() OVER (
                PARTITION BY customer_id, article_id, source
                ORDER BY source_rank
            ) = 1
        ),
        selected AS (
            SELECT *
            FROM deduplicated_source
            QUALIFY ROW_NUMBER() OVER (
                PARTITION BY customer_id, source
                ORDER BY source_rank, article_id
            ) <= {quota_case}
        ),
        fused AS (
            SELECT
                customer_id,
                article_id,
                MIN(priority) AS primary_priority,
                FIRST(source_rank ORDER BY priority, source_rank) AS primary_rank,
                MAX(CASE WHEN source = 'popularity' THEN 1 ELSE 0 END) AS from_popularity,
                MAX(CASE WHEN source = 'itemcf' THEN 1 ELSE 0 END) AS from_itemcf,
                MAX(CASE WHEN source = 'repurchase' THEN 1 ELSE 0 END) AS from_repurchase,
                MAX(CASE WHEN source = 'spc' THEN 1 ELSE 0 END) AS from_spc
            FROM selected
            GROUP BY customer_id, article_id
        )
        SELECT
            *,
            ROW_NUMBER() OVER (
                PARTITION BY customer_id
                ORDER BY primary_priority, primary_rank, article_id
            ) AS candidate_rank
        FROM fused
    """
