"""Human-readable reasons attached to each recommendation.

The reasons describe **why an article entered the candidate set** (the
``from_*`` flags kept by fusion V2).  They do not explain the LightGBM score:
the ranker orders candidates, it does not choose sources.
"""

from __future__ import annotations

from collections.abc import Mapping
from typing import Any

# Order = fusion priority (popularity 1 -> spc 4).
REASONS: tuple[tuple[str, str, str], ...] = (
    ("from_popularity", "trending", "Among the 100 best-selling articles of the last 7 days"),
    ("from_itemcf", "bought_together", "Often bought by customers who bought your recent purchases"),
    ("from_repurchase", "buy_again", "You bought this article before"),
    ("from_spc", "same_product", "Another variant of a product you bought"),
)

PRIMARY_SOURCE_BY_PRIORITY = {1: "popularity", 2: "itemcf", 3: "repurchase", 4: "spc"}


def explain(row: Mapping[str, Any]) -> dict[str, Any]:
    """Return ``{"primary_source": ..., "reasons": [{"code", "message"}, ...]}``."""
    reasons = [
        {"code": code, "message": message}
        for flag, code, message in REASONS
        if row.get(flag) is not None and int(row[flag]) == 1
    ]
    priority = row.get("primary_priority")
    primary = PRIMARY_SOURCE_BY_PRIORITY.get(int(priority)) if priority is not None else None
    return {"primary_source": primary, "reasons": reasons}
