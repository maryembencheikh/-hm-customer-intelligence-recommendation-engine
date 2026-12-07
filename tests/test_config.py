from hm_reco import config

# Literal copy of feature_cols from 05_model_training (cell 16) and of the
# model_metadata.json printed in 07_production_pipeline (cell 4).
NOTEBOOK_FEATURE_COLS = [
    "primary_priority",
    "primary_rank",
    "from_popularity",
    "from_itemcf",
    "from_repurchase",
    "from_spc",
    "candidate_rank",
    "customer_purchases_30d",
    "customer_purchases_90d",
    "customer_unique_articles_90d",
    "article_purchases_7d",
    "article_purchases_30d",
    "article_purchases_90d",
    "article_unique_customers_30d",
    "pair_purchases_365d",
    "pair_days_since_last_purchase",
    "pair_previously_purchased",
]


def test_feature_contract_matches_notebooks():
    assert list(config.FEATURE_COLS) == NOTEBOOK_FEATURE_COLS
    assert len(config.FEATURE_COLS) == 17


def test_fusion_v2_settings():
    assert dict(config.STRATEGY_QUOTAS) == {"popularity": 65, "itemcf": 15, "repurchase": 15, "spc": 5}
    assert sum(config.STRATEGY_QUOTAS.values()) == config.MAX_CANDIDATES == 100
    assert dict(config.STRATEGY_PRIORITY) == {"popularity": 1, "itemcf": 2, "repurchase": 3, "spc": 4}


def test_production_and_model_facts():
    assert config.PRODUCTION_CUTOFF == "2020-09-22"
    assert config.N_RECOMMENDATIONS == 12
    assert config.MODEL_BEST_ITERATION == 146
    assert config.MODEL_VALIDATION_MAP12 == 0.031453


def test_settings_are_read_only():
    import pytest

    with pytest.raises(TypeError):
        config.STRATEGY_QUOTAS["spc"] = 10  # type: ignore[index]
