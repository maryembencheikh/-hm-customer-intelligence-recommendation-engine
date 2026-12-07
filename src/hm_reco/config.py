"""Validated configuration of the H&M recommendation pipeline.

Every value in this module was recovered from the original Colab notebooks
(``notebooks/03_candidate_generation.ipynb``, ``04_training_data.ipynb``,
``05_model_training.ipynb``, ``07_production_pipeline.ipynb``).  The notebook
cell that defines each value is cited next to it.  Do not change these values
without re-validating the model: the LightGBM ranker was trained on candidates
and features produced with exactly these settings.
"""

from __future__ import annotations

import os
from dataclasses import dataclass
from pathlib import Path
from types import MappingProxyType

# ---------------------------------------------------------------------------
# Production cutoff and output size (07_production_pipeline, cells 2 and 5)
# ---------------------------------------------------------------------------
PRODUCTION_CUTOFF = "2020-09-22"  # inclusive: last day of transactions_train.csv
N_RECOMMENDATIONS = 12
MAX_CANDIDATES = 100

# ---------------------------------------------------------------------------
# Candidate fusion V2 (03_candidate_generation, cells 107-108; 07, cell 5)
# ---------------------------------------------------------------------------
STRATEGY_QUOTAS = MappingProxyType(
    {"popularity": 65, "itemcf": 15, "repurchase": 15, "spc": 5}
)
STRATEGY_PRIORITY = MappingProxyType(
    {"popularity": 1, "itemcf": 2, "repurchase": 3, "spc": 4}
)
STRATEGIES = ("popularity", "itemcf", "repurchase", "spc")

# ---------------------------------------------------------------------------
# Candidate source parameters (03_candidate_generation)
# ---------------------------------------------------------------------------
# Popularity, cell 51: purchases in [cutoff - 6 days, cutoff], top 100 articles,
# articles already bought by the customer are excluded.
POPULARITY_WINDOW_OFFSET_DAYS = 6
POPULARITY_TOP_K = 100

# Repurchase, cells 48 and 55: last purchased articles, top 100 by recency.
REPURCHASE_TOP_K = 100

# Same Product Code, cells 49-50: unseen variants of purchased product codes,
# top 10 per customer (the fusion then keeps at most 5).
SPC_TOP_K = 10

# Item-CF, cell 83.
ITEMCF_LOOKBACK_DAYS = 180
ITEMCF_MAX_SEEDS = 10
ITEMCF_MIN_COOCCURRENCE = 3
ITEMCF_MAX_NEIGHBORS = 30
ITEMCF_MAX_RECOMMENDATIONS = 100
ITEMCF_SEED_RANK_DECAY = 0.15  # score = SUM(similarity / (1 + 0.15 * (seed_rank - 1)))
ITEMCF_BATCH_SIZE = 500

# ---------------------------------------------------------------------------
# Ranker features (05_model_training, cell 16; model_metadata.json)
# The order is part of the model contract and must never change.
# ---------------------------------------------------------------------------
FEATURE_COLS: tuple[str, ...] = (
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
)

# Validated model facts (05_model_training, cells 20-22 and 29).
MODEL_BEST_ITERATION = 146
MODEL_VALIDATION_MAP12 = 0.031453  # custom MAP@12, validation week 2020-09-16..22
MODEL_FILENAME = "lightgbm_lambdarank.txt"
METADATA_FILENAME = "model_metadata.json"

# Historical temporal windows (04_training_data, cell 31). Used only to check
# parity against the historical artifacts, never for production.
TRAINING_WINDOWS = (
    {"name": "W1", "cutoff": "2020-08-04", "target_start": "2020-08-05", "target_end": "2020-08-11"},
    {"name": "W2", "cutoff": "2020-08-11", "target_start": "2020-08-12", "target_end": "2020-08-18"},
    {"name": "W3", "cutoff": "2020-08-18", "target_start": "2020-08-19", "target_end": "2020-08-25"},
    {"name": "W4", "cutoff": "2020-08-25", "target_start": "2020-08-26", "target_end": "2020-09-01"},
    {"name": "W5", "cutoff": "2020-09-01", "target_start": "2020-09-02", "target_end": "2020-09-08"},
    {"name": "W6", "cutoff": "2020-09-08", "target_start": "2020-09-09", "target_end": "2020-09-15"},
)
VALIDATION_WINDOW = {
    "name": "VALIDATION",
    "cutoff": "2020-09-15",
    "target_start": "2020-09-16",
    "target_end": "2020-09-22",
}


# ---------------------------------------------------------------------------
# Filesystem layout
# ---------------------------------------------------------------------------
@dataclass(frozen=True)
class ProjectPaths:
    """Locations of data and model files.

    The root defaults to the repository root. Set ``HM_RECO_ROOT`` to point at
    another copy of the project tree (for example the Google Drive folder
    ``/content/drive/MyDrive/H&M-Customer-Intelligence`` inside Colab, which
    has the same ``data/`` and ``models/`` layout).
    """

    root: Path

    @classmethod
    def from_env(cls) -> "ProjectPaths":
        default_root = Path(__file__).resolve().parents[2]
        return cls(Path(os.environ.get("HM_RECO_ROOT", default_root)).resolve())

    @property
    def raw_dir(self) -> Path:
        return self.root / "data" / "raw"

    @property
    def interim_dir(self) -> Path:
        return self.root / "data" / "interim"

    @property
    def production_dir(self) -> Path:
        return self.root / "data" / "processed" / "production"

    @property
    def models_dir(self) -> Path:
        return self.root / "models"

    @property
    def model_path(self) -> Path:
        return self.models_dir / MODEL_FILENAME

    @property
    def metadata_path(self) -> Path:
        return self.models_dir / METADATA_FILENAME

    @property
    def transactions_csv(self) -> Path:
        return self.raw_dir / "transactions_train.csv"

    @property
    def articles_csv(self) -> Path:
        return self.raw_dir / "articles.csv"

    @property
    def customers_csv(self) -> Path:
        return self.raw_dir / "customers.csv"
