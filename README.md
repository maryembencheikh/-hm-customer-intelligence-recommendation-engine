# H&M Personalized Fashion Recommendation Engine

Personalized fashion recommendations built on the
[H&M Personalized Fashion Recommendations](https://www.kaggle.com/competitions/h-and-m-personalized-fashion-recommendations)
dataset (31.8M transactions, 1.37M customers, 105k articles).
For each customer, the engine returns 12 ranked articles and the reason each
one was suggested.

## How it works

```
purchase history (<= 2020-09-22)
        │
        ├── Popularity   top 100 of the last 7 days, already-bought articles excluded
        ├── Item-CF      co-purchase similarity from the customer's 10 latest purchases (180 days)
        ├── Repurchase   the customer's own recent articles
        └── SPC          unseen variants of product codes the customer bought
        │
        ▼
Fusion V2: quotas 65 / 15 / 15 / 5, priority Popularity → Item-CF → Repurchase → SPC,
           at most 100 unique candidates per customer
        │
        ▼
17 features (customer, article, customer-article activity windows)
        │
        ▼
LightGBM LambdaRank (146 trees) → top 12
```

| Validation (week 2020-09-16 → 22, 68,984 buyers) | MAP@12 |
|---|---:|
| Popularity only | 0.008353 |
| Fusion V2 order, no ranker | 0.008353 |
| **LightGBM LambdaRank** | **0.031453** |

Candidate recall@100 on the validation week: 12.44 %.

## Repository layout

```
notebooks/   exploration, temporal split, candidate generation, training data, model training
src/hm_reco/ reusable pipeline (SQL recovered from the notebooks)
  config.py          validated settings (cutoff, quotas, 17 feature names in order)
  candidates/        popularity, repurchase, spc, itemcf, fusion
  features/          the 17 ranker features
  ranking/           model loading with contract checks, top-k, MAP@12
  engine.py          RecommendationEngine: customer_id -> 12 articles + reasons
  explain.py         reasons derived from candidate sources
scripts/     build_production_artifacts.py, verify_model.py, check_parity.py
tests/       pytest suite (synthetic data, no download needed)
docs/        RECOVERY_AUDIT.md: what was recovered, what is still uncertain
```

## Setup

```bash
python -m venv .venv
.venv/Scripts/activate          # Windows; use `source .venv/bin/activate` elsewhere
pip install -e ".[dev]"
pytest
```

Data and model files are not versioned. Put them under `data/raw/` and
`models/`, or point `HM_RECO_ROOT` at a copy of the project tree that holds
them (for example the Google Drive folder inside Colab).

```bash
python scripts/verify_model.py
python scripts/check_parity.py --window VALIDATION --sample 2000 --map
python scripts/build_production_artifacts.py --itemcf-cohort last_week_buyers
```

```python
from hm_reco.engine import RecommendationEngine

engine = RecommendationEngine.from_artifacts()
engine.recommend("<customer_id>")
```

## Status

- Data science work (candidates, features, ranker): done in the notebooks.
- Reusable engine: ported and unit-tested. Parity with the historical
  artifacts has not been checked on the real data yet (see `docs/RECOVERY_AUDIT.md`).
- API (FastAPI), web app (Streamlit), deployment: not started.
