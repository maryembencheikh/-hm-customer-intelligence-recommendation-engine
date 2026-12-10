# H&M Customer Intelligence & Recommendation Engine

[![Python](https://img.shields.io/badge/python-%E2%89%A53.10-3776AB?logo=python&logoColor=white)](pyproject.toml)
[![LightGBM](https://img.shields.io/badge/LightGBM-LambdaRank-9ACD32)](https://lightgbm.readthedocs.io/)
[![DuckDB](https://img.shields.io/badge/DuckDB-SQL%20pipeline-FFF000?logo=duckdb&logoColor=black)](https://duckdb.org/)
[![FastAPI](https://img.shields.io/badge/FastAPI-serving-009688?logo=fastapi&logoColor=white)](src/hm_reco/api/app.py)
[![Streamlit](https://img.shields.io/badge/Streamlit-demo-FF4B4B?logo=streamlit&logoColor=white)](src/hm_reco/ui/streamlit_app.py)
[![Docker](https://img.shields.io/badge/Docker-compose%20%7C%20Render-2496ED?logo=docker&logoColor=white)](compose.yaml)
[![Tests](https://img.shields.io/badge/tests-pytest-0A9EDC?logo=pytest&logoColor=white)](tests/)
[![Kaggle](https://img.shields.io/badge/data-Kaggle%20H%26M%20competition-20BEFF?logo=kaggle&logoColor=white)](https://www.kaggle.com/competitions/h-and-m-personalized-fashion-recommendations)

A two-stage recommender system for fashion retail. For each customer, it
returns the 12 articles they are most likely to buy next, and records which
candidate sources proposed each one.

**Headline result:** MAP@12 = **0.031453** on a held-out week, **3.8×** the
popularity baseline (0.008353). Details are in
[Evaluation](#model-evaluation-and-results).

> **Two separate systems live in this repository.**
>
> | | Experimental engine | Public demo |
> |---|---|---|
> | Data | H&M Kaggle dataset (private, never versioned) | Synthetic data generated from a fixed seed |
> | Model | LightGBM LambdaRank trained on that dataset | None: scores and sources are generated |
> | Where it runs | Google Colab and the author's machine (private) | Render (API) and Streamlit Community Cloud (UI), public |
> | API mode | `HM_RECO_MODE=production` | `HM_RECO_MODE=demo` |

## Live demo

| Service | URL |
|---|---|
| Streamlit UI (Streamlit Community Cloud) | **<https://hwzqfefqdzwpbiasqpzdfd.streamlit.app/>** |
| FastAPI, demo mode (Render) | **<https://hm-reco-demo-api.onrender.com>** |

The demo serves 500 fictitious customers and 6,000 precomputed
recommendations. You can call the API directly:

| Request | Result |
|---|---|
| [`GET /health`](https://hm-reco-demo-api.onrender.com/health) | `{"status": "ok", "mode": "demo", "customers": 500, "recommendations": 6000, …}` |
| [`GET /recommendations/DEMO-C0001`](https://hm-reco-demo-api.onrender.com/recommendations/DEMO-C0001) | 12 synthetic recommendations |
| [`GET /recommendations/DEMO-C9999`](https://hm-reco-demo-api.onrender.com/recommendations/DEMO-C9999) | `404`, unknown customer |
| [`GET /docs`](https://hm-reco-demo-api.onrender.com/docs) | Interactive OpenAPI documentation |

Both services run on free plans. The API sleeps after 15 minutes without
traffic, so the first request after a pause can be slow. The UI shows a
"waking up" message instead of an error.

## Business problem and objectives

The project uses the
[H&M Personalized Fashion Recommendations](https://www.kaggle.com/competitions/h-and-m-personalized-fashion-recommendations)
dataset: **31,788,324** transaction lines from 2018-09-20 to 2020-09-22,
**1,371,980** customers (1,362,281 with at least one purchase) and
**105,542** articles (104,547 ever purchased). The task is to predict, for
each customer, the 12 articles they will buy in the following week.

Three properties of the data shape the design:

- **Sparse interactions.** The customer-article matrix is 0.019 % dense, so
  pure collaborative filtering has very little signal per customer.
- **Strong, short-lived popularity.** Recent best-sellers explain many
  purchases, so any model must beat a popularity baseline, and features must
  be computed relative to a cutoff date.
- **Scale.** Scoring 1.37 M × 105 k pairs is not feasible. The system first
  retrieves about 100 candidates per customer, then ranks only those.

**Objectives:** beat the popularity baseline on a held-out week with no
temporal leakage, port the notebook logic into a tested package, and serve
the results through an API and a public demo that uses no competition data.

## System architecture

```mermaid
flowchart LR
    subgraph OFFLINE["Offline: Google Colab, private Kaggle data"]
        RAW[("Kaggle CSV files<br/>transactions, articles, customers")]
        NB["Notebooks 01-07<br/>exploration, split, candidates,<br/>features, training"]
        MODEL[("LightGBM LambdaRank<br/>146 trees, 17 features")]
        ART[("Production artifacts<br/>history, popularity,<br/>item-CF neighbours")]
        RAW --> NB --> MODEL
        RAW -- "build_production_artifacts.py" --> ART
    end

    subgraph ENGINE["hm_reco engine (DuckDB SQL)"]
        CAND["4 candidate sources"] --> FUSION["Fusion V2<br/>at most 100 per customer"]
        FUSION --> FEAT["17 features"] --> RANK["LambdaRank scoring"] --> TOP["Top 12 + source flags"]
    end

    ART --> CAND
    MODEL --> RANK
    TOP -- "generate_recommendations.py" --> RECS[("Precomputed Parquet<br/>recommendations_sample")]

    subgraph LOCAL["Local serving, private"]
        API_P["FastAPI<br/>mode = production"] --> UI_L["Streamlit"]
    end
    RECS -- "mounted read-only" --> API_P

    subgraph PUBLIC["Public demo, synthetic data only"]
        GEN["hm_reco.demo.generate<br/>fixed seed"] --> DEMO[("Synthetic Parquet<br/>500 customers")]
        DEMO --> API_D["FastAPI on Render<br/>mode = demo"] --> UI_P["Streamlit Community Cloud"]
    end
```

Recommendations are computed offline, in batch; the API only looks them up.

## Recommendation engine

The pipeline is defined in [`pipeline.py`](src/hm_reco/pipeline.py) and
exposed by [`RecommendationEngine`](src/hm_reco/engine.py). All parameters
are frozen in [`config.py`](src/hm_reco/config.py), with the notebook cell
behind each value.

### Stage 1: candidate generation and fusion

Each source first generates its own ranked list. Fusion V2 then keeps only
the top of each list, up to a **fusion quota**. The two limits are distinct:

| Source | Logic | Generated per customer (max) | Kept by fusion V2 (max) | Priority |
|---|---|---:|---:|---:|
| **Popularity** ([`popularity.py`](src/hm_reco/candidates/popularity.py)) | Top 100 articles by purchases over the 7 days ending at the cutoff, minus articles the customer already bought. Ties are broken by `article_id` | 100 | **65** | 1 |
| **Item-CF** ([`itemcf.py`](src/hm_reco/candidates/itemcf.py)) | Co-purchase similarity `co_count / sqrt(freq_a · freq_b)`, co-occurrence ≥ 3, 30 neighbours per article. Seeds are the customer's 10 most recent purchases within 180 days; score = `Σ similarity / (1 + 0.15 · (seed_rank − 1))`. Already-bought articles are excluded | 100 | **15** | 2 |
| **Repurchase** ([`repurchase.py`](src/hm_reco/candidates/repurchase.py)) | The customer's previously purchased articles, most recent first | 100 | **15** | 3 |
| **Same product code** ([`spc.py`](src/hm_reco/candidates/spc.py)) | Unseen colour or size variants of product codes the customer bought, ranked by recency | 10 | **5** | 4 |
| **Total after fusion** | | | **≤ 100** | |

**Fusion V2** ([`fusion.py`](src/hm_reco/candidates/fusion.py)):

- **Quotas are maxima, not guarantees.** A source with fewer candidates (for
  example for a customer with no history) contributes fewer.
- **Deduplication.** An article proposed by several sources appears once,
  with every contributing flag set. On the validation week, customers had
  92.3 candidates on average.
- **Ordering.** A candidate takes the priority of its best source and that
  source's rank. `candidate_rank` orders by priority, then rank.

**Production item-CF cohort.** During training, co-occurrences were computed
on the buyers of each target week. In production that week is in the future,
so the cohort is `last_week_buyers`: the 68,984 buyers of 2020-09-16 → 22.
This keeps the graph at the scale the co-occurrence threshold was tuned for.
The choice must be passed explicitly on the command line and is recorded in
the artifacts manifest.

### Stage 2: features and LightGBM LambdaRank

[`features/build.py`](src/hm_reco/features/build.py) computes 17 features in
SQL, using transactions up to the cutoff. Their order is part of the model
contract.

| Group | Features |
|---|---|
| Candidate (from fusion) | `primary_priority`, `primary_rank`, `from_popularity`, `from_itemcf`, `from_repurchase`, `from_spc`, `candidate_rank` |
| Customer activity | `customer_purchases_30d`, `customer_purchases_90d`, `customer_unique_articles_90d` |
| Article popularity | `article_purchases_7d`, `article_purchases_30d`, `article_purchases_90d`, `article_unique_customers_30d` |
| Customer × article | `pair_purchases_365d`, `pair_days_since_last_purchase`, `pair_previously_purchased` |

All windows include both ends. `pair_days_since_last_purchase` stays `NULL`
(NaN for the model) for pairs that were never bought, as in training.

| LambdaRank setting | Value |
|---|---|
| Objective / metric | `lambdarank` / `map@12`, one group per customer |
| Learning rate · leaves · min data in leaf | 0.05 · 31 · 100 |
| Feature / bagging fraction · bagging freq | 0.8 / 0.8 · 1 |
| L1 / L2 regularisation | 0.0 / 1.0 |
| Early stopping | 100 rounds, best iteration **146** |
| Seed · library version | 42 · LightGBM 4.6.0 |

The top 12 are ordered by score, with ties broken by `candidate_rank`
([`ranker.py`](src/hm_reco/ranking/ranker.py)).

[`explain.py`](src/hm_reco/explain.py) turns the source flags into readable
reasons, for example *"You bought this article before"*. They are returned
only by `RecommendationEngine.recommend()` in Python, not by the batch files
or the API, and they describe why an article entered the candidate set, not
why LightGBM scored it highly.

## Data processing and temporal validation strategy

Processing is done in SQL with DuckDB over Parquet files. Each window has a
**cutoff date**:

- candidates and features use only transactions on or before the cutoff;
- labels come from the following 7 days.

| Window | Cutoff | Target week | Buyers in target week |
|---|---|---|---:|
| W1 | 2020-08-04 | 2020-08-05 → 08-11 | 74,833 |
| W2 | 2020-08-11 | 2020-08-12 → 08-18 | 71,094 |
| W3 | 2020-08-18 | 2020-08-19 → 08-25 | 72,035 |
| W4 | 2020-08-25 | 2020-08-26 → 09-01 | 80,253 |
| W5 | 2020-09-01 | 2020-09-02 → 09-08 | 75,822 |
| W6 | 2020-09-08 | 2020-09-09 → 09-15 | 72,019 |
| **Validation** | 2020-09-15 | 2020-09-16 → 09-22 | **68,984** |
| Production | 2020-09-22 | (unknown future week) | target: 1,371,980 customers (40,000 generated so far) |

- **Training set (W1–W6).** 41,318,749 candidate rows in 446,056
  (customer, window) groups. 74 % of the groups contained no purchased
  article and give LambdaRank no signal, so they were dropped. This leaves
  **115,688 groups, 10,873,049 rows and 153,013 positives**.
- **Validation set.** All 68,984 buyers of the validation week: 6,368,101
  candidate rows, of which 26,592 are positives.

## Model evaluation and results

All figures come from the validation week (2020-09-16 → 22), computed in
`notebooks/03_candidate_generation.ipynb` and
`notebooks/05_model_training.ipynb`. **No official Kaggle leaderboard score
is reported.**

### Headline metric: MAP@12 over all 68,984 buyers

The metric uses a custom implementation
([`metrics.py`](src/hm_reco/ranking/metrics.py)). A buyer whose purchases are
not among their candidates counts as 0.

```text
AP@12 = Σ_{i ≤ 12} precision@i · rel(i)  /  min(number of distinct articles bought, 12)
```

| Ranking of the top 12 | MAP@12 |
|---|---:|
| Popularity only | 0.008353 |
| Fusion V2 order (no ranker) | 0.008353 |
| **LightGBM LambdaRank** | **0.031453** |

The fusion order alone gives the same MAP@12 as popularity. Since popularity
has the highest source priority, its candidates generally occupy the first
positions whenever enough are available.

### Supporting metrics (not comparable with the headline value)

| Metric | Value | Scope |
|---|---:|---|
| MAP@12, restricted population | 0.174946 | Only the 19,548 buyers with at least one purchased article among their candidates |
| LightGBM `map@12` (training log) | 0.766204 | LightGBM's built-in early-stopping metric; **not** a measure of recommendation quality |
| Candidate recall@100 (micro), fusion V2 | 12.44 % | 26,592 of 213,728 purchased (customer, article) pairs reach the candidates: the ceiling for any ranker |
| Candidate recall@100 (micro), fusion V1 | 12.31 % | Previous quotas. V2 was better on all 7 windows (about +0.15 points on average) |
| Purchases retrieved in the top 12 | 10,530 | +5,865 compared with the popularity top 12 |

Of these 10,530 purchases, 54.6 % carry the repurchase flag, 24.2 %
popularity, 22.9 % item-CF and 9.7 % same product code (one purchase can carry
several flags). The popularity list excludes already-bought articles, so it
can never retrieve the repurchases.

### Verification of the ported code

| Check | Result |
|---|---|
| Model files vs. metadata (17 features in order, best iteration 146, 146 trees), and scoring of a row with NaN values ([`verify_model.py`](scripts/verify_model.py)) | **Passed** |
| Candidates from the 4 sources and fusion V2 vs. historical artifacts, on 2,000 customers ([`check_parity.py`](scripts/check_parity.py)) | **Passed** |
| Parity of all 17 features vs. the historical feature files | **Not confirmed** |
| MAP@12 recomputed end to end by the ported pipeline | **Not confirmed**: 0.031453 comes from the notebooks |

The recovery of the notebooks and the deliberate differences from them are
documented in [`docs/RECOVERY_AUDIT.md`](docs/RECOVERY_AUDIT.md).

## Production recommendation pipeline

The production cutoff is **2020-09-22**, the last day of the dataset.

| Step | Script | Output |
|---|---|---|
| 1. Check the model | [`verify_model.py`](scripts/verify_model.py) | Read-only check of the model files against the contract |
| 2. Build artifacts | [`build_production_artifacts.py`](scripts/build_production_artifacts.py) `--itemcf-cohort last_week_buyers` | `data/processed/production/`: transactions, history, catalog, popular articles, item-CF neighbours, manifest |
| 3. Generate | [`generate_recommendations.py`](scripts/generate_recommendations.py) | `part-NNNNN.parquet` files with `customer_id, rank, article_id, score, from_*`. Runs in batches (`--batch-size`, default 20,000), resumes an interrupted run, `--limit N` for the first N customers, `--submission` for a Kaggle-format CSV |
| Audit | [`check_parity.py`](scripts/check_parity.py) | Read-only comparison with the historical artifacts of a window |

**What has actually been generated:**

| Run | Customers | Output | Status |
|---|---:|---|---|
| Sample | 40,000 | 480,000 recommendations in `data/processed/production/recommendations_sample/` (`part-00000.parquet`, `part-00001.parquet`), from the production engine and the trained LightGBM model | **Executed.** Private, outside Git, served by the local API |
| Full | 1,371,980 | `data/processed/production/recommendations/` (+ `submission.csv`) | **Not executed.** The script supports it |

## FastAPI architecture and endpoints

[`src/hm_reco/api/`](src/hm_reco/api/) is a **read-only lookup service**:

- **At startup,** the precomputed Parquet parts are loaded once into an
  in-memory DuckDB table.
- **At request time,** each request is a parameterized lookup on that table,
  run on its own cursor. No candidate generation, feature computation or
  model scoring happens; the demo image does not even install LightGBM.
- **If loading fails,** the API answers `503` and retries on the next
  request, without a restart.

| `HM_RECO_MODE` | Data read | Use |
|---|---|---|
| `production` (default) | `$HM_RECO_ROOT/data/processed/production/recommendations_sample/part-*.parquet` | Local only |
| `demo` | `$HM_RECO_DEMO_DIR/recommendations/part-*.parquet` + `articles.parquet` (default `<root>/demo_data`) | Public deployment |

In `demo` mode, the real-data path is never read: missing demo data or an
unknown mode gives `503`. There is no fallback from one mode to the other.

| Endpoint | Success | Errors |
|---|---|---|
| `GET /health` | `200 {"status": "ok", "mode": …, "customers": …, "recommendations": …}` | `503 {"status": "unavailable", "detail": …}` |
| `GET /recommendations/{customer_id}` | `200` with 12 items ordered by `rank` | `404` customer not in the data, `503` data unavailable |
| `GET /docs` | OpenAPI / Swagger UI | |

Each item of
[`/recommendations/DEMO-C0003`](https://hm-reco-demo-api.onrender.com/recommendations/DEMO-C0003)
holds `rank`, `article_id`, the stored `score` and the four source flags.
There is no text explanation field. The product fields (`product_name`,
`category`, `colour`, `price`) come from the fictitious demo catalog. In
production mode they are `null`, because the real product catalog is not
served.

## Streamlit demo

[`streamlit_app.py`](src/hm_reco/ui/streamlit_app.py) is a thin HTTP client
of the API. It does not access the underlying data files directly. It shows
the API status, a synthetic-data notice in `demo` mode, and a selector of
three profiles:

| Profile | Synthetic id | Data shaped as |
|---|---|---|
| *Client régulier* | `DEMO-C0001` | Mixed sources, with repurchases |
| *Client occasionnel* | `DEMO-C0002` | Mostly popularity |
| *Nouveau client (cold start)* | `DEMO-C0003` | Popularity only |

The 12 results show score, one column per source and the fictitious product
fields. Timeouts (10 s for health, 90 s for recommendations) and non-JSON
`502/503/504` answers are reported as a free-plan wake-up, not an error. The
API URL comes from `HM_RECO_API_URL` (environment variable, then Streamlit
secrets).

> **Limitation in production mode.** The UI offers only the three synthetic
> profiles. Pointed at a local `production` API, they return *"No
> recommendations for this customer"*. Real recommendations stay separate and
> private: query them through the local API (`/recommendations/{customer_id}`
> or `/docs`).

## Docker and deployment architecture

| Image | Dockerfile | Contents | Used by |
|---|---|---|---|
| API (local) | [`api.Dockerfile`](docker/api.Dockerfile) | Code only; real data mounted read-only at run time | `compose.yaml` |
| API (public demo) | [`api-demo.Dockerfile`](docker/api-demo.Dockerfile) | Code + synthetic data generated during the build, `HM_RECO_MODE=demo` | Render |
| UI | [`ui.Dockerfile`](docker/ui.Dockerfile) | Streamlit client only | `compose.yaml` |

All images use `python:3.13-slim` and a non-root user. The build context is
an allow-list ([`.dockerignore`](.dockerignore)): only `src/` and `docker/`
enter an image, never `data/`, `models/`, notebooks or `.env`.

| Platform | Configuration | Free-plan limits |
|---|---|---|
| Render ([`render.yaml`](render.yaml)) | One web service from `api-demo.Dockerfile`, health check `/health`, build filter on the demo API files, `HM_RECO_MODE=demo`, no secrets | 512 MB RAM, 0.1 CPU (the demo API used about 52 MB under the same limits locally); sleeps after 15 min idle; 750 instance hours/month |
| Streamlit Community Cloud | Entry point `src/hm_reco/ui/streamlit_app.py`; installs only [`ui/requirements.txt`](src/hm_reco/ui/requirements.txt); secret `HM_RECO_API_URL` | Sleeps after a period without traffic |

## Installation and local setup

Requirements: Python ≥ 3.10 (developed with 3.13) and Git. Docker is
optional.

```bash
git clone https://github.com/maryembencheikh/-hm-customer-intelligence-recommendation-engine.git
cd -- -hm-customer-intelligence-recommendation-engine
python -m venv .venv

# macOS / Linux
source .venv/bin/activate

# Windows PowerShell
.venv\Scripts\Activate.ps1

pip install -e ".[dev]"            # engine + API + UI + tests ([api] or [ui] for a subset)
```

The Kaggle data and the trained model are **not** in the repository. To run
the real engine, place them under `data/raw/` and `models/`. You can also
point `HM_RECO_ROOT` at a copy of the project tree that contains them, such
as the Google Drive folder mounted in Colab.

## How to run the project

### 1. Synthetic demo (no Kaggle data needed)

```bash
# Generate the synthetic dataset (500 customers, 400 articles, 6,000 rows)
python -m hm_reco.demo.generate --output demo_data

# API in demo mode
HM_RECO_MODE=demo HM_RECO_DEMO_DIR=demo_data uvicorn hm_reco.api.app:app --port 8000
# PowerShell: $env:HM_RECO_MODE="demo"; $env:HM_RECO_DEMO_DIR="demo_data"; uvicorn hm_reco.api.app:app --port 8000

# In a second terminal: the UI (http://localhost:8501)
streamlit run src/hm_reco/ui/streamlit_app.py

curl http://127.0.0.1:8000/recommendations/DEMO-C0001
```

### 2. Real engine (requires the private Kaggle data and the trained model)

What has been executed so far is listed in
[Verification](#verification-of-the-ported-code) and
[Production pipeline](#production-recommendation-pipeline).

```bash
python scripts/verify_model.py
python scripts/check_parity.py --window VALIDATION --sample 2000
python scripts/build_production_artifacts.py --itemcf-cohort last_week_buyers
python scripts/generate_recommendations.py --submission   # all customers (not run yet) -> data/processed/production/recommendations/
```

```python
from hm_reco.engine import RecommendationEngine

engine = RecommendationEngine.from_artifacts()
engine.recommend("<customer_id>")   # 12 dicts: rank, article_id, score, primary_source, reasons
```

To serve results in `production` mode, the API expects the parts in
`data/processed/production/recommendations_sample/`. Use
`generate_recommendations.py --output DIR` to write them elsewhere.

```bash
uvicorn hm_reco.api.app:app --port 8000          # local API, production mode
docker compose up --build                        # or: API :8000 + UI :8501, data mounted read-only
```

## Testing

```bash
pytest
```

The suite runs in about a minute. It uses small hand-built or synthetic data
and toy LightGBM models, so it needs no Kaggle download.

| Area | Test files | Covers |
|---|---|---|
| Engine | `test_config`, `test_sources`, `test_candidates`, `test_fusion`, `test_features`, `test_ranking`, `test_engine` | Frozen parameters and feature order; candidate sources; fusion quotas and deduplication; feature windows and `NULL` handling; model contract checks; custom MAP@12; end-to-end engine |
| Scripts | `test_scripts`, `test_check_parity_script` | `build_production_artifacts.py` run as a subprocess; mechanics of `check_parity.py` (this does not prove real parity) |
| Serving | `test_api`, `test_demo`, `test_ui` | Endpoints and status codes; demo-mode isolation with no fallback; deterministic generator and profile shapes; Streamlit page end to end (`AppTest`), timeouts and wake-up detection |

## Project structure

```text
.
├── notebooks/                  00–07: environment, exploration, temporal split, candidates,
│                               training data, model training, production prototypes
├── src/hm_reco/
│   ├── config.py               frozen parameters, feature order, project paths
│   ├── data/sources.py         base relations (transactions, history, catalog)
│   ├── candidates/             popularity, itemcf, repurchase, spc, fusion
│   ├── features/build.py       the 17 ranking features
│   ├── ranking/                model loading and contract checks, top-k, MAP@12
│   ├── pipeline.py             candidates → fusion → features for a set of customers
│   ├── engine.py               RecommendationEngine: customer_id → 12 articles + reasons
│   ├── explain.py              source flags → readable reasons
│   ├── api/                    FastAPI app and DuckDB store
│   ├── demo/generate.py        synthetic demo data generator
│   └── ui/                     Streamlit app and its own requirements.txt
├── scripts/                    build artifacts, generate recommendations, verify model, check parity
├── tests/                      pytest suite (synthetic data only)
├── docker/                     api, api-demo and ui Dockerfiles and their pinned requirements
├── compose.yaml                local stack (real data mounted read-only)
├── render.yaml                 Render Blueprint for the public demo API
├── docs/RECOVERY_AUDIT.md      notebook recovery and porting audit
├── pyproject.toml              package and optional dependency groups
└── requirements.txt            runtime dependencies
```

## Technical stack

| Layer | Tools |
|---|---|
| Data and features | DuckDB (SQL on Parquet), pandas, PyArrow |
| Modelling | LightGBM 4.6 (LambdaRank), NumPy |
| Experimentation | Jupyter notebooks on Google Colab, data on Google Drive |
| Serving and UI | FastAPI, Uvicorn, Pydantic, Streamlit, httpx |
| Packaging and deployment | `pyproject.toml`, Docker, Docker Compose, Render, Streamlit Community Cloud |
| Testing | pytest, FastAPI `TestClient`, Streamlit `AppTest` |

## Limitations and future improvements

**Current limitations:**

- **Partial generation.** Recommendations exist for a 40,000-customer
  sample, not for all 1,371,980 customers.
- **Partial verification.** The model files, candidates and fusion V2 were
  verified on 2,000 customers. Feature parity and an end-to-end MAP@12
  recomputation by the ported code are not confirmed.
- **Candidate recall caps quality.** Only 12.44 % of purchased pairs reach
  the candidates, whatever the ranker does.
- **Precomputed serving only.** No recommendations for unseen customers; the
  API returns no product catalog in production mode and no text explanations.
- **Synthetic-only UI.** In production mode, real customers can be queried
  only through the API.
- **Not production-hardened.** There is no CI, authentication, rate limiting,
  monitoring, experiment tracking or automated retraining. The demo runs on
  free plans.

**Next steps:**

- Run the full generation, then complete the feature parity check and
  recompute MAP@12 with the ported code.
- Raise candidate recall: more item-CF neighbours, a wider co-occurrence
  graph, category-aware popularity, or embedding-based retrieval.
- Add a GitHub Actions workflow for `pytest` and the Docker builds.
- Accept a free customer id in the UI when the API runs in production mode.

## Kaggle data usage and security considerations

The H&M dataset is subject to the Kaggle competition rules. The following
measures keep the data, and everything derived from it, out of the public
deployment:

- **Not versioned.** The contents of `data/raw/`, `data/interim/`,
  `data/processed/` and `models/`, and every `*.parquet` file, are ignored
  by Git. The model and the real recommendations are not published anywhere.
- **Not deployed.** The public image is built only from `src/` and
  `docker/`. Its data is generated during the build from a fixed seed, with
  invented ids (`DEMO-C…`, `DEMO-A…`), and marked `"synthetic": true` in its
  manifest. In `demo` mode the API never reads the real data path.
- **No secrets.** The only configuration is `HM_RECO_MODE` on Render and the
  public API URL in the Streamlit app secrets.

## Author

**Maryem Bencheikh**, GitHub: [@maryembencheikh](https://github.com/maryembencheikh)
