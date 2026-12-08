"""FastAPI app serving precomputed recommendations.

Data: $HM_RECO_ROOT/data/processed/production/recommendations_sample/part-*.parquet
Run : uvicorn hm_reco.api.app:app --reload
"""

from __future__ import annotations

from contextlib import asynccontextmanager
from pathlib import Path

from fastapi import FastAPI, HTTPException, Request, Response
from pydantic import BaseModel

from hm_reco.api.store import DataUnavailable, RecommendationStore
from hm_reco.config import ProjectPaths

RECOMMENDATIONS_DIRNAME = "recommendations_sample"


class Recommendation(BaseModel):
    rank: int
    article_id: str
    score: float
    from_popularity: bool
    from_itemcf: bool
    from_repurchase: bool
    from_spc: bool


class CustomerRecommendations(BaseModel):
    customer_id: str
    recommendations: list[Recommendation]


class Health(BaseModel):
    status: str
    customers: int | None = None
    recommendations: int | None = None
    detail: str | None = None


def create_app(recommendations_dir: Path | None = None) -> FastAPI:
    @asynccontextmanager
    async def lifespan(app: FastAPI):
        directory = recommendations_dir or ProjectPaths.from_env().production_dir / RECOMMENDATIONS_DIRNAME
        app.state.store, app.state.error = None, None
        try:
            app.state.store = RecommendationStore(directory)
        except DataUnavailable as exc:
            app.state.error = str(exc)
        yield
        if app.state.store is not None:
            app.state.store.close()

    app = FastAPI(title="H&M recommendation API", version="0.1.0", lifespan=lifespan)

    @app.get("/health", response_model=Health)
    def health(request: Request, response: Response) -> Health:
        store = request.app.state.store
        if store is None:
            response.status_code = 503
            return Health(status="unavailable", detail=request.app.state.error)
        return Health(status="ok", customers=store.n_customers, recommendations=store.n_rows)

    @app.get(
        "/recommendations/{customer_id}",
        response_model=CustomerRecommendations,
        responses={404: {"description": "Customer not in the sample"},
                   503: {"description": "Recommendation data unavailable"}},
    )
    def recommendations(customer_id: str, request: Request) -> CustomerRecommendations:
        store = request.app.state.store
        if store is None:
            raise HTTPException(503, f"Recommendation data unavailable: {request.app.state.error}")
        rows = store.get(customer_id)
        if not rows:
            raise HTTPException(404, f"Customer {customer_id} not found in the recommendation sample")
        return CustomerRecommendations(customer_id=customer_id, recommendations=rows)

    return app


app = create_app()
