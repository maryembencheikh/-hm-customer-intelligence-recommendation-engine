"""Streamlit UI: show the 12 recommendations of a fictitious customer profile.

The UI only calls the FastAPI service (GET /health, GET /recommendations/{id});
it contains no recommendation logic. The user picks one of three profiles;
each maps to a predefined synthetic customer id (PROFILES), never typed.

Run:
  uvicorn hm_reco.api.app:app            # API, http://127.0.0.1:8000
  streamlit run src/hm_reco/ui/streamlit_app.py
API location: HM_RECO_API_URL, read from the environment, then from
st.secrets (Streamlit Community Cloud), default http://127.0.0.1:8000.

A free Render API sleeps after 15 minutes without traffic and takes about a
minute to wake up: timeouts are sized for that and the user is told so.
"""

from __future__ import annotations

import os
from dataclasses import dataclass
from typing import Any
from urllib.parse import quote

import httpx

DEFAULT_API_URL = "http://127.0.0.1:8000"
HEALTH_TIMEOUT_SECONDS = 10.0  # sidebar check: keep the page responsive
RECOMMENDATIONS_TIMEOUT_SECONDS = 90.0  # Render wake-up (~1 min) + API start (~66 s measured at 0.1 CPU)
WAKING_MESSAGE = ("The API is waking up: it runs on a free plan that sleeps after 15 minutes "
                  "without traffic and needs about a minute to start. Please try again shortly.")
SOURCES = {  # response field -> label shown in the UI
    "from_popularity": "Popularity",
    "from_itemcf": "Item-CF",
    "from_repurchase": "Repurchase",
    "from_spc": "Same product code",
}


def api_url() -> str:
    url = os.environ.get("HM_RECO_API_URL")
    if not url:
        try:
            import streamlit as st

            url = st.secrets.get("HM_RECO_API_URL")
        except Exception:  # no secrets.toml: secrets are optional
            url = None
    return (url or DEFAULT_API_URL).rstrip("/")


@dataclass
class ApiResult:
    status_code: int | None  # None: the API could not be reached
    data: dict[str, Any] | None = None
    error: str | None = None
    waking: bool = False  # timeout or gateway page: the API is probably starting

    @property
    def ok(self) -> bool:
        return self.status_code == 200 and self.data is not None


def _get(client: httpx.Client, path: str, timeout: float) -> ApiResult:
    try:
        response = client.get(path, timeout=timeout)
    except httpx.TimeoutException:
        return ApiResult(None, error=WAKING_MESSAGE, waking=True)
    except httpx.HTTPError as exc:
        return ApiResult(None, error=f"Cannot reach the API ({type(exc).__name__}).")
    try:
        body = response.json()
    except ValueError:
        body = None
    if response.status_code == 200 and isinstance(body, dict):
        return ApiResult(200, data=body)
    if not isinstance(body, dict) and response.status_code in (502, 503, 504):
        # The hosting gateway answers while the container starts (not JSON).
        return ApiResult(response.status_code, error=WAKING_MESSAGE, waking=True)
    detail = body.get("detail") if isinstance(body, dict) else None
    return ApiResult(response.status_code, data=body if isinstance(body, dict) else None,
                     error=detail or f"Unexpected response (HTTP {response.status_code}).")


def fetch_health(client: httpx.Client) -> ApiResult:
    return _get(client, "/health", HEALTH_TIMEOUT_SECONDS)


def fetch_recommendations(client: httpx.Client, customer_id: str) -> ApiResult:
    return _get(client, f"/recommendations/{quote(customer_id, safe='')}", RECOMMENDATIONS_TIMEOUT_SECONDS)


# Fictitious profiles -> synthetic customer ids of the demo dataset
# (shaped accordingly by hm_reco.demo.generate.PROFILE_SOURCE_WEIGHTS).
PROFILES = {
    "Client régulier": "DEMO-C0001",
    "Client occasionnel": "DEMO-C0002",
    "Nouveau client (cold start)": "DEMO-C0003",
}
SUBMIT_LABEL = "Voir les recommandations"


PRODUCT_COLUMNS = {"product_name": "Product", "category": "Category", "colour": "Colour", "price": "Price (EUR)"}
DEMO_NOTICE = ("Synthetic demo data: customers, articles, product names, prices, scores and sources are "
               "fictitious and generated independently. No H&M / Kaggle data or trained model is used here.")


def recommendations_table(recommendations: list[dict[str, Any]]):
    """Rows of the response as a DataFrame, ordered by rank.

    Product columns are added only when the API returns product fields (demo).
    """
    import pandas as pd

    ordered = sorted(recommendations, key=lambda r: r["rank"])
    products = [f for f in PRODUCT_COLUMNS if any(r.get(f) is not None for r in ordered)]
    rows = [
        {
            "Rank": r["rank"],
            "Article ID": r["article_id"],
            **{PRODUCT_COLUMNS[f]: r.get(f) for f in products},
            "Score": r["score"],
            "Sources": ", ".join(label for field, label in SOURCES.items() if r.get(field)),
            **{label: bool(r.get(field)) for field, label in SOURCES.items()},
        }
        for r in ordered
    ]
    columns = ["Rank", "Article ID", *(PRODUCT_COLUMNS[f] for f in products), "Score", "Sources", *SOURCES.values()]
    return pd.DataFrame(rows, columns=columns)


# ---------------------------------------------------------------------------
# Streamlit page
# ---------------------------------------------------------------------------
def _sidebar_health(st, client: httpx.Client, base_url: str) -> ApiResult:
    st.sidebar.header("API status")
    st.sidebar.caption(base_url)
    health = fetch_health(client)
    if health.ok and health.data.get("status") == "ok":
        st.sidebar.success("Available")
        st.sidebar.metric("Customers", f"{health.data.get('customers', 0):,}")
        st.sidebar.metric("Recommendations", f"{health.data.get('recommendations', 0):,}")
    elif health.waking:
        st.sidebar.info(f"Waking up. {health.error} Use Refresh status.")
    elif health.status_code is None:
        st.sidebar.error(f"Unreachable. {health.error}")
    else:
        st.sidebar.warning(f"Unavailable (HTTP {health.status_code}). {health.error or ''}")
    st.sidebar.button("Refresh status")
    return health


def _show_result(st, customer_id: str, result: ApiResult, demo: bool = False, profile: str | None = None) -> None:
    if result.ok:
        recs = result.data.get("recommendations", [])
        table = recommendations_table(recs)
        st.subheader(f"Top {len(table)} recommendations")
        st.caption((f"{profile} · " if profile else "")
                   + f"customer `{result.data.get('customer_id', customer_id)}`"
                   + (" (synthetic)" if demo else ""))
        cols = st.columns(len(SOURCES))
        for col, label in zip(cols, SOURCES.values()):
            col.metric(label, f"{int(table[label].sum())} / {len(table)}")
        st.dataframe(
            table,
            hide_index=True,
            width="stretch",
            column_config={
                "Rank": st.column_config.NumberColumn(width="small"),
                "Article ID": st.column_config.TextColumn(),
                "Score": st.column_config.NumberColumn(
                    format="%.4f",
                    help="Fictitious score (synthetic demo)" if demo else "LightGBM LambdaRank score"),
                "Price (EUR)": st.column_config.NumberColumn(format="%.2f"),
                **{label: st.column_config.CheckboxColumn(width="small") for label in SOURCES.values()},
            },
        )
    elif result.waking:
        st.info(result.error)
    elif result.status_code == 404:
        st.warning(f"No recommendations for this customer. {result.error}")
    elif result.status_code == 503:
        st.error(f"Recommendation data is unavailable on the API side. {result.error}")
    elif result.status_code is None:
        st.error(f"{result.error} Check that the API is running at {api_url()}.")
    else:
        st.error(f"API error (HTTP {result.status_code}). {result.error}")


def main() -> None:
    import streamlit as st

    st.set_page_config(page_title="Fashion Recommendations", layout="wide")
    base_url = api_url()
    with httpx.Client(base_url=base_url) as client:
        health = _sidebar_health(st, client, base_url)
        demo = bool(health.ok and health.data.get("mode") == "demo")

        st.title("Personalized Fashion Recommendations")
        st.caption("Portfolio project built for the H&M Personalized Fashion Recommendations Kaggle "
                   "competition: hybrid candidates (Popularity, Item-CF, Repurchase, Same product code) "
                   "ranked by a LightGBM LambdaRank model, 12 articles per customer.")
        if demo:
            st.info(DEMO_NOTICE, icon=":material/science:")

        with st.form("lookup"):
            profile = st.radio("Profil client", list(PROFILES), horizontal=True)
            submitted = st.form_submit_button(SUBMIT_LABEL, type="primary")

        if submitted:
            customer_id = PROFILES[profile]
            with st.spinner("Fetching recommendations... "
                            "(the first request after a quiet period can take up to a minute)"):
                result = fetch_recommendations(client, customer_id)
            _show_result(st, customer_id, result, demo, profile)


if __name__ == "__main__":
    main()
