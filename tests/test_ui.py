"""Streamlit UI: API client functions and the page itself (AppTest)."""

from __future__ import annotations

import socket
import threading
import time
from pathlib import Path

import httpx
import pytest
import uvicorn
from fastapi.testclient import TestClient
from streamlit.testing.v1 import AppTest

from hm_reco.api.app import create_app
from hm_reco.ui.streamlit_app import (
    PROFILES,
    SOURCES,
    SUBMIT_LABEL,
    fetch_health,
    fetch_recommendations,
    recommendations_table,
)
from test_api import _recs

APP_FILE = str(Path(__file__).resolve().parents[1] / "src" / "hm_reco" / "ui" / "streamlit_app.py")


@pytest.fixture
def recs_dir(tmp_path):
    d = tmp_path / "recommendations_sample"
    d.mkdir()
    _recs("c1", 1).to_parquet(d / "part-00000.parquet", index=False)
    return d


# --- client functions against the real FastAPI app -------------------------
def test_health_and_recommendations_ok(recs_dir):
    with TestClient(create_app(recs_dir)) as client:
        health = fetch_health(client)
        result = fetch_recommendations(client, "c1")
    assert health.ok and health.data["customers"] == 1
    assert result.ok
    table = recommendations_table(result.data["recommendations"])
    assert table["Rank"].tolist() == list(range(1, 13))
    assert table.loc[0, "Article ID"] == "0000000001"
    assert table.loc[1, "Sources"] == "Popularity, Item-CF"
    assert table.loc[11, "Same product code"]
    assert list(table.columns) == ["Rank", "Article ID", "Score", "Sources", *SOURCES.values()]


def test_unknown_customer_404(recs_dir):
    with TestClient(create_app(recs_dir)) as client:
        result = fetch_recommendations(client, "nobody")
    assert result.status_code == 404 and not result.ok
    assert "not found" in result.error


def test_data_unavailable_503(tmp_path):
    with TestClient(create_app(tmp_path / "nowhere")) as client:
        health = fetch_health(client)
        result = fetch_recommendations(client, "c1")
    assert health.status_code == 503 and "no part-*.parquet" in health.error
    assert result.status_code == 503 and "unavailable" in result.error


def test_connection_error():
    def refuse(request):
        raise httpx.ConnectError("refused", request=request)

    with httpx.Client(base_url="http://api", transport=httpx.MockTransport(refuse)) as client:
        result = fetch_recommendations(client, "c1")
    assert result.status_code is None and "Cannot reach the API" in result.error


def test_non_json_error():
    transport = httpx.MockTransport(lambda request: httpx.Response(500, text="Internal error"))
    with httpx.Client(base_url="http://api", transport=transport) as client:
        result = fetch_health(client)
    assert result.status_code == 500 and "HTTP 500" in result.error and not result.waking


def test_timeout_means_api_waking_up():
    def slow(request):
        raise httpx.ReadTimeout("timed out", request=request)

    with httpx.Client(base_url="http://api", transport=httpx.MockTransport(slow)) as client:
        result = fetch_recommendations(client, "c1")
    assert result.waking and result.status_code is None and "waking up" in result.error


@pytest.mark.parametrize("code", [502, 503, 504])
def test_gateway_page_means_api_waking_up(code):
    transport = httpx.MockTransport(lambda request: httpx.Response(code, text="<html>starting</html>"))
    with httpx.Client(base_url="http://api", transport=transport) as client:
        result = fetch_health(client)
    assert result.waking and "waking up" in result.error


def test_timeouts_sized_for_cold_start():
    seen = {}

    def record(request):
        seen[request.url.path] = request.extensions["timeout"]["read"]
        return httpx.Response(200, json={"status": "ok"})

    with httpx.Client(base_url="http://api", transport=httpx.MockTransport(record)) as client:
        fetch_health(client)
        fetch_recommendations(client, "c1")
    assert seen["/health"] <= 15  # the sidebar must not block the page for a minute
    assert seen["/recommendations/c1"] >= 60  # a Render cold start takes about a minute


def test_api_url_env_then_secrets_then_default(monkeypatch):
    from hm_reco.ui import streamlit_app

    monkeypatch.setenv("HM_RECO_API_URL", "https://from-env.example/")
    assert streamlit_app.api_url() == "https://from-env.example"
    monkeypatch.delenv("HM_RECO_API_URL")
    assert streamlit_app.api_url() == "http://127.0.0.1:8000"  # no secrets file: default


# --- the Streamlit page, end to end against a running API -------------------
def _free_port() -> int:
    with socket.socket() as s:
        s.bind(("127.0.0.1", 0))
        return s.getsockname()[1]


def _serve(app):
    port = _free_port()
    server = uvicorn.Server(uvicorn.Config(app, port=port, log_level="warning"))
    thread = threading.Thread(target=server.run, daemon=True)
    thread.start()
    for _ in range(100):
        if server.started:
            break
        time.sleep(0.05)
    return server, thread, f"http://127.0.0.1:{port}"


@pytest.fixture
def running_api(recs_dir):
    """Production mode with data that holds none of the demo profile ids."""
    server, thread, url = _serve(create_app(recs_dir))
    yield url
    server.should_exit = True
    thread.join(timeout=5)


@pytest.fixture
def running_demo_api(tmp_path):
    from hm_reco.demo.generate import generate

    generate(tmp_path / "demo_data")
    server, thread, url = _serve(create_app(tmp_path / "demo_data", mode="demo"))
    yield url
    server.should_exit = True
    thread.join(timeout=5)


def _page(monkeypatch, url: str) -> AppTest:
    monkeypatch.setenv("HM_RECO_API_URL", url)
    return AppTest.from_file(APP_FILE, default_timeout=30).run()


def _show(at: AppTest, profile: str) -> None:
    at.radio[0].set_value(profile)
    next(b for b in at.button if b.label == SUBMIT_LABEL).click().run()


def test_page_offers_three_profiles_and_no_free_text(running_demo_api, monkeypatch):
    at = _page(monkeypatch, running_demo_api)
    assert at.radio[0].options == list(PROFILES)
    assert len(at.text_input) == 0
    assert [b.label for b in at.button if b.label == SUBMIT_LABEL] == [SUBMIT_LABEL]


@pytest.mark.parametrize("profile", list(PROFILES))
def test_each_profile_shows_12_synthetic_recommendations(running_demo_api, monkeypatch, profile):
    at = _page(monkeypatch, running_demo_api)
    assert any("Synthetic demo data" in i.value for i in at.info)
    assert at.sidebar.success[0].value == "Available"
    _show(at, profile)
    assert not at.exception
    table = at.dataframe[0].value
    assert len(table) == 12 and table["Rank"].tolist() == list(range(1, 13))
    assert {"Product", "Category", "Colour", "Price (EUR)"} <= set(table.columns)
    assert at.subheader[0].value == "Top 12 recommendations"
    caption = next(c.value for c in at.caption if PROFILES[profile] in c.value)
    assert caption.startswith(profile) and caption.endswith("(synthetic)")


def test_cold_start_profile_is_popularity_only(running_demo_api, monkeypatch):
    at = _page(monkeypatch, running_demo_api)
    _show(at, "Nouveau client (cold start)")
    table = at.dataframe[0].value
    assert table["Popularity"].all()
    assert not table[["Item-CF", "Repurchase", "Same product code"]].any().any()


def test_production_mode_has_no_demo_notice(running_api, monkeypatch):
    at = _page(monkeypatch, running_api)
    assert not any("Synthetic demo data" in i.value for i in at.info)
    _show(at, "Client régulier")  # demo ids are not in production data
    assert "No recommendations for this customer" in at.warning[0].value
    assert len(at.dataframe) == 0


def test_page_api_down(monkeypatch):
    at = _page(monkeypatch, f"http://127.0.0.1:{_free_port()}")
    assert "Unreachable" in at.sidebar.error[0].value
    _show(at, "Client occasionnel")
    assert not at.exception
    assert any("Cannot reach the API" in e.value for e in at.error)


def test_page_reads_api_url_from_secrets(running_demo_api, monkeypatch):
    """Streamlit Community Cloud: the URL comes from the app's Secrets."""
    monkeypatch.delenv("HM_RECO_API_URL", raising=False)
    at = AppTest.from_file(APP_FILE, default_timeout=30)
    at.secrets["HM_RECO_API_URL"] = running_demo_api
    at.run()
    assert at.sidebar.caption[0].value == running_demo_api
    assert at.sidebar.success[0].value == "Available"


@pytest.fixture
def sleeping_gateway():
    """Answers like a hosting gateway while the container starts: 503, HTML."""
    from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

    class Handler(BaseHTTPRequestHandler):
        def log_message(self, *args):
            pass

        def do_GET(self):
            self.send_response(503)
            self.send_header("Content-Type", "text/html")
            self.end_headers()
            self.wfile.write(b"<html>Service waking up</html>")

    server = ThreadingHTTPServer(("127.0.0.1", 0), Handler)
    threading.Thread(target=server.serve_forever, daemon=True).start()
    yield f"http://127.0.0.1:{server.server_port}"
    server.shutdown()


def test_page_explains_cold_start(sleeping_gateway, monkeypatch):
    at = _page(monkeypatch, sleeping_gateway)
    assert "Waking up" in at.sidebar.info[0].value
    _show(at, "Client régulier")
    assert not at.exception
    assert "waking up" in at.info[0].value
    assert len(at.error) == 0
