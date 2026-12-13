"""API tests. Open-Meteo is replaced by a deterministic fake so tests run offline."""
from datetime import date, timedelta

import numpy as np
import pandas as pd
import pytest
from fastapi.testclient import TestClient

import app.predictor as predictor
from app.main import app


def fake_hourly(start: str, end: str) -> pd.DataFrame:
    t = pd.date_range(start, pd.Timestamp(end) + pd.Timedelta(hours=23), freq="h")
    rng = np.random.default_rng(0)
    n = len(t)
    return pd.DataFrame({
        "time": t, "temperature_2m": 20 + 3 * np.sin(np.arange(n) / 24), "relative_humidity_2m": 65.0,
        "wind_speed_10m": 12.0, "wind_gusts_10m": 35 + rng.random(n) * 10, "cloud_cover": 50.0,
        "precipitation": rng.random(n) * 0.3, "snowfall": 0.0, "dew_point_2m": 13.0,
        "pressure_msl": 1015.0, "wind_direction_10m": 180.0, "shortwave_radiation": 200.0})


@pytest.fixture()
def client(monkeypatch):
    monkeypatch.setattr(predictor, "fetch_hourly_window", fake_hourly)
    with TestClient(app) as c:
        yield c


def test_root(client):
    r = client.get("/")
    assert r.status_code == 200
    body = r.json()
    for k in ("project", "description", "version", "github", "endpoints", "prediction_targets"):
        assert k in body
    assert "/predict/index/comfort_climate" in body["endpoints"]


def test_health(client):
    r = client.get("/health")
    assert r.status_code == 200 and r.json()["status"] == "healthy"


def test_cci_prediction(client):
    r = client.get("/predict/index/comfort_climate", params={"date": "2025-01-01"})
    assert r.status_code == 200
    body = r.json()
    assert body["input_date"] == "2025-01-01"
    preds = body["predictions"]["comfort_climate"]
    assert list(preds) == ["2025-01-02", "2025-01-03", "2025-01-04"]
    assert all(0 <= v <= 100 for v in preds.values())


def test_whc_prediction(client):
    r = client.get("/predict/category/weather_hazard", params={"date": "2025-01-01"})
    assert r.status_code == 200
    preds = r.json()["predictions"]["weather_hazard"]
    assert list(preds) == ["2025-01-08"]
    assert preds["2025-01-08"] in {"Low Risk", "Moderate Risk", "High Risk", "Extreme Risk"}


def test_metadata(client):
    r = client.get("/model-metadata")
    assert r.status_code == 200
    models = r.json()["models"]
    assert {m["target"] for m in models} == {"Climate Comfort Index", "Weather Hazard Category"}
    for m in models:
        for k in ("prediction_type", "algorithm", "forecast_horizon", "features", "feature_importance", "metrics"):
            assert k in m


@pytest.mark.parametrize("path", ["/predict/index/comfort_climate", "/predict/category/weather_hazard"])
@pytest.mark.parametrize("bad", ["2025-13-01", "01-01-2025", "hello", "2025-02-30", "2025-1-1", ""])
def test_invalid_dates(client, path, bad):
    r = client.get(path, params={"date": bad})
    assert r.status_code == 422 and "error" in r.json()


@pytest.mark.parametrize("path", ["/predict/index/comfort_climate", "/predict/category/weather_hazard"])
def test_missing_date(client, path):
    r = client.get(path)
    assert r.status_code == 422 and "date" in r.json()["error"]


def test_future_date_rejected(client):
    future = (date.today() + timedelta(days=5)).isoformat()
    r = client.get("/predict/index/comfort_climate", params={"date": future})
    assert r.status_code == 422


def test_unknown_route(client):
    r = client.get("/does-not-exist")
    assert r.status_code == 404 and "Available endpoints" in r.json()["error"]


def test_upstream_failure_returns_503(monkeypatch):
    def boom(start, end):
        raise predictor.DataUnavailable("Could not retrieve weather history from Open-Meteo.")
    monkeypatch.setattr(predictor, "fetch_hourly_window", boom)
    with TestClient(app) as c:
        r = c.get("/predict/category/weather_hazard", params={"date": "2025-01-01"})
    assert r.status_code == 503 and "Open-Meteo" in r.json()["error"]
