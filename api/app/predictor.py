"""Model loading, history retrieval and inference for the Weather Intelligence API."""
from __future__ import annotations

import json
from datetime import date, datetime, timedelta
from functools import lru_cache
from pathlib import Path
from zoneinfo import ZoneInfo

import joblib
import numpy as np
import pandas as pd
import requests

from weather_ml import config
from weather_ml.dataset import to_daily
from weather_ml.features import HISTORY_DAYS_NEEDED, build_features

MODELS_DIR = Path(__file__).resolve().parents[1] / "models"
CCI_PATH = MODELS_DIR / "comfort_climate" / "cci_model.joblib"
WHC_PATH = MODELS_DIR / "weather_hazard" / "whc_model.joblib"
FORECAST_URL = "https://api.open-meteo.com/v1/forecast"
ARCHIVE_DELAY_DAYS = 7   # the archive API lags real time by several days
MIN_DATE = date(1950, 1, 1)


class DataUnavailable(Exception):
    """Raised when weather history needed for a prediction cannot be obtained."""


class Models:
    def __init__(self):
        self.cci = self.whc = None
        self.cci_meta = self.whc_meta = {}
        self.error = None

    def load(self):
        try:
            self.cci = joblib.load(CCI_PATH)
            self.whc = joblib.load(WHC_PATH)
            self.cci_meta = json.loads(CCI_PATH.with_name("cci_model_metadata.json").read_text())
            self.whc_meta = json.loads(WHC_PATH.with_name("whc_model_metadata.json").read_text())
            self.error = None
        except Exception as exc:  # keep the API up and report the problem via /health
            self.error = f"{type(exc).__name__}: {exc}"

    @property
    def ready(self) -> bool:
        return self.cci is not None and self.whc is not None


MODELS = Models()


def sydney_today() -> date:
    return datetime.now(ZoneInfo(config.TIMEZONE)).date()


def latest_allowed_date() -> date:
    """The input day must be complete, so the latest valid input is yesterday (Sydney time)."""
    return sydney_today() - timedelta(days=1)


@lru_cache(maxsize=256)
def fetch_hourly_window(start: str, end: str) -> pd.DataFrame:
    """Hourly observations for [start, end] from Open-Meteo (archive, or forecast API for recent days)."""
    recent = date.fromisoformat(end) > sydney_today() - timedelta(days=ARCHIVE_DELAY_DAYS)
    url = FORECAST_URL if recent else config.ARCHIVE_URL
    params = {"latitude": config.LATITUDE, "longitude": config.LONGITUDE, "start_date": start,
              "end_date": end, "hourly": ",".join(config.HOURLY_VARS), "timezone": config.TIMEZONE}
    try:
        resp = requests.get(url, params=params, timeout=30)
        resp.raise_for_status()
        df = pd.DataFrame(resp.json()["hourly"])
    except (requests.RequestException, KeyError, ValueError) as exc:
        raise DataUnavailable(f"Could not retrieve weather history from Open-Meteo ({type(exc).__name__}).") from exc
    df["time"] = pd.to_datetime(df["time"])
    return df


def feature_row(d: date, features: list[str]) -> pd.DataFrame:
    start = d - timedelta(days=HISTORY_DAYS_NEEDED + 5)
    hourly = fetch_hourly_window(start.isoformat(), d.isoformat())
    daily = to_daily(hourly.drop_duplicates("time"))
    daily = daily.interpolate(method="time", limit=2)   # same cleaning as in training
    X = build_features(daily)
    ts = pd.Timestamp(d)
    if ts not in X.index:
        raise DataUnavailable(f"No weather observations available for {d}.")
    row = X.loc[[ts], features]
    if row.isna().any().any():
        raise DataUnavailable(f"Incomplete weather history for the {HISTORY_DAYS_NEEDED} days up to {d}.")
    return row


def predict_cci(d: date) -> dict[str, float]:
    art = MODELS.cci
    pred = np.clip(art["model"].predict(feature_row(d, art["features"]))[0], 0, 100)
    return {(d + timedelta(days=h)).isoformat(): round(float(v), 2) for h, v in zip(art["horizons"], pred)}


def predict_whc(d: date) -> dict[str, str]:
    art = MODELS.whc
    enc = int(np.asarray(art["model"].predict(feature_row(d, art["features"])))[0])
    cls = int(art["classes"][enc])
    return {(d + timedelta(days=art["horizon"])).isoformat(): art["labels"][cls]}
