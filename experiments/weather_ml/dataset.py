"""Download hourly Open-Meteo history (cached in this repo's data/raw).
Daily aggregation comes from the custom package nba-features-25220462 (v0.2.0, TestPyPI)."""
from __future__ import annotations

import pandas as pd
import requests

from nba_features_25220462.weather.dataset import to_daily  # noqa: F401

from . import config


def fetch_hourly(start: str = config.START_DATE, end: str = config.END_DATE,
                 cache: bool = True) -> pd.DataFrame:
    """Return hourly weather for Sydney. Cached to data/raw so reruns are reproducible."""
    path = config.DATA_RAW / f"sydney_hourly_{start}_{end}.csv"
    if cache and path.exists():
        return pd.read_csv(path, parse_dates=["time"])
    params = {
        "latitude": config.LATITUDE, "longitude": config.LONGITUDE,
        "start_date": start, "end_date": end,
        "hourly": ",".join(config.HOURLY_VARS), "timezone": config.TIMEZONE,
    }
    resp = requests.get(config.ARCHIVE_URL, params=params, timeout=120)
    resp.raise_for_status()
    df = pd.DataFrame(resp.json()["hourly"])
    df["time"] = pd.to_datetime(df["time"])
    if cache:
        path.parent.mkdir(parents=True, exist_ok=True)
        df.to_csv(path, index=False)
    return df
