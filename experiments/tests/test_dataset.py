import numpy as np
import pandas as pd

from weather_ml.dataset import to_daily


def test_daily_aggregation_rules():
    t = pd.date_range("2024-01-01", periods=48, freq="h")
    h = pd.DataFrame({"time": t, "temperature_2m": np.r_[np.full(24, 20.0), np.full(24, 10.0)],
                      "relative_humidity_2m": 60.0, "wind_speed_10m": 12.0,
                      "wind_gusts_10m": np.arange(48, dtype=float), "cloud_cover": 50.0,
                      "precipitation": 1.0, "snowfall": 0.0, "dew_point_2m": 10.0,
                      "pressure_msl": 1015.0, "wind_direction_10m": 90.0,
                      "shortwave_radiation": 100.0})
    d = to_daily(h)
    assert len(d) == 2
    assert d["temperature_2m"].tolist() == [20.0, 10.0]   # daily mean
    assert d["precipitation"].tolist() == [24.0, 24.0]    # daily total
    assert d["wind_gusts_10m"].tolist() == [23.0, 47.0]   # daily max
    assert d["n_hours"].tolist() == [24, 24]
