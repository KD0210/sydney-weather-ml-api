"""Project-wide constants. All paths are relative to the repository root."""
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[1]
DATA_RAW = PROJECT_ROOT / "data" / "raw"
DATA_PROCESSED = PROJECT_ROOT / "data" / "processed"
MODELS_DIR = PROJECT_ROOT / "models"
REPORTS_DIR = PROJECT_ROOT / "reports"
FIGURES_DIR = REPORTS_DIR / "figures"

# Location fixed by the assignment brief
LATITUDE = -33.8688
LONGITUDE = 151.2093
TIMEZONE = "Australia/Sydney"  # days are aggregated on local calendar days

# Only pre-2026 data may be used for training / validation / testing
START_DATE = "2020-01-01"
END_DATE = "2025-12-31"

ARCHIVE_URL = "https://archive-api.open-meteo.com/v1/archive"

# Variables required by the target formulas + a few extra predictors.
# Open-Meteo default units: degC, %, km/h, mm, cm (snowfall), hPa, W/m2
HOURLY_VARS = [
    "temperature_2m", "relative_humidity_2m", "wind_speed_10m",
    "wind_gusts_10m", "cloud_cover", "precipitation", "snowfall",
    "dew_point_2m", "pressure_msl", "wind_direction_10m", "shortwave_radiation",
]

RANDOM_STATE = 42
