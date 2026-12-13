# Experiments: data, features and model training

See the [main README](../README.md) for the project overview. The deployment code is in [`../api`](../api).

This folder contains data acquisition, exploratory analysis, feature engineering, model experimentation, evaluation and the final model artefacts for two weather-derived targets for **Sydney, NSW (lat -33.8688, lon 151.2093)**, built from the Open-Meteo Historical Weather API.

| Target | Type | Horizon | Output |
|---|---|---|---|
| Climate Comfort Index (CCI) | Regression | Next 3 days (t+1, t+2, t+3) | 0–100 |
| Weather Hazard Category (WHC) | Multiclass classification | Exactly t+7 | Low / Moderate / High / Extreme Risk |

Both targets are derived exactly as specified in the assignment brief (see `weather_ml/targets.py`). Hourly data is aggregated to Sydney-local calendar days first: temperature, humidity, wind speed and cloud cover use the daily mean; precipitation and snowfall use the daily total; wind gusts use the daily maximum.

## Repository structure (Cookiecutter Data Science layout)

```
├── data/
│   ├── raw/                  <- Open-Meteo API cache (created on first run, not committed)
│   └── processed/            <- train/val/test splits written by the notebooks
├── models/
│   ├── comfort_climate/      <- cci_model.joblib + cci_model_metadata.json
│   └── weather_hazard/       <- whc_model.joblib + whc_model_metadata.json
├── notebooks/
│   ├── comfort_climate/      <- comfort_climate_index_experiment.ipynb
│   └── weather_hazard/       <- weather_hazard_category_experiment.ipynb
├── reports/
│   └── figures/              <- plots saved by the notebooks
├── weather_ml/               <- reusable project code
│   ├── config.py             <- location, dates, relative paths, seed
│   ├── dataset.py            <- API download + daily aggregation
│   ├── targets.py            <- CCI / WHI / WHC formulas (from custom package)
│   ├── features.py           <- leakage-safe features (from custom package)
│   └── modeling.py           <- time-based split with purge gap, artefact saving
├── tests/                    <- unit tests for formulas and aggregation
├── pyproject.toml
└── README.md
```

## Setup

Python 3.12 is required. The library versions are pinned so that the saved models load identically in the API.

```bash
git clone https://github.com/KD0210/sydney-weather-ml-api.git
cd sydney-weather-ml-api/experiments
python -m venv .venv
source .venv/bin/activate          # Windows: .venv\Scripts\activate
pip install --extra-index-url https://test.pypi.org/simple/ -e ".[dev]"
pytest                             # formula and aggregation tests
```

## Reproducing the experiments

```bash
jupyter notebook
```

Open and **Run All** in each notebook, in either order:

1. `notebooks/comfort_climate/comfort_climate_index_experiment.ipynb`
2. `notebooks/weather_hazard/weather_hazard_category_experiment.ipynb`

The notebooks must be started from their own folder (Jupyter's default). They add the project root to the path automatically.

- **Data:** the first run downloads hourly data for 2020-01-01 to 2025-12-31 from `https://archive-api.open-meteo.com/v1/archive` and caches it in `data/raw/`. No API key is needed.
- **Split:** train 2020–2023, validation 2024, test 2025. The split is chronological, with a purge gap equal to the forecast horizon. Data from 2026 onwards is never used.
- **Seed:** 42 for all models.
- **Outputs:** the models and metadata go to `models/<target>/`, the figures go to `reports/figures/<target>/`.

## Leakage prevention

- A row dated D contains only information available at the end of day D: same-day aggregates, lags and rolling windows ending at D, and calendar features.
- The targets are the CCI of D+1..D+3 and the WHC of D+7.
- Each notebook includes an automated check that modifies all data after a cut-off date and verifies that the features up to the cut-off do not change.
- Feature selection uses the training period only.

## Custom package (AT1, extended for AT2)

The reusable weather logic lives in my AT1 package, extended with a new `weather` module and published to TestPyPI as **`nba-features-25220462==0.2.0`** (https://test.pypi.org/project/nba-features-25220462/0.2.0/). The module contains daily aggregation, the CCI/WHI/WHC target formulas and the leakage-safe feature builder.

`weather_ml/targets.py`, `weather_ml/features.py` and `to_daily` in `weather_ml/dataset.py` import directly from this package. The same package is installed in the API, so training and serving use identical code. Only repository-specific items stay local: paths and API caching in `config.py`/`fetch_hourly`, and the split/save helpers in `modeling.py`.

## AI usage

Claude (Anthropic) was used to assist with code scaffolding and documentation. All code, results and explanations were reviewed and validated by the student.
