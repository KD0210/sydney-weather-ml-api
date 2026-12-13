# Sydney Weather Intelligence API (ML as a Service)

Two machine learning models for Sydney, deployed as a **live REST API** with **FastAPI, Docker and Render**:

| Endpoint | Model | Forecast |
|---|---|---|
| `/predict/index/comfort_climate` | Ridge regression | **Climate Comfort Index** (0–100: how pleasant it is to be outdoors) for each of the next 3 days |
| `/predict/category/weather_hazard` | Tuned XGBoost classifier | **Weather Hazard Category** (Low / Moderate / High / Extreme Risk) exactly 7 days ahead |

**Live API:** <https://weather-intelligence-api-25220462.onrender.com/docs>. It runs on a free instance, so the first request can take about a minute to wake it up.

> Individual project, UTS 36120 Advanced Machine Learning Application (Spring 2026), graded Distinction.

![Comfort index test performance](experiments/reports/figures/comfort_climate/cci_test_performance.png)

---

## Business problem

Weather APIs return a dozen raw numbers (temperature, humidity, wind, rain and so on), but most clients need **one decision-ready answer**:
- **Tourism, events and hospitality** want to know how pleasant the next few days will be, to plan activities and staffing.
- **Transport operators, councils and utilities** want a week's warning of disruptive weather, to pre-position crews and review events.

## What I built

| Area | Work |
|---|---|
| **Data pipeline** | Pulled 6 years (2020–2025) of hourly weather for Sydney from the Open-Meteo Historical API and aggregated it to **2,192 daily records** (mean, total or max per variable). |
| **Targets** | Implemented the comfort index and the hazard index/category formulas as tested, reusable code. |
| **Leakage-safe features** | Lags, rolling windows, day-to-day changes and seasonal (sin/cos) features, using **only data available at the end of the input day**. An automated check alters all future data and confirms that past features don't change. |
| **Validation** | Chronological split (train 2020–23, validate 2024, test 2025) with a purge gap equal to the forecast horizon. Every model was compared against **persistence, majority-class and monthly-climatology baselines**. |
| **Models** | Compared Ridge, Random Forest, Logistic Regression and XGBoost (default and tuned), selected on the validation year. |
| **Packaging** | Shared aggregation, target and feature code lives in my own Python package (published on TestPyPI), so **training and serving use identical code**. |
| **Deployment** | FastAPI app with `/`, `/health`, two prediction endpoints and `/model-metadata`. Clear 404/422/503 errors, Docker image, auto-deploy on Render, and **22 automated API tests** using an offline stand-in for Open-Meteo. |

## Results (unseen 2025 test year)

**Climate Comfort Index (Ridge regression)**

| Horizon | Model MAE | Persistence MAE | Improvement |
|---|---|---|---|
| t+1 | **6.43** | 7.70 | 16% |
| t+2 | **7.61** | 9.54 | 20% |
| t+3 | **7.74** | 10.04 | 23% |
| Average | **7.26** | 9.10 | **20.2% lower error** |

Ridge beat persistence on every horizon, and more complex models (Random Forest, XGBoost) added no benefit on validation. The strongest signals were the 14-day average comfort, today's comfort, and lagged dew point and humidity.

**Weather Hazard Category, 7 days ahead (tuned XGBoost)**

| Model | Macro-F1 | Balanced accuracy |
|---|---|---|
| Majority-class baseline | 0.143 | 0.250 |
| Persistence baseline | 0.241 | 0.241 |
| Monthly climatology baseline | **0.277** | **0.293** |
| Tuned XGBoost (deployed) | 0.250 | 0.253 |

**Honest finding:** forecasting hazard a full week ahead from local history alone has very little skill. The model beat the naive baselines but **not monthly climatology**, and it missed all 20 High/Extreme days in 2025. I report this openly in the API's `/model-metadata` too. Real improvement would need external forecast inputs (for example numerical weather model outputs) rather than more tuning.

![Hazard confusion matrix and feature importance](experiments/reports/figures/weather_hazard/whc_test_performance.png)

## Try the API

```bash
curl "https://weather-intelligence-api-25220462.onrender.com/predict/index/comfort_climate?date=2025-01-01"
# {"input_date":"2025-01-01","predictions":{"comfort_climate":{"2025-01-02":81.54,"2025-01-03":78.62,"2025-01-04":77.82}}}

curl "https://weather-intelligence-api-25220462.onrender.com/predict/category/weather_hazard?date=2025-01-01"
```

## Repository structure

```
experiments/        data download, EDA, feature engineering, model selection and evaluation
  notebooks/        comfort_climate/ · weather_hazard/   (one notebook per target)
  weather_ml/       config, dataset, targets, features, modelling helpers
  models/           trained models + metadata
  reports/figures/  charts produced by the notebooks
  tests/            formula and aggregation tests
api/                FastAPI service, Dockerfile and 22 endpoint tests
```

See [`experiments/README.md`](experiments/README.md) and [`api/README.md`](api/README.md) for setup, Docker and deployment details.

## Tech stack

Python · pandas · NumPy · scikit-learn · XGBoost · FastAPI · Uvicorn · Docker · Render · pytest · Open-Meteo API · Matplotlib
