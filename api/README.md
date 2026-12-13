# Weather Intelligence API (FastAPI deployment)

See the [main README](../README.md) for the project overview.

**Live API (Render):** https://weather-intelligence-api-25220462.onrender.com

This is a FastAPI service that serves two trained machine learning models for Sydney, NSW (lat -33.8688, lon 151.2093):

- **Climate Comfort Index (CCI):** a regression model that forecasts CCI (0–100) for the 3 days after the input date.
- **Weather Hazard Category (WHC):** a multiclass classifier that forecasts the hazard class exactly 7 days after the input date.

For each request, the API retrieves the weather observations for the input date and the preceding ~20 days from Open-Meteo. It then builds the same leakage-safe features used in training (`weather_ml/features.py`) and runs the trained models stored in `models/`. No predictions are hard-coded.

## Endpoints

| Method | Endpoint | Description |
|---|---|---|
| GET | `/` | Project overview and API documentation |
| GET | `/health` | Health check (returns 503 if models failed to load) |
| GET | `/predict/index/comfort_climate?date=YYYY-MM-DD` | CCI for the next three days |
| GET | `/predict/category/weather_hazard?date=YYYY-MM-DD` | WHC exactly seven days after the date |
| GET | `/model-metadata` | Target, type, algorithm, horizon, features, importance and metrics for both models |

Interactive documentation is available at `/docs`.

### Example requests

```bash
curl "https://weather-intelligence-api-25220462.onrender.com/predict/index/comfort_climate?date=2025-01-01"
# {"input_date":"2025-01-01","predictions":{"comfort_climate":{"2025-01-02":..,"2025-01-03":..,"2025-01-04":..}}}

curl "https://weather-intelligence-api-25220462.onrender.com/predict/category/weather_hazard?date=2025-01-01"
# {"input_date":"2025-01-01","predictions":{"weather_hazard":{"2025-01-08":"Low Risk"}}}
```

### Error handling

| Situation | Status | Example message |
|---|---|---|
| Missing `date` parameter | 422 | `Missing required query parameter 'date' ...` |
| Wrong format or impossible date (`2025-02-30`, `01-01-2025`) | 422 | `Invalid date ... Use the format YYYY-MM-DD` |
| Date today or in the future (day not complete yet) | 422 | `Date ... is too recent ...` |
| Open-Meteo unavailable or history incomplete | 503 | `Could not retrieve weather history ...` |
| Models not loaded | 503 | `Models are not loaded: ...` |
| Unknown path | 404 | `Endpoint not found. Available endpoints: ...` |

## Run locally

Python 3.12:

```bash
git clone https://github.com/KD0210/sydney-weather-ml-api.git
cd sydney-weather-ml-api/api
python -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt     # includes nba-features-25220462 from TestPyPI
uvicorn app.main:app --reload            # http://127.0.0.1:8000/docs
```

Tests run offline, with Open-Meteo replaced by a fake data source:

```bash
pip install pytest httpx
pytest
```

## Docker

```bash
docker build -t weather-intelligence-api .
docker run -p 8000:8000 weather-intelligence-api
```

## Deploying on Render

1. On Render, choose **New → Web Service** and connect this GitHub repository.
2. **Runtime:** Docker. Render detects the `Dockerfile` automatically.
3. **Instance type:** Free.
4. Leave the start command empty. The Dockerfile runs `uvicorn app.main:app --host 0.0.0.0 --port $PORT`.
5. **Health check path:** `/health`.
6. Click **Deploy**. When the deploy finishes, check `/health` and update the URL at the top of this README.

Free Render instances sleep when idle, so the first request after a pause can take up to ~1 minute.

## Structure

```
├── app/
│   ├── main.py          <- FastAPI app, endpoints, validation, error handlers
│   └── predictor.py     <- model loading, Open-Meteo history retrieval, inference
├── models/
│   ├── comfort_climate/ <- cci_model.joblib + metadata
│   └── weather_hazard/  <- whc_model.joblib + metadata
├── weather_ml/          <- thin wrappers around the custom package nba-features-25220462 (TestPyPI)
├── tests/test_api.py
├── Dockerfile
├── requirements.txt
├── pyproject.toml
└── README.md
```

## Models

The models are trained in the [`experiments`](../experiments) folder on 2020–2024 and tested on 2025. Full metrics are returned by `/model-metadata`.

**Limitations:** the 7-day hazard category has limited skill and should not replace official Bureau of Meteorology warnings.

## AI usage

Claude (Anthropic) was used to assist with code scaffolding and documentation. The student reviewed and validated all work.
