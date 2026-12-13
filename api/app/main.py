"""Weather Intelligence API - AT2 Machine Learning as a Service (Kanishk Duggal, 25220462)."""
from __future__ import annotations

from contextlib import asynccontextmanager
from datetime import date, timedelta

from fastapi import FastAPI, HTTPException, Query, Request
from fastapi.exceptions import RequestValidationError
from fastapi.responses import JSONResponse
from starlette.exceptions import HTTPException as StarletteHTTPException

from app.predictor import (MIN_DATE, MODELS, DataUnavailable, latest_allowed_date,
                           predict_cci, predict_whc)

VERSION = "1.0.0"
GITHUB_URL = "https://github.com/KD0210/36120-26SP-AT2-25220462-api"
ENDPOINTS = ["/", "/health", "/predict/index/comfort_climate",
             "/predict/category/weather_hazard", "/model-metadata"]


@asynccontextmanager
async def lifespan(_: FastAPI):
    MODELS.load()
    yield


app = FastAPI(title="Weather Intelligence API", version=VERSION, lifespan=lifespan,
              description="Machine learning services for Sydney weather forecasting (CCI and WHC).")


# ---------- consistent JSON errors ----------
@app.exception_handler(StarletteHTTPException)
async def http_error(_: Request, exc: StarletteHTTPException):
    msg = exc.detail if exc.status_code != 404 or exc.detail != "Not Found" else \
        f"Endpoint not found. Available endpoints: {ENDPOINTS}"
    return JSONResponse(status_code=exc.status_code, content={"error": msg, "status_code": exc.status_code})


@app.exception_handler(RequestValidationError)
async def validation_error(_: Request, exc: RequestValidationError):
    missing = any(e.get("type") == "missing" for e in exc.errors())
    msg = ("Missing required query parameter 'date' (format YYYY-MM-DD), e.g. ?date=2025-01-01"
           if missing else "Invalid request parameters.")
    return JSONResponse(status_code=422, content={"error": msg, "status_code": 422})


def parse_date(value: str) -> date:
    try:
        d = date.fromisoformat(value.strip())
        if len(value.strip()) != 10:
            raise ValueError
    except ValueError:
        raise HTTPException(422, f"Invalid date '{value}'. Use the format YYYY-MM-DD, e.g. 2025-01-01.")
    latest = latest_allowed_date()
    if d > latest:
        raise HTTPException(422, f"Date {d} is too recent. The input day must be complete, so the latest "
                                 f"allowed date is {latest} (Sydney time).")
    if d < MIN_DATE:
        raise HTTPException(422, f"Date must be on or after {MIN_DATE}.")
    return d


def require_models():
    if not MODELS.ready:
        raise HTTPException(503, f"Models are not loaded: {MODELS.error}")


# ---------- endpoints ----------
@app.get("/")
def root():
    return {
        "project": "Weather Intelligence API",
        "description": "Machine learning services for weather forecasting in Sydney, NSW "
                       "(Open-Meteo historical data, lat -33.8688, lon 151.2093).",
        "version": VERSION,
        "author": {"name": "Kanishk Duggal", "student_id": "25220462"},
        "github": GITHUB_URL,
        "endpoints": ENDPOINTS,
        "prediction_targets": {
            "comfort_climate": {"endpoint": "/predict/index/comfort_climate", "type": "Regression",
                                "output": "Climate Comfort Index (0-100) for the next 3 days"},
            "weather_hazard": {"endpoint": "/predict/category/weather_hazard", "type": "Multiclass Classification",
                               "output": "Weather Hazard Category exactly 7 days after the input date",
                               "classes": ["Low Risk", "Moderate Risk", "High Risk", "Extreme Risk"]},
        },
        "input": "Query parameter 'date' in YYYY-MM-DD format, e.g. /predict/index/comfort_climate?date=2025-01-01",
        "docs": "/docs",
    }


@app.get("/health")
def health():
    if not MODELS.ready:
        return JSONResponse(status_code=503, content={"status": "unhealthy",
                            "message": "Weather Intelligence API is running but models failed to load",
                            "error": MODELS.error})
    return {"status": "healthy", "message": "Weather Intelligence API is running", "models_loaded": True}


@app.get("/predict/index/comfort_climate")
def predict_comfort_climate(date: str = Query(..., description="Prediction date, YYYY-MM-DD")):
    d = parse_date(date)
    require_models()
    try:
        preds = predict_cci(d)
    except DataUnavailable as exc:
        raise HTTPException(503, str(exc))
    return {"input_date": d.isoformat(), "predictions": {"comfort_climate": preds}}


@app.get("/predict/category/weather_hazard")
def predict_weather_hazard(date: str = Query(..., description="Prediction date, YYYY-MM-DD")):
    d = parse_date(date)
    require_models()
    try:
        preds = predict_whc(d)
    except DataUnavailable as exc:
        raise HTTPException(503, str(exc))
    return {"input_date": d.isoformat(), "predictions": {"weather_hazard": preds}}


@app.get("/model-metadata")
def model_metadata():
    require_models()
    return {"models": [MODELS.cci_meta, MODELS.whc_meta]}
