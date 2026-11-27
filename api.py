"""
Production REST API for Flight Delay Prediction & Aviation Analytics.
Built with FastAPI, Pydantic, and Scikit-Learn / XGBoost.
Provides Swagger UI documentation at /docs.
"""
from fastapi import FastAPI, HTTPException
from pydantic import BaseModel, Field
import joblib
import pandas as pd
import numpy as np
from pathlib import Path
from typing import Optional, List, Dict, Any

from src.config import MODELS_DIR, PROCESSED_DATA_DIR
from src.weather_api import fetch_live_airport_weather

app = FastAPI(
    title="Flight Delay Prediction API",
    description="Production-grade Aviation Intelligence REST API for real-time flight delay risk classification and MLOps deployment.",
    version="2.0.0",
)

# Load artifacts
PREPROCESSOR_PATH = PROCESSED_DATA_DIR / "preprocessor.joblib"
XGB_MODEL_PATH = MODELS_DIR / "xgboost_model.joblib"
RF_MODEL_PATH = MODELS_DIR / "random_forest_model.joblib"
LR_MODEL_PATH = MODELS_DIR / "logistic_regression_model.joblib"
LGBM_MODEL_PATH = MODELS_DIR / "lightgbm_model.joblib"

preprocessor = joblib.load(PREPROCESSOR_PATH) if PREPROCESSOR_PATH.exists() else None
models = {
    "xgboost": joblib.load(XGB_MODEL_PATH) if XGB_MODEL_PATH.exists() else None,
    "random_forest": joblib.load(RF_MODEL_PATH) if RF_MODEL_PATH.exists() else None,
    "logistic_regression": joblib.load(LR_MODEL_PATH) if LR_MODEL_PATH.exists() else None,
    "lightgbm": joblib.load(LGBM_MODEL_PATH) if LGBM_MODEL_PATH.exists() else None,
}


class FlightInput(BaseModel):
    airline: str = Field(default="Delta Air Lines", description="Operating carrier name")
    origin_airport: str = Field(default="ORD", description="3-letter IATA origin hub code")
    destination_airport: str = Field(default="LAX", description="3-letter IATA destination code")
    departure_hour: int = Field(default=17, ge=0, le=23, description="Scheduled departure hour (0-23)")
    month: int = Field(default=7, ge=1, le=12, description="Travel month (1-12)")
    day_of_week: int = Field(default=4, ge=0, le=6, description="Day of week (0=Mon, 6=Sun)")
    is_weekend: int = Field(default=0, ge=0, le=1, description="1 if weekend else 0")
    weather_condition: str = Field(default="Thunderstorm", description="Forecast weather: Clear, Rain, Fog, Snow, Thunderstorm")
    congestion_level: str = Field(default="High", description="Airport traffic: Low, Medium, High, Severe")
    turnaround_time_mins: float = Field(default=35.0, ge=15.0, le=180.0, description="Gate turnaround duration in minutes")
    distance_km: float = Field(default=1800.0, description="Flight route distance in km")
    scheduled_flight_duration_mins: float = Field(default=170.0, description="Scheduled block flight duration in minutes")
    model_name: Optional[str] = Field(default="xgboost", description="Model: xgboost, random_forest, lightgbm, logistic_regression")


class PredictionResponse(BaseModel):
    predicted_delay: int = Field(description="1 if Delay >= 15 min, 0 if On-Time")
    delay_status: str = Field(description="DELAYED (>= 15 MINS) or ON-TIME (< 15 MINS)")
    delay_probability: float = Field(description="Calibrated probability of delay (0.0 to 1.0)")
    risk_level: str = Field(description="LOW, MODERATE, or HIGH")
    model_used: str
    key_drivers: List[str]


@app.get("/", tags=["General"])
def root():
    return {
        "service": "Flight Delay Prediction API",
        "status": "online",
        "documentation": "/docs",
        "available_models": list(models.keys()),
    }


@app.get("/health", tags=["General"])
def health_check():
    return {
        "status": "healthy",
        "models_loaded": {k: (v is not None) for k, v in models.items()},
        "preprocessor_loaded": preprocessor is not None,
    }


@app.get("/weather/{airport_code}", tags=["Aviation Weather"])
def get_live_airport_weather(airport_code: str):
    """Fetch live meteorological condition from Open-Meteo for an airport hub."""
    result = fetch_live_airport_weather(airport_code.upper())
    if not result.get("success", False):
        raise HTTPException(status_code=404, detail=result.get("error", "Airport weather unavailable"))
    return result


@app.post("/predict", response_model=PredictionResponse, tags=["Inference"])
def predict_flight_delay(flight: FlightInput):
    """Predict departure delay probability (>= 15 minutes) for a commercial flight."""
    if preprocessor is None:
        raise HTTPException(status_code=500, detail="Preprocessor pipeline not initialized.")

    selected_model_key = flight.model_name.lower() if flight.model_name else "xgboost"
    model = models.get(selected_model_key)
    if model is None:
        model = models.get("xgboost") or models.get("random_forest")
        selected_model_key = "xgboost"

    input_df = pd.DataFrame([{
        "airline": flight.airline,
        "origin_airport": flight.origin_airport,
        "destination_airport": flight.destination_airport,
        "departure_hour": flight.departure_hour,
        "month": flight.month,
        "day_of_week": flight.day_of_week,
        "is_weekend": flight.is_weekend,
        "weather_condition": flight.weather_condition,
        "congestion_level": flight.congestion_level,
        "turnaround_time_mins": flight.turnaround_time_mins,
        "distance_km": flight.distance_km,
        "scheduled_flight_duration_mins": flight.scheduled_flight_duration_mins,
    }])

    feat_names = preprocessor.get_feature_names_out()
    X_trans_raw = preprocessor.transform(input_df)
    X_trans = pd.DataFrame(X_trans_raw, columns=feat_names)

    pred_class = int(model.predict(X_trans)[0])
    pred_prob = float(model.predict_proba(X_trans)[0, 1])

    risk = "HIGH" if pred_prob >= 0.65 else ("MODERATE" if pred_prob >= 0.35 else "LOW")
    status = "DELAYED (>= 15 MINS)" if pred_class == 1 or pred_prob >= 0.50 else "ON-TIME (< 15 MINS)"

    # Identify primary drivers
    drivers = []
    if flight.weather_condition in ["Thunderstorm", "Snow"]:
        drivers.append(f"Adverse weather warning: {flight.weather_condition}")
    if flight.congestion_level in ["High", "Severe"]:
        drivers.append(f"Ground congestion at {flight.origin_airport}: {flight.congestion_level}")
    if flight.turnaround_time_mins < 42:
        drivers.append(f"Compressed gate turnaround: {flight.turnaround_time_mins} min buffer")
    if 16 <= flight.departure_hour <= 20:
        drivers.append(f"Evening peak departure cascade: {flight.departure_hour:02d}:00")

    if not drivers:
        drivers.append("Nominal operational buffers and favorable weather conditions.")

    return PredictionResponse(
        predicted_delay=pred_class,
        delay_status=status,
        delay_probability=round(pred_prob, 4),
        risk_level=risk,
        model_used=selected_model_key,
        key_drivers=drivers,
    )
