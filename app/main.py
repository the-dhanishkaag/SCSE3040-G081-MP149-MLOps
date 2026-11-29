
import json
import logging
import sys
import time
from contextlib import asynccontextmanager
from datetime import datetime, timezone
from pathlib import Path

import joblib
import pandas as pd

from fastapi import FastAPI, HTTPException, Request
from fastapi.exceptions import RequestValidationError
from fastapi.responses import JSONResponse
from pydantic import BaseModel, Field


# ---------------- LOGGING CONFIGURATION ----------------

class JsonFormatter(logging.Formatter):
    def format(self, record: logging.LogRecord) -> str:
        log_record = {
            "timestamp": datetime.now(timezone.utc).isoformat(),
            "level": record.levelname,
            "logger": record.name,
            "message": record.getMessage(),
        }
        for key in ("event", "predicted_catch_kg", "latency_ms", "status_code", "path"):
            if hasattr(record, key):
                log_record[key] = getattr(record, key)
        if record.exc_info:
            log_record["exception"] = self.formatException(record.exc_info)
        return json.dumps(log_record)


def configure_logging() -> logging.Logger:
    handler = logging.StreamHandler(sys.stdout)
    handler.setFormatter(JsonFormatter())
    root_logger = logging.getLogger()
    root_logger.handlers.clear()
    root_logger.addHandler(handler)
    root_logger.setLevel(logging.INFO)
    return logging.getLogger(__name__)


logger = configure_logging()


# ---------------- MODEL CONFIGURATION ----------------

BASE_DIR = Path(__file__).resolve().parents[1]
MODEL_PATH = BASE_DIR / "models" / "model_v2.joblib"

BOAT_MAPPING = {
    "trawler": "trawler",
    "tra.": "trawler",
    "country boat": "country_boat",
    "country_boat": "country_boat",
    "cou.": "country_boat",
    "motorised": "motorised",
    "mot.": "motorised",
}


# ---------------- INPUT VALIDATION ----------------

class PredictionInput(BaseModel):
    trip_hours: float = Field(ge=0, le=35)
    distance_from_shore_km: float = Field(ge=1)
    crew: int = Field(ge=1)
    wave_height_m: float = Field(ge=0)
    water_temp_c: float
    net_length_m: float = Field(ge=0)

    boat: str = Field(min_length=1)
    harbour: str = Field(min_length=1)


# ---------------- MODEL LOADING ----------------

@asynccontextmanager
async def lifespan(app: FastAPI):
    logger.info("Starting Fishing Boat Catch Prediction API")

    try:
        app.state.model = joblib.load(MODEL_PATH)
        logger.info("V2 model loaded successfully from %s", MODEL_PATH)

    except FileNotFoundError:
        app.state.model = None
        logger.error("Model file not found: %s", MODEL_PATH)

    except Exception:
        app.state.model = None
        logger.exception("Failed to load the prediction model")

    yield

    logger.info("Shutting down Fishing Boat Catch Prediction API")


# ---------------- CREATE FASTAPI APP ----------------

app = FastAPI(
    title="Fishing Boat Catch Prediction API",
    description="Predict fishing boat catch quantity using the trained V2 ML model.",
    version="1.0.0",
    lifespan=lifespan
)


# ---------------- VALIDATION ERROR LOGGING ----------------

@app.exception_handler(RequestValidationError)
async def validation_exception_handler(
    request: Request,
    exc: RequestValidationError
):
    logger.warning(
        "Request validation failed for %s %s",
        request.method,
        request.url.path
    )

    return JSONResponse(
        status_code=422,
        content={"detail": exc.errors()}
    )


# ---------------- HOME ENDPOINT ----------------

@app.get("/")
def home():
    return {
        "message": "Fishing Boat Catch Prediction API is running!"
    }


# ---------------- HEALTH ENDPOINT ----------------

@app.get("/health")
def health():
    model_loaded = app.state.model is not None

    return {
        "status": "ok" if model_loaded else "degraded",
        "api_running": True,
        "model_loaded": model_loaded
    }


# ---------------- PREDICTION ENDPOINT ----------------

@app.post("/predict")
def predict(data: PredictionInput, request: Request):
    start_time = time.perf_counter()

    model = request.app.state.model

    if model is None:
        logger.error(
            "Prediction unavailable because model is not loaded",
            extra={"event": "prediction_error", "status_code": 503, "path": "/predict"}
        )
        raise HTTPException(
            status_code=503,
            detail="Prediction model is currently unavailable"
        )

    try:
        normalized_boat = BOAT_MAPPING.get(
            data.boat.strip().lower(),
            data.boat.strip().lower()
        )
        input_data = pd.DataFrame([{
            "trip_hours": data.trip_hours,
            "distance_from_shore_km": data.distance_from_shore_km,
            "crew": data.crew,
            "wave_height_m": data.wave_height_m,
            "water_temp_c": data.water_temp_c,
            "net_length_m": data.net_length_m,
            "boat": normalized_boat,
            "harbour": data.harbour.strip()
        }])

        prediction = model.predict(input_data)

        predicted_catch = round(float(prediction[0]), 2)
        latency_ms = round((time.perf_counter() - start_time) * 1000, 2)

        logger.info(
            "Prediction completed",
            extra={
                "event": "prediction",
                "predicted_catch_kg": predicted_catch,
                "latency_ms": latency_ms,
                "status_code": 200,
                "path": "/predict"
            }
        )

        return {
            "predicted_catch_kg": predicted_catch,
            "unit": "kg"
        }

    except Exception:
        logger.exception(
            "Unexpected error during prediction",
            extra={"event": "prediction_error", "status_code": 500, "path": "/predict"}
        )

        raise HTTPException(
            status_code=500,
            detail="An error occurred while generating the prediction"
        )
