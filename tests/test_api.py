
import json
import logging

from fastapi.testclient import TestClient

from app.main import JsonFormatter, app


def test_home():
    with TestClient(app) as client:
        response = client.get("/")

        assert response.status_code == 200
        assert "API is running" in response.json()["message"]


def test_health():
    with TestClient(app) as client:
        response = client.get("/health")

        assert response.status_code == 200
        assert response.json()["status"] == "ok"
        assert response.json()["api_running"] is True
        assert response.json()["model_loaded"] is True


def test_predict():
    with TestClient(app) as client:
        data = {
            "trip_hours": 5.5,
            "distance_from_shore_km": 12.0,
            "crew": 4,
            "wave_height_m": 1.2,
            "water_temp_c": 25.5,
            "net_length_m": 812.0,
            "boat": "Trawler",
            "harbour": "North Jetty"
        }

        response = client.post("/predict", json=data)

        assert response.status_code == 200
        assert "predicted_catch_kg" in response.json()
        assert response.json()["unit"] == "kg"


def test_invalid_input():
    with TestClient(app) as client:
        data = {
            "trip_hours": -5,
            "distance_from_shore_km": 12.0,
            "crew": 4,
            "wave_height_m": 1.2,
            "water_temp_c": 25.5,
            "net_length_m": 812.0,
            "boat": "Trawler",
            "harbour": "North Jetty"
        }

        response = client.post("/predict", json=data)

        assert response.status_code == 422


def test_trip_hours_above_35_rejected():
    with TestClient(app) as client:
        data = {
            "trip_hours": 36.0,
            "distance_from_shore_km": 12.0,
            "crew": 4,
            "wave_height_m": 1.2,
            "water_temp_c": 25.5,
            "net_length_m": 812.0,
            "boat": "trawler",
            "harbour": "North Jetty"
        }

        response = client.post("/predict", json=data)

        assert response.status_code == 422


def test_distance_below_1_rejected():
    with TestClient(app) as client:
        data = {
            "trip_hours": 5.5,
            "distance_from_shore_km": 0.5,
            "crew": 4,
            "wave_height_m": 1.2,
            "water_temp_c": 25.5,
            "net_length_m": 812.0,
            "boat": "trawler",
            "harbour": "North Jetty"
        }

        response = client.post("/predict", json=data)

        assert response.status_code == 422


def test_json_formatter_outputs_valid_json():
    formatter = JsonFormatter()
    record = logging.LogRecord(
        name="app.main",
        level=logging.INFO,
        pathname=__file__,
        lineno=1,
        msg="Prediction completed",
        args=(),
        exc_info=None,
    )
    record.event = "prediction"
    record.predicted_catch_kg = 294.06
    payload = json.loads(formatter.format(record))
    assert payload["message"] == "Prediction completed"
    assert payload["event"] == "prediction"
    assert payload["predicted_catch_kg"] == 294.06


def test_missing_model_returns_503():
    with TestClient(app) as client:
        original_model = app.state.model

        try:
            app.state.model = None

            data = {
                "trip_hours": 5.5,
                "distance_from_shore_km": 12.0,
                "crew": 4,
                "wave_height_m": 1.2,
                "water_temp_c": 25.5,
                "net_length_m": 812.0,
                "boat": "Trawler",
                "harbour": "North Jetty"
            }

            response = client.post("/predict", json=data)

            assert response.status_code == 503

        finally:
            app.state.model = original_model
