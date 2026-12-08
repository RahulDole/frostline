import pytest
from fastapi.testclient import TestClient

from app.main import app


FROSTY_READING = {
    "air_temp_c": 1.5,
    "dew_point_c": -1.0,
    "wind_speed_ms": 0.8,
    "cloud_cover_pct": 10,
}

MILD_READING = {
    "air_temp_c": 9.0,
    "dew_point_c": 4.0,
    "wind_speed_ms": 3.5,
    "cloud_cover_pct": 80,
}


@pytest.fixture
def client():
    with TestClient(app) as test_client:
        yield test_client


def test_health_is_ok(client):
    response = client.get("/health")
    assert response.status_code == 200

    payload = response.json()
    assert payload["status"] == "ok"
    assert payload["model_version"] == "frost-lr-2026.09"
    assert "git_sha" in payload


def test_predict_returns_valid_verdict(client):
    response = client.post("/predict", json=FROSTY_READING)
    assert response.status_code == 200

    payload = response.json()
    assert 0.0 <= payload["frost_probability"] <= 1.0
    assert payload["threshold"] == 0.35
    assert isinstance(payload["alert"], bool)


def test_frosty_night_scores_higher_than_mild_one(client):
    frosty_resp = client.post("/predict", json=FROSTY_READING)
    mild_resp = client.post("/predict", json=MILD_READING)

    assert frosty_resp.status_code == 200
    assert mild_resp.status_code == 200

    frosty_data = frosty_resp.json()
    mild_data = mild_resp.json()

    assert frosty_data["frost_probability"] > mild_data["frost_probability"]
    assert frosty_data["alert"] is True
    assert mild_data["alert"] is False


@pytest.mark.parametrize(
    "invalid_reading",
    [
        # Negative wind speed (< 0)
        {**FROSTY_READING, "wind_speed_ms": -0.5},
        # Cloud cover above 100 (> 100)
        {**FROSTY_READING, "cloud_cover_pct": 105},
        # Air temp below -30
        {**FROSTY_READING, "air_temp_c": -35.0},
        # Dew point above 35
        {**FROSTY_READING, "dew_point_c": 40.0},
    ],
)
def test_impossible_reading_is_rejected(client, invalid_reading):
    response = client.post("/predict", json=invalid_reading)
    assert response.status_code == 422
