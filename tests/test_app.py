from fastapi.testclient import TestClient

from src.app import app

client = TestClient(app)


def test_health():
    response = client.get("/health")
    assert response.status_code == 200
    assert response.json() == {"status": "ok"}


def test_predict_returns_positive_number():
    trip = {"PULocationID": 161, "DOLocationID": 236, "trip_distance": 2.5}
    response = client.post("/predict", json=trip)
    assert response.status_code == 200
    assert response.json()["predicted_duration_minutes"] > 0


def test_longer_trip_takes_longer():
    short = {"PULocationID": 161, "DOLocationID": 236, "trip_distance": 1.0}
    long = {"PULocationID": 161, "DOLocationID": 236, "trip_distance": 10.0}
    short_pred = client.post("/predict", json=short).json()["predicted_duration_minutes"]
    long_pred = client.post("/predict", json=long).json()["predicted_duration_minutes"]
    assert long_pred > short_pred


def test_predict_rejects_bad_input():
    trip = {"PULocationID": "abc", "DOLocationID": 236, "trip_distance": 2.5}
    response = client.post("/predict", json=trip)
    assert response.status_code == 422
