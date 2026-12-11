"""The FastAPI service."""

from __future__ import annotations

import pytest
from fastapi.testclient import TestClient

from pdmaint import service


@pytest.fixture
def client(bundle):
    service.set_bundle(bundle)
    return TestClient(service.app)


def test_health_reports_the_loaded_model(client):
    body = client.get("/health").json()
    assert body["status"] == "ok"
    assert body["model_loaded"] is True
    assert body["model"] == "test_gbm"
    assert body["threshold"] == 0.5


def test_predict_scores_a_reading(client):
    payload = {
        "air_temperature_k": 298.1,
        "process_temperature_k": 308.6,
        "rotational_speed_rpm": 1400,
        "torque_nm": 60.0,
        "tool_wear_min": 210,
        "product_type": "L",
    }
    body = client.post("/predict", json=payload).json()
    assert 0.0 <= body["probability"] <= 1.0
    assert body["decision"] in {"flag", "pass"}
    assert set(body["mode_probabilities"]) == {"TWF", "HDF", "PWF", "OSF", "RNF"}


def test_predict_can_return_a_brief(client):
    payload = {
        "air_temperature_k": 298.1,
        "process_temperature_k": 308.6,
        "rotational_speed_rpm": 1400,
        "torque_nm": 60.0,
        "tool_wear_min": 210,
        "product_type": "L",
        "include_brief": True,
    }
    body = client.post("/predict", json=payload).json()
    assert body["brief"].startswith("# Maintenance brief")


def test_predict_rejects_out_of_range_readings(client):
    payload = {
        "air_temperature_k": 298.1,
        "process_temperature_k": 308.6,
        "rotational_speed_rpm": 1400,
        "torque_nm": 9999,
        "tool_wear_min": 210,
    }
    assert client.post("/predict", json=payload).status_code == 422


def test_predict_rejects_an_unknown_product_type(client):
    payload = {
        "air_temperature_k": 298.1,
        "process_temperature_k": 308.6,
        "rotational_speed_rpm": 1400,
        "torque_nm": 40,
        "tool_wear_min": 10,
        "product_type": "Z",
    }
    assert client.post("/predict", json=payload).status_code == 422


def test_missing_model_gives_a_503(monkeypatch, tmp_path):
    monkeypatch.setattr(service, "_BUNDLE", None)
    monkeypatch.setenv("PDM_MODEL_PATH", str(tmp_path / "absent.pkl"))
    client = TestClient(service.app)
    payload = {
        "air_temperature_k": 298.1,
        "process_temperature_k": 308.6,
        "rotational_speed_rpm": 1400,
        "torque_nm": 40,
        "tool_wear_min": 10,
    }
    response = client.post("/predict", json=payload)
    assert response.status_code == 503
    assert "pdmaint all" in response.json()["detail"]
