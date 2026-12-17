import json
from unittest.mock import patch, MagicMock
from fastapi.testclient import TestClient
from sklearn.ensemble import RandomForestClassifier
from src.main import app
from src.agent import check_data_drift, get_telemetry_data

client = TestClient(app)

def test_service_health_endpoint():
    response = client.get("/health")
    assert response.status_code == 200
    assert response.json() == {"status": "ok", "service": "self-healing-mlops-agent"}

@patch("src.agent.load_model_from_gcs")
def test_check_data_drift_detects_shift(mock_load_model):
    # Train a quick dummy model on baseline telemetry
    X_train, y_train, _, _ = get_telemetry_data()
    dummy_model = RandomForestClassifier(n_estimators=10, random_state=42)
    dummy_model.fit(X_train, y_train)
    mock_load_model.return_value = dummy_model

    # Run drift detection tool
    result = json.loads(check_data_drift())
    assert result["status"] == "CRITICAL_DRIFT"
    assert result["pressure_mean_shift"] > 15.0
    assert result["temp_mean_shift"] > 15.0

@patch("src.main.run_health_check_agent")
def test_trigger_agent_endpoint(mock_agent):
    mock_agent.return_value = "Incident Report: Model retrained and validated."
    response = client.post(
        "/agent/health-check",
        json={"trigger_reason": "CI automated test"}
    )
    assert response.status_code == 200
    data = response.json()
    assert data["status"] == "completed"
    assert "Incident Report" in data["incident_report"]


@patch("src.agent.save_model_to_gcs")
@patch("src.agent.load_model_from_gcs")
def test_retrain_improves_or_maintains_accuracy(mock_load, mock_save):
    from src.agent import retrain_and_validate_model, get_telemetry_data
    from sklearn.dummy import DummyClassifier

    # Simulate a degraded baseline model that always predicts 0
    X_train, y_train, _, _ = get_telemetry_data()
    weak_model = DummyClassifier(strategy="most_frequent").fit(X_train, y_train)
    mock_load.return_value = weak_model
    mock_save.return_value = "gs://pump-agentic-models-5f8504/models/archive/test.joblib"

    result = json.loads(retrain_and_validate_model())
    assert result["action"] == "GCS_MODEL_UPDATED"
    assert result["new_accuracy"] > result["previous_accuracy"]
