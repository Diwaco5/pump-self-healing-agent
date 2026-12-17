import json
from unittest.mock import patch
from fastapi.testclient import TestClient
from sklearn.ensemble import RandomForestClassifier
from sklearn.dummy import DummyClassifier
from src.main import app
from src.agent import check_data_drift, retrain_and_validate_model, get_telemetry_data

client = TestClient(app)

def test_service_health_endpoint():
    response = client.get("/health")
    assert response.status_code == 200
    assert response.json()["status"] == "ok"

def test_trigger_agent_rejects_unauthorized():
    response = client.post(
        "/agent/health-check",
        json={"trigger_reason": "Unauthorized probe"}
    )
    assert response.status_code == 401

@patch("src.agent.load_model_from_gcs")
def test_check_data_drift_detects_shift(mock_load_model):
    X_train, y_train, _, _ = get_telemetry_data()
    dummy_model = RandomForestClassifier(n_estimators=10, random_state=42)
    dummy_model.fit(X_train, y_train)
    mock_load_model.return_value = dummy_model

    result = json.loads(check_data_drift())
    assert result["status"] == "CRITICAL_DRIFT"
    assert result["pressure_ks_stat"] > 0.25
    assert result["temp_ks_stat"] > 0.25
    assert result["data_quality"]["quarantined_rows"] == 0

@patch("src.main.run_health_check_agent")
def test_trigger_agent_endpoint_authorized(mock_agent):
    mock_agent.return_value = "Incident Report: Candidate staged for approval."
    response = client.post(
        "/agent/health-check",
        headers={"X-API-Key": "dev-local-key"},
        json={"trigger_reason": "CI automated test"}
    )
    assert response.status_code == 200
    assert response.json()["status"] == "completed"

@patch("src.agent.stage_candidate_model")
@patch("src.agent.load_model_from_gcs")
def test_retrain_stages_candidate_model(mock_load, mock_stage):
    X_train, y_train, _, _ = get_telemetry_data()
    weak_model = DummyClassifier(strategy="most_frequent").fit(X_train, y_train)
    mock_load.return_value = weak_model
    mock_stage.return_value = ("candidate_20261216_120000", "gs://pump-agentic-models-5f8504/models/staging/candidate_20261216_120000.joblib")

    result = json.loads(retrain_and_validate_model())
    assert result["action"] == "MODEL_STAGED_FOR_HUMAN_APPROVAL"
    assert result["candidate_id"] == "candidate_20261216_120000"
    assert result["new_accuracy"] > result["previous_accuracy"]

@patch("src.main.promote_staged_model")
def test_human_approval_promotes_model(mock_promote):
    mock_promote.return_value = {
        "status": "PROMOTED",
        "candidate_id": "candidate_20261216_120000",
        "archived_backup": "gs://pump-agentic-models-5f8504/models/archive/model_v1.joblib",
        "production_uri": "gs://pump-agentic-models-5f8504/models/production_model.joblib",
    }
    response = client.post(
        "/agent/approve-model",
        headers={"X-API-Key": "dev-local-key"},
        json={"candidate_id": "candidate_20261216_120000", "approved_by": "chinasa@mlops.dev"}
    )
    assert response.status_code == 200
    assert response.json()["status"] == "PROMOTED"


def test_validator_quarantines_bar_unit_mismatch():
    import pandas as pd
    from src.validator import validate_and_clean_telemetry

    # Simulate 9 normal PSI readings + 1 reading accidentally sent in bar (7.2 bar)
    batch = pd.DataFrame({
        "pressure_psi": [101.0, 105.0, 7.2, 99.5, 103.2, 108.0, 100.4, 102.1, 104.8, 106.3],
        "temp_f":       [180.0, 185.0, 182.0, 179.0, 184.0, 188.0, 181.0, 183.0, 186.0, 187.0],
    })

    clean_df, report = validate_and_clean_telemetry(batch)
    assert len(clean_df) == 9
    assert report["unit_mismatch_rows"] == 1
    assert report["quarantined_rows"] == 1
