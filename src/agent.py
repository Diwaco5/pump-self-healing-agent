import io
import os
import json
import logging
import joblib
import numpy as np
import pandas as pd
from datetime import datetime, timezone
from scipy.stats import ks_2samp
from google import genai
from google.genai import types
from google.cloud import storage
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score
from src.validator import validate_and_clean_telemetry

# Configure structured JSON logging for Cloud Run
logger = logging.getLogger("mlops-agent")
logger.setLevel(logging.INFO)
if not logger.handlers:
    handler = logging.StreamHandler()
    logger.addHandler(handler)

def log_event(severity: str, event: str, **details):
    payload = {
        "timestamp": datetime.now(timezone.utc).isoformat(),
        "severity": severity,
        "event": event,
        **details,
    }
    logger.info(json.dumps(payload))

PROJECT_ID = os.getenv("GCP_PROJECT_ID", "pump-agentic-mlops-2026")
BUCKET_NAME = os.getenv("GCS_BUCKET_NAME", "pump-agentic-models-5f8504")
MODEL_BLOB_PATH = "models/production_model.joblib"
MAX_TOOL_CALLS_PER_RUN = 4

def get_storage_client():
    return storage.Client(project=PROJECT_ID)

def get_gemini_client():
    return genai.Client()

def get_telemetry_data():
    """Simulates baseline training telemetry and incoming unlabeled live sensor readings."""
    np.random.seed(42)
    X_train = pd.DataFrame({
        "pressure_psi": np.random.normal(100, 10, 500),
        "temp_f": np.random.normal(180, 15, 500),
    })
    y_train = ((X_train["pressure_psi"] > 112) | (X_train["temp_f"] > 200)).astype(int)

    X_live = pd.DataFrame({
        "pressure_psi": np.random.normal(125, 12, 200),
        "temp_f": np.random.normal(210, 18, 200),
    })
    y_delayed_labels = ((X_live["pressure_psi"] > 115) | (X_live["temp_f"] > 205)).astype(int)
    return X_train, y_train, X_live, y_delayed_labels

def load_model_from_gcs():
    bucket = get_storage_client().bucket(BUCKET_NAME)
    blob = bucket.blob(MODEL_BLOB_PATH)
    return joblib.load(io.BytesIO(blob.download_as_bytes()))

def stage_candidate_model(model) -> tuple[str, str]:
    """Uploads a newly validated model to GCS staging for human approval."""
    bucket = get_storage_client().bucket(BUCKET_NAME)
    candidate_id = datetime.now(timezone.utc).strftime("candidate_%Y%m%d_%H%M%S")
    staging_path = f"models/staging/{candidate_id}.joblib"
    staging_blob = bucket.blob(staging_path)

    buffer = io.BytesIO()
    joblib.dump(model, buffer)
    buffer.seek(0)
    staging_blob.upload_from_file(buffer, content_type="application/octet-stream")

    staging_uri = f"gs://{BUCKET_NAME}/{staging_path}"
    log_event("INFO", "MODEL_STAGED_FOR_APPROVAL", candidate_id=candidate_id, staging_uri=staging_uri)
    return candidate_id, staging_uri

def promote_staged_model(candidate_id: str) -> dict:
    """Human-in-the-loop promotion: archives current production model and promotes staged candidate."""
    bucket = get_storage_client().bucket(BUCKET_NAME)
    staging_path = f"models/staging/{candidate_id}.joblib"
    staging_blob = bucket.blob(staging_path)

    if not staging_blob.exists():
        raise FileNotFoundError(f"Staged candidate not found: gs://{BUCKET_NAME}/{staging_path}")

    prod_blob = bucket.blob(MODEL_BLOB_PATH)
    archive_uri = None
    if prod_blob.exists():
        timestamp = datetime.now(timezone.utc).strftime("%Y%m%d_%H%M%S")
        archive_path = f"models/archive/model_{timestamp}.joblib"
        bucket.copy_blob(prod_blob, bucket, archive_path)
        archive_uri = f"gs://{BUCKET_NAME}/{archive_path}"
        log_event("INFO", "MODEL_ARCHIVED", archive_uri=archive_uri)

    bucket.copy_blob(staging_blob, bucket, MODEL_BLOB_PATH)
    staging_blob.delete()
    prod_uri = f"gs://{BUCKET_NAME}/{MODEL_BLOB_PATH}"
    log_event("INFO", "MODEL_PROMOTED_BY_HUMAN", candidate_id=candidate_id, prod_uri=prod_uri)

    return {
        "status": "PROMOTED",
        "candidate_id": candidate_id,
        "archived_backup": archive_uri,
        "production_uri": prod_uri,
    }

def check_data_drift() -> str:
    """Validates telemetry quality and runs unsupervised KS drift tests without ground-truth labels."""
    X_train, _, X_live_raw, _ = get_telemetry_data()
    try:
        X_live, quality_report = validate_and_clean_telemetry(X_live_raw)
    except (ValueError, RuntimeError) as e:
        log_event("ERROR", "DATA_QUALITY_HALT", error=str(e))
        return json.dumps({"status": "DATA_QUALITY_HALT", "error": str(e)})

    model = load_model_from_gcs()
    p_ks_stat, p_pval = ks_2samp(X_train["pressure_psi"], X_live["pressure_psi"])
    t_ks_stat, t_pval = ks_2samp(X_train["temp_f"], X_live["temp_f"])

    baseline_fail_rate = float(model.predict(X_train).mean())
    live_fail_rate = float(model.predict(X_live).mean())
    pred_rate_shift = abs(live_fail_rate - baseline_fail_rate)

    has_drift = (
        (p_pval < 0.05 and p_ks_stat > 0.25)
        or (t_pval < 0.05 and t_ks_stat > 0.25)
        or (pred_rate_shift > 0.20)
    )
    status = "CRITICAL_DRIFT" if has_drift else "HEALTHY"
    log_event("WARNING" if has_drift else "INFO", "DRIFT_AUDIT_COMPLETED", status=status, p_ks=round(float(p_ks_stat), 3), t_ks=round(float(t_ks_stat), 3))

    return json.dumps({
        "gcs_artifact": f"gs://{BUCKET_NAME}/{MODEL_BLOB_PATH}",
        "data_quality": quality_report,
        "pressure_ks_stat": round(float(p_ks_stat), 3),
        "pressure_p_value": round(float(p_pval), 5),
        "temp_ks_stat": round(float(t_ks_stat), 3),
        "temp_p_value": round(float(t_pval), 5),
        "baseline_predicted_failure_rate": round(baseline_fail_rate, 3),
        "live_predicted_failure_rate": round(live_fail_rate, 3),
        "status": status,
    })

def retrain_and_validate_model() -> str:
    """Retrains the model on historical + newly labeled batch data, archives old model, and updates GCS."""
    X_train, y_train, X_live_raw, y_delayed_labels = get_telemetry_data()
    X_live, _ = validate_and_clean_telemetry(X_live_raw)
    y_live = y_delayed_labels.iloc[:len(X_live)]

    old_model = load_model_from_gcs()
    old_acc = accuracy_score(y_live, old_model.predict(X_live))

    X_combined = pd.concat([X_train, X_live], ignore_index=True)
    y_combined = pd.concat([y_train, y_live], ignore_index=True)

    new_model = RandomForestClassifier(random_state=42)
    new_model.fit(X_combined, y_combined)
    new_acc = accuracy_score(y_live, new_model.predict(X_live))

    if new_acc > old_acc:
        candidate_id, staging_uri = stage_candidate_model(new_model)
        return json.dumps({
            "action": "MODEL_STAGED_FOR_HUMAN_APPROVAL",
            "candidate_id": candidate_id,
            "staging_uri": staging_uri,
            "previous_accuracy": round(old_acc, 3),
            "new_accuracy": round(new_acc, 3),
            "next_step": "Call POST /agent/approve-model with this candidate_id to promote to production.",
        })
    log_event("INFO", "RETRAIN_REJECTED", old_acc=round(old_acc, 3), new_acc=round(new_acc, 3))
    return json.dumps({
        "action": "KEEP_OLD_MODEL",
        "reason": "New model did not outperform baseline.",
    })

def run_health_check_agent(trigger_reason: str = "Scheduled health check") -> str:
    """Executes the autonomous MLOps agent with a strict tool-call budget guardrail."""
    log_event("INFO", "AGENT_RUN_STARTED", trigger_reason=trigger_reason)
    tool_calls = {"count": 0}

    def guarded_drift_check() -> str:
        """Checks telemetry quality and statistical drift."""
        tool_calls["count"] += 1
        if tool_calls["count"] > MAX_TOOL_CALLS_PER_RUN:
            return json.dumps({"error": "MAX_TOOL_CALLS_EXCEEDED: Stop calling tools and summarize."})
        return check_data_drift()

    def guarded_retrain() -> str:
        """Retrains and validates the ML model if drift is critical."""
        tool_calls["count"] += 1
        if tool_calls["count"] > MAX_TOOL_CALLS_PER_RUN:
            return json.dumps({"error": "MAX_TOOL_CALLS_EXCEEDED: Stop calling tools and summarize."})
        return retrain_and_validate_model()

    system_instruction = (
        "You are an autonomous MLOps Site Reliability Agent. "
        "Monitor the production ML model using unsupervised statistical drift metrics and data quality reports. "
        "If status is DATA_QUALITY_HALT, do NOT retrain—report the sensor outage immediately. "
        "If status is CRITICAL_DRIFT, trigger retraining and validation once. "
        "Finish with a concise engineering incident report."
    )

    chat = get_gemini_client().chats.create(
        model="gemini-3.5-flash-lite",
        config=types.GenerateContentConfig(
            system_instruction=system_instruction,
            tools=[guarded_drift_check, guarded_retrain],
            temperature=0.1,
        ),
    )
    response = chat.send_message(f"Run MLOps health check. Context: {trigger_reason}")
    log_event("INFO", "AGENT_RUN_COMPLETED", total_tool_calls=tool_calls["count"])
    return response.text
