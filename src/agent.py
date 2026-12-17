import io
import os
import json
import joblib
import numpy as np
import pandas as pd
from datetime import datetime, timezone
from google import genai
from google.genai import types
from google.cloud import storage
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score

PROJECT_ID = os.getenv("GCP_PROJECT_ID", "pump-agentic-mlops-2026")
BUCKET_NAME = os.getenv("GCS_BUCKET_NAME", "pump-agentic-models-5f8504")
MODEL_BLOB_PATH = "models/production_model.joblib"

def get_storage_client():
    return storage.Client(project=PROJECT_ID)

def get_gemini_client():
    return genai.Client()

def get_telemetry_data():
    """Simulates baseline training telemetry and incoming live sensor readings."""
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
    y_live = ((X_live["pressure_psi"] > 115) | (X_live["temp_f"] > 205)).astype(int)
    return X_train, y_train, X_live, y_live

def load_model_from_gcs():
    bucket = get_storage_client().bucket(BUCKET_NAME)
    blob = bucket.blob(MODEL_BLOB_PATH)
    return joblib.load(io.BytesIO(blob.download_as_bytes()))

def save_model_to_gcs(model) -> str | None:
    bucket = get_storage_client().bucket(BUCKET_NAME)
    prod_blob = bucket.blob(MODEL_BLOB_PATH)
    archive_uri = None

    if prod_blob.exists():
        timestamp = datetime.now(timezone.utc).strftime("%Y%m%d_%H%M%S")
        archive_path = f"models/archive/model_{timestamp}.joblib"
        bucket.copy_blob(prod_blob, bucket, archive_path)
        archive_uri = f"gs://{BUCKET_NAME}/{archive_path}"

    buffer = io.BytesIO()
    joblib.dump(model, buffer)
    buffer.seek(0)
    prod_blob.upload_from_file(buffer, content_type="application/octet-stream")
    return archive_uri

def check_data_drift() -> str:
    """Downloads the live model from GCS and checks incoming sensor data for drift and accuracy."""
    X_train, _, X_live, y_live = get_telemetry_data()
    model = load_model_from_gcs()
    current_accuracy = accuracy_score(y_live, model.predict(X_live))

    pressure_shift = abs(X_live["pressure_psi"].mean() - X_train["pressure_psi"].mean())
    temp_shift = abs(X_live["temp_f"].mean() - X_train["temp_f"].mean())
    has_drift = (current_accuracy < 0.85) or (pressure_shift > 15.0) or (temp_shift > 15.0)

    return json.dumps({
        "gcs_artifact": f"gs://{BUCKET_NAME}/{MODEL_BLOB_PATH}",
        "current_model_accuracy": round(current_accuracy, 3),
        "pressure_mean_shift": round(pressure_shift, 2),
        "temp_mean_shift": round(temp_shift, 2),
        "status": "CRITICAL_DRIFT" if has_drift else "HEALTHY",
    })

def retrain_and_validate_model() -> str:
    """Retrains the model on combined data, archives the old artifact, and updates GCS if improved."""
    X_train, y_train, X_live, y_live = get_telemetry_data()
    old_model = load_model_from_gcs()
    old_acc = accuracy_score(y_live, old_model.predict(X_live))

    X_combined = pd.concat([X_train, X_live], ignore_index=True)
    y_combined = pd.concat([y_train, y_live], ignore_index=True)

    new_model = RandomForestClassifier(random_state=42)
    new_model.fit(X_combined, y_combined)
    new_acc = accuracy_score(y_live, new_model.predict(X_live))

    if new_acc > old_acc:
        archive_uri = save_model_to_gcs(new_model)
        return json.dumps({
            "action": "GCS_MODEL_UPDATED",
            "archived_backup": archive_uri,
            "gcs_uri": f"gs://{BUCKET_NAME}/{MODEL_BLOB_PATH}",
            "previous_accuracy": round(old_acc, 3),
            "new_accuracy": round(new_acc, 3),
        })
    return json.dumps({
        "action": "KEEP_OLD_MODEL",
        "reason": "New model did not outperform baseline.",
    })

def run_health_check_agent(trigger_reason: str = "Scheduled health check") -> str:
    """Executes the autonomous MLOps agent and returns its incident report."""
    system_instruction = (
        "You are an autonomous MLOps Site Reliability Agent. "
        "Monitor the production ML model, diagnose data drift, and self-heal if drift is critical. "
        "Always inspect drift metrics first. Finish with a concise incident report."
    )

    chat = get_gemini_client().chats.create(
        model="gemini-3.5-flash-lite",
        config=types.GenerateContentConfig(
            system_instruction=system_instruction,
            tools=[check_data_drift, retrain_and_validate_model],
            temperature=0.1,
        ),
    )
    response = chat.send_message(f"Run MLOps health check. Context: {trigger_reason}")
    return response.text
