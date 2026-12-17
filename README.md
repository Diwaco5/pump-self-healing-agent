# Autonomous Self-Healing MLOps Agent

[![MLOps Agent CI](https://github.com)](https://github.com)
![Google Cloud Run](https://shields.io)

> **Live API Endpoint:** `https://pump-self-healing-agent-1061944019006.us-central1.run.app`  
> **Interactive Docs:** `https://run.app`

An autonomous, event-driven MLOps Site Reliability Agent powered by **Google Gemini (`gemini-3.5-flash-lite`)**, **FastAPI**, and **Google Cloud Storage (GCS)**. Designed around industrial process-control feedback loops, the agent continuously monitors live pump telemetry for covariate drift, executes automated retraining with strict validation gates, archives backup model artifacts, and generates root-cause incident reports.

---

## System Architecture

```text
+-----------------------+       POST /agent/health-check       +--------------------------+

|  Cloud Scheduler /    | -----------------------------------> |     FastAPI Service      |
|  Monitoring Webhook   |                                      |  (Docker / Cloud Run)    |
+-----------------------+                                      +--------------------------+
                                                                            |
                                                                            v
                                                               +--------------------------+

                                                               |  Gemini Autonomous Loop  |
                                                               | (gemini-3.5-flash-lite)  |
                                                               +--------------------------+
                                                                    /                                                           1. Inspect Drift        /                  \  2. Self-Heal (If Drifted)
                                                                  v                    v
                                                       +--------------------+  +------------------------+

                                                       | check_data_drift() |  | retrain_and_validate() |
                                                       +--------------------+  +------------------------+

                                                                  |                        |
                                                                  |  3. Read / Archive /   |
                                                                  +---> Update Artifact <--+
                                                                            |
                                                                            v
                                                               +------------------------------+

                                                               |  Google Cloud Storage (GCS)  |
                                                               |  - models/production_model   |
                                                               |  - models/archive/model_*    |
                                                               +------------------------------+
```

---

## Engineering Highlights & Guardrails

* **Covariate Drift & Accuracy Monitoring:** Detects both prediction accuracy degradation (`< 0.85`) and upstream sensor distribution shifts (`pressure_psi` or `temp_f` mean shifts `> 15.0`) before silent model decay causes operational failures.
* **Validation Gatekeeping:** Enforces deterministic accuracy checks (`new_accuracy > old_accuracy`) in Python (`scikit-learn`) so the LLM orchestrator can never promote a degraded model into production.
* **Atomic Rollback Versioning:** Automatically copies the active production artifact to `gs://<bucket>/models/archive/model_<UTC_TIMESTAMP>.joblib` prior to overwriting `production_model.joblib`.
* **Containerized Microservice:** Packaged with a non-root `Dockerfile` and Pydantic-validated FastAPI endpoints ready for serverless deployment on Google Cloud Run.

---

## Project Structure

```text
pump-self-healing-agent/
├── Dockerfile              # Production container image (Python 3.11-slim, non-root user)
├── requirements.txt        # Pinned dependencies
├── .gitignore              # Excludes local artifacts, cache, and secrets
├── README.md               # System documentation and architecture
└── src/
    ├── __init__.py
    ├── agent.py            # GCS helpers, drift detection, retraining tools, and Gemini loop
    └── main.py             # FastAPI application (/health and /agent/health-check)
```

---

## Quickstart & Local Testing

### 1. Set Environment Variables
```bash
export GEMINI_API_KEY="your-gemini-api-key"
export GCP_PROJECT_ID="pump-agentic-mlops-2026"
export GCS_BUCKET_NAME="pump-agentic-models-5f8504"
```

### 2. Run the FastAPI Server
```bash
pip install -r requirements.txt
uvicorn src.main:app --host 0.0.0.0 --port 8080
```

### 3. Trigger an Autonomous Health Check
```bash
curl -X POST http://localhost:8080/agent/health-check \
  -H "Content-Type: application/json" \
  -d '{"trigger_reason": "Scheduled telemetry drift audit"}'
```

---

## Interview Talking Points (Process Control -> MLOps)
* **Why an Agent Instead of a Simple Cron Script?** A static script blindly retrains on schedule or fails silently when edge cases occur. Wrapping deterministic Python tools inside a reasoning loop lets the system weigh multiple telemetry signals, decide whether intervention is warranted, and produce human-readable root-cause incident summaries for on-call engineers.
* **Separation of Concerns:** The LLM never touches raw math or model weights—it acts strictly as the control-loop orchestrator, while `pandas`, `scikit-learn`, and `google-cloud-storage` handle all numerical execution and state persistence.
