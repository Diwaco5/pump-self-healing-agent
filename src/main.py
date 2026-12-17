import os
from fastapi import FastAPI, HTTPException, Security, status
from fastapi.security import APIKeyHeader
from pydantic import BaseModel, Field
from src.agent import run_health_check_agent, promote_staged_model

app = FastAPI(
    title="Self-Healing MLOps Agent API",
    description="Autonomous Gemini-powered agent with data quality gates, KS drift tests, and HITL model promotion.",
    version="2.0.0",
)

API_KEY_HEADER = APIKeyHeader(name="X-API-Key", auto_error=False)

def verify_api_key(api_key: str = Security(API_KEY_HEADER)):
    expected_key = os.getenv("AGENT_ADMIN_KEY", "dev-local-key")
    if not api_key or api_key != expected_key:
        raise HTTPException(
            status_code=status.HTTP_401_UNAUTHORIZED,
            detail="Invalid or missing X-API-Key header",
        )
    return api_key

class HealthCheckRequest(BaseModel):
    trigger_reason: str = Field(
        default="Scheduled telemetry audit",
        description="Reason or alert source triggering the agent run.",
    )

class HealthCheckResponse(BaseModel):
    status: str
    incident_report: str

class ModelApprovalRequest(BaseModel):
    candidate_id: str = Field(..., description="Staged candidate ID returned by the agent incident report.")
    approved_by: str = Field(..., description="Name or email of the engineer approving promotion.")

@app.get("/health")
def service_health():
    return {"status": "ok", "service": "self-healing-mlops-agent", "version": "2.0.0"}

@app.post(
    "/agent/health-check",
    response_model=HealthCheckResponse,
    dependencies=[Security(verify_api_key)],
)
def trigger_agent(payload: HealthCheckRequest):
    try:
        report = run_health_check_agent(trigger_reason=payload.trigger_reason)
        return HealthCheckResponse(status="completed", incident_report=report)
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))

@app.post(
    "/agent/approve-model",
    dependencies=[Security(verify_api_key)],
)
def approve_and_promote_model(payload: ModelApprovalRequest):
    try:
        result = promote_staged_model(candidate_id=payload.candidate_id)
        result["approved_by"] = payload.approved_by
        return result
    except FileNotFoundError as e:
        raise HTTPException(status_code=404, detail=str(e))
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))
