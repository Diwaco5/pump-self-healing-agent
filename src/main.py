from fastapi import FastAPI, HTTPException
from pydantic import BaseModel, Field
from src.agent import run_health_check_agent

app = FastAPI(
    title="Self-Healing MLOps Agent API",
    description="Autonomous Gemini-powered agent that detects pump telemetry drift and retrains GCS models.",
    version="1.0.0",
)


class HealthCheckRequest(BaseModel):
    trigger_reason: str = Field(
        default="Scheduled telemetry audit",
        description="Reason or alert source triggering the agent run.",
    )


class HealthCheckResponse(BaseModel):
    status: str
    incident_report: str


@app.get("/health")
def service_health():
    return {"status": "ok", "service": "self-healing-mlops-agent"}


@app.post("/agent/health-check", response_model=HealthCheckResponse)
def trigger_agent(payload: HealthCheckRequest):
    try:
        report = run_health_check_agent(trigger_reason=payload.trigger_reason)
        return HealthCheckResponse(status="completed", incident_report=report)
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))
