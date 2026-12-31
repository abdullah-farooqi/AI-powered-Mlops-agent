"""Authenticated team control plane for the Iris incident workflow."""

import os
import uuid
from contextlib import asynccontextmanager
from datetime import datetime, timedelta, timezone
from pathlib import Path

import requests
from cryptography.fernet import InvalidToken
from fastapi import Depends, FastAPI, HTTPException, Request
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import FileResponse
from pydantic import BaseModel, Field
from sklearn.metrics import f1_score

from agent.tools.airflow_tools import airflow_get_dag_run_status
from agent.tools.kubernetes_tools import k8s_get_deployed_version, k8s_list_pods_and_deployments
from api.storage import PredictionStore
from api.tracing import configure
from control import providers, workflow
from control.security import require_role
from control.storage import ControlStore


@asynccontextmanager
async def lifespan(app: FastAPI):
    configure("mlops-control")
    url = os.environ["DATABASE_URL"]
    providers.cipher()  # Refuse to start without a server-managed encryption key.
    app.state.store = ControlStore(url)
    app.state.predictions = PredictionStore(url)
    yield
    app.state.store.engine.dispose()
    app.state.predictions.engine.dispose()


app = FastAPI(title="MLOps Incident Control Plane", lifespan=lifespan)
app.add_middleware(CORSMiddleware, allow_origins=[os.getenv("UI_ORIGIN", "http://localhost:5173")],
                   allow_methods=["GET", "POST", "PUT", "DELETE"],
                   allow_headers=["Authorization", "Content-Type"])


class LabelInput(BaseModel):
    label: int = Field(ge=0, le=2)


class KeyInput(BaseModel):
    key: str = Field(min_length=8, max_length=2000)


class TestKeyInput(BaseModel):
    key: str | None = None


class IncidentInput(BaseModel):
    title: str = Field(min_length=4, max_length=200)
    source: str = Field(min_length=3, max_length=80)
    evidence: dict = Field(default_factory=dict)


class DiagnoseInput(BaseModel):
    provider: str


class ApprovalInput(BaseModel):
    action_digest: str = Field(pattern=r"^[0-9a-f]{64}$")


class ProposalInput(BaseModel):
    action: dict


def provider_name(name: str) -> str:
    if name not in providers.PROVIDERS:
        raise HTTPException(422, "Unsupported AI provider")
    return name


def store(request: Request) -> ControlStore:
    return request.app.state.store


def incident_or_404(db: ControlStore, incident_id: str) -> dict:
    try:
        uuid.UUID(incident_id)
    except ValueError:
        raise HTTPException(404, "Incident not found") from None
    record = db.incident(incident_id)
    if record is None:
        raise HTTPException(404, "Incident not found")
    return record


@app.get("/health")
def health():
    return {"status": "alive"}


@app.get("/overview")
def overview(request: Request, user: dict = Depends(require_role("viewer"))):
    db = store(request)
    rows = request.app.state.predictions.recent()
    version = None
    try:
        response = requests.get(os.getenv("INFERENCE_URL", "http://api:8000") + "/version", timeout=3)
        if response.ok:
            version = response.json().get("model_version")
    except requests.RequestException:
        pass
    report = db.latest_report(version) if version else None
    drift = report or {"status": "insufficient_data", "summary": {}}
    report_at = report["created_at"] if report else None
    if report_at and report_at.tzinfo is None:
        report_at = report_at.replace(tzinfo=timezone.utc)
    if report_at and report_at < datetime.now(timezone.utc) - timedelta(hours=24):
        drift = {**report, "status": "stale_telemetry"}
    labels = [row for row in rows if row["label"] is not None]
    quality = {"status": "insufficient_data"} if len(labels) < 20 else {
        "status": "measured", "sample_count": len(labels),
        "accuracy": sum(row["label"] == row["outcome"] for row in labels) / len(labels),
        "f1_weighted": float(f1_score([row["label"] for row in labels],
                                      [row["outcome"] for row in labels], average="weighted", zero_division=0)),
    }
    pipeline = airflow_get_dag_run_status()
    if pipeline.get("status") != "success":
        pipeline = {"status": "unknown"}
    serving = k8s_list_pods_and_deployments()
    if serving.get("status") != "success":
        serving = {"status": "unknown"}
    deployment = k8s_get_deployed_version()
    if deployment.get("status") != "success":
        deployment = {"status": "unknown"}
    return {"model_version": version, "health": "ready" if version else "unknown",
            "predictions_30d": len(rows), "labeled_quality": quality, "drift": drift,
            "pipeline": pipeline, "serving": serving, "deployment": deployment,
            "incidents": db.list_incidents()[:10],
            "links": {"grafana": os.getenv("GRAFANA_URL", "http://localhost:3000"),
                      "mlflow": os.getenv("MLFLOW_UI_URL", "http://localhost:5060"),
                      "airflow": os.getenv("AIRFLOW_UI_URL", "http://localhost:8080")}}


@app.post("/labels/{prediction_id}")
def submit_label(prediction_id: str, body: LabelInput, request: Request,
                 user: dict = Depends(require_role("operator"))):
    try:
        uuid.UUID(prediction_id)
    except ValueError:
        raise HTTPException(404, "Prediction not found") from None
    if not request.app.state.predictions.add_label(prediction_id, body.label):
        raise HTTPException(409, "Prediction missing or already labeled")
    db = store(request)
    with db.engine.begin() as conn:
        db._audit(conn, user["id"], "label_submitted", None, {"prediction_id": prediction_id})
    return {"prediction_id": prediction_id, "status": "labeled"}


@app.get("/provider-keys")
def key_status(request: Request, user: dict = Depends(require_role("viewer"))):
    return {"saved_providers": store(request).key_providers(user["id"])}


@app.put("/provider-keys/{provider}")
def save_key(provider: str, body: KeyInput, request: Request,
             user: dict = Depends(require_role("viewer"))):
    provider_name(provider)
    encrypted = providers.cipher().encrypt(body.key.encode()).decode()
    store(request).save_key(user["id"], provider, encrypted)
    return {"provider": provider, "saved": True}


@app.delete("/provider-keys/{provider}")
def delete_key(provider: str, request: Request, user: dict = Depends(require_role("viewer"))):
    provider_name(provider)
    store(request).delete_key(user["id"], provider)
    return {"provider": provider, "saved": False}


@app.post("/provider-keys/{provider}/test")
def test_key(provider: str, body: TestKeyInput, request: Request,
             user: dict = Depends(require_role("viewer"))):
    provider_name(provider)
    try:
        encrypted = store(request).key(user["id"], provider)
        key = body.key or (providers.cipher().decrypt(encrypted.encode()).decode() if encrypted else None)
        if not key:
            raise HTTPException(404, "No key to test")
    except (InvalidToken, ValueError):
        raise HTTPException(400, "Saved key cannot be decrypted") from None
    except HTTPException:
        raise
    try:
        providers.chat(provider, key, "Reply with OK only.")
    except Exception:
        store(request).record_event(user["id"], "provider_test_failed", detail={"provider": provider})
        raise HTTPException(502, "Provider test failed") from None
    return {"provider": provider, "status": "connected"}


@app.get("/incidents")
def list_incidents(request: Request, user: dict = Depends(require_role("viewer"))):
    return store(request).list_incidents()


@app.post("/incidents")
def create_incident(body: IncidentInput, request: Request,
                    user: dict = Depends(require_role("admin"))):
    return store(request).create_incident(body.title, body.source, body.evidence, user["id"])


@app.get("/incidents/{incident_id}")
def incident_detail(incident_id: str, request: Request,
                    user: dict = Depends(require_role("viewer"))):
    return incident_or_404(store(request), incident_id)


@app.post("/incidents/{incident_id}/evidence")
def refresh_evidence(incident_id: str, request: Request,
                     user: dict = Depends(require_role("viewer"))):
    db = store(request)
    record = incident_or_404(db, incident_id)
    try:
        evidence = {**record["evidence"], **workflow.collect_evidence()}
        db.set_evidence(incident_id, evidence, user["id"])
    except ValueError as exc:
        raise HTTPException(409, str(exc)) from None
    return {"evidence_sent_to_provider": evidence}


@app.post("/incidents/{incident_id}/diagnose")
def diagnose(incident_id: str, body: DiagnoseInput, request: Request,
             user: dict = Depends(require_role("viewer"))):
    provider_name(body.provider)
    db = store(request)
    incident_or_404(db, incident_id)
    if not db.key(user["id"], body.provider):
        raise HTTPException(409, "Save a provider key before diagnosis")
    try:
        with workflow.graph_for(db) as graph:
            graph.invoke({"incident_id": incident_id, "user_id": user["id"],
                          "provider": body.provider}, {"configurable": {"thread_id": incident_id}})
    except ValueError as exc:
        raise HTTPException(409, str(exc)) from None
    except Exception:
        db.record_event(user["id"], "diagnosis_failed", incident_id, {"provider": body.provider})
        raise HTTPException(502, "Diagnosis failed; evidence remains available") from None
    return incident_or_404(db, incident_id)


@app.post("/incidents/{incident_id}/approve")
def approve(incident_id: str, body: ApprovalInput, request: Request,
            user: dict = Depends(require_role("operator"))):
    from langgraph.types import Command

    db = store(request)
    incident_or_404(db, incident_id)
    try:
        action = db.claim_approval(incident_id, body.action_digest, user["id"])
    except ValueError as exc:
        raise HTTPException(409, str(exc)) from None
    if not workflow.allowed_action(action):
        db.finish(incident_id, {"status": "denied"}, user["id"])
        raise HTTPException(403, "Action target is no longer allowed")
    try:
        with workflow.graph_for(db) as graph:
            config = {"configurable": {"thread_id": incident_id}}
            if "approval" in graph.get_state(config).next:
                graph.invoke(Command(resume={"digest": body.action_digest, "actor": user["id"]}), config)
            else:
                outcome = workflow.verify_action(action, workflow.execute_action(action))
                db.finish(incident_id, outcome, user["id"])
    except Exception:
        if db.incident(incident_id)["status"] == "executing":
            db.finish(incident_id, {"status": "unknown"}, user["id"])
        raise HTTPException(502, "Execution outcome unknown; inspect the target and audit record") from None
    return incident_or_404(db, incident_id)


@app.post("/incidents/{incident_id}/propose")
def propose(incident_id: str, body: ProposalInput, request: Request,
            user: dict = Depends(require_role("operator"))):
    db = store(request)
    record = incident_or_404(db, incident_id)
    if not record["diagnosis"]:
        raise HTTPException(409, "Record a diagnosis before proposing an action")
    if not workflow.allowed_action(body.action):
        raise HTTPException(422, "Action or target is outside approved scope")
    try:
        db.propose(incident_id, body.action, user["id"])
    except ValueError as exc:
        raise HTTPException(409, str(exc)) from None
    return incident_or_404(db, incident_id)


@app.post("/incidents/{incident_id}/verify")
def verify(incident_id: str, request: Request, user: dict = Depends(require_role("operator"))):
    db = store(request)
    record = incident_or_404(db, incident_id)
    if record["status"] != "verifying":
        raise HTTPException(409, "Incident is not awaiting verification")
    outcome = workflow.verify_action(record["proposal"], record["outcome"])
    db.finish_verification(incident_id, outcome, user["id"])
    return incident_or_404(db, incident_id)


@app.get("/audit")
def audit_events(request: Request, user: dict = Depends(require_role("viewer"))):
    return store(request).audit_events()


@app.get("/reports/{report_id}")
def report(report_id: str, user: dict = Depends(require_role("viewer"))):
    try:
        uuid.UUID(report_id)
    except ValueError:
        raise HTTPException(404, "Report not found") from None
    path = Path(os.getenv("REPORT_DIR", "/reports")) / f"{report_id}.html"
    if not path.is_file():
        raise HTTPException(404, "Report not found")
    return FileResponse(path, media_type="text/html")
