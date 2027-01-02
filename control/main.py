"""Authenticated team control plane for the configured pipeline."""

import json
import math
import os
import uuid
from contextlib import asynccontextmanager
from datetime import datetime, timedelta, timezone
from pathlib import Path

import requests
from cryptography.fernet import InvalidToken
from fastapi import Depends, FastAPI, Header, HTTPException, Request
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import FileResponse
from pydantic import BaseModel, Field, FiniteFloat, StrictFloat, StrictInt, StrictStr, field_validator
from sqlalchemy.exc import IntegrityError
from sklearn.metrics import f1_score, mean_absolute_error, root_mean_squared_error

from agent.tools.airflow_tools import airflow_get_dag_run_status
from agent.tools.kubernetes_tools import k8s_get_deployed_version, k8s_list_pods_and_deployments
from agent.tools.mlflow_tools import registry_aliases
from api.storage import PredictionStore, RECENT_DAYS
from api.tracing import configure
from control import providers, workflow
from control.connections import PipelineRegistry, public_profile
from control.security import require_role
from control.storage import ControlStore, digest
from training.runtime import NATIVE
from training.contract import ConnectedPipeline


@asynccontextmanager
async def lifespan(app: FastAPI):
    configure("mlops-control")
    url = os.environ["DATABASE_URL"]
    providers.cipher()  # Refuse to start without a server-managed encryption key.
    app.state.store = ControlStore(url)
    app.state.predictions = PredictionStore(url)
    app.state.registry = PipelineRegistry(url)
    app.state.connected_stores = {}
    app.state.connected_predictions = {}
    yield
    app.state.store.engine.dispose()
    app.state.predictions.engine.dispose()
    app.state.registry.engine.dispose()
    for cached in (*app.state.connected_stores.values(), *app.state.connected_predictions.values()):
        cached.engine.dispose()


app = FastAPI(title="MLOps Incident Control Plane", lifespan=lifespan)
app.add_middleware(CORSMiddleware, allow_origins=[os.getenv("UI_ORIGIN", "http://localhost:5173")],
                   allow_methods=["GET", "POST", "PUT", "DELETE"],
                   allow_headers=["Authorization", "Content-Type"])


class LabelInput(BaseModel):
    label: StrictInt | StrictFloat | StrictStr


class KeyInput(BaseModel):
    key: str = Field(min_length=8, max_length=2000)


class TestKeyInput(BaseModel):
    key: str | None = None


class IncidentInput(BaseModel):
    title: str = Field(min_length=4, max_length=200)
    source: str = Field(min_length=3, max_length=80)
    evidence: dict = Field(default_factory=dict)
    collect_evidence: bool = False


class DiagnoseInput(BaseModel):
    provider: str
    evidence_digest: str | None = Field(default=None, pattern=r"^[0-9a-f]{64}$")


class ApprovalInput(BaseModel):
    action_digest: str = Field(pattern=r"^[0-9a-f]{64}$")


class ProposalInput(BaseModel):
    action: dict


class ConnectorEvent(BaseModel):
    event_id: str = Field(min_length=1, max_length=128)
    run_id: str = Field(min_length=1, max_length=200)
    source_run_id: str | None = Field(default=None, min_length=1, max_length=200)
    state: str = Field(pattern=r"^(queued|running|success|failed|cancelled)$")
    metrics: dict[str, FiniteFloat] = Field(default_factory=dict)

    @field_validator("metrics", mode="before")
    @classmethod
    def validate_metrics(cls, value):
        if not isinstance(value, dict) or any(type(number) not in (int, float) or not math.isfinite(number)
                                              for number in value.values()):
            raise ValueError("Metrics must contain finite numbers")
        return value


class RerunResult(BaseModel):
    run_id: str = Field(min_length=1, max_length=200)


class ConnectorPrediction(BaseModel):
    prediction_id: uuid.UUID
    model_version: str = Field(min_length=1, max_length=80)
    outcome: StrictInt | StrictFloat | StrictStr
    features: list | dict


class ConnectorReference(BaseModel):
    model_version: str = Field(min_length=1, max_length=80)
    rows: list[list | dict] = Field(min_length=20, max_length=1000)


def provider_name(name: str) -> str:
    if name not in providers.PROVIDERS:
        raise HTTPException(422, "Unsupported AI provider")
    return name


def pipeline(request: Request):
    pipeline_id = (request.query_params.get("pipeline") if "query_string" in request.scope else None) or NATIVE.id
    if pipeline_id == NATIVE.id:
        return NATIVE
    profile = request.app.state.registry.get(pipeline_id)
    if profile is None:
        raise HTTPException(404, "Pipeline not found")
    return profile


def store(request: Request) -> ControlStore:
    profile = pipeline(request)
    if profile.id == NATIVE.id:
        return request.app.state.store
    stores = request.app.state.connected_stores
    if profile.id not in stores:
        stores[profile.id] = ControlStore(os.environ["DATABASE_URL"], profile.id)
    return stores[profile.id]


def prediction_store(request: Request) -> PredictionStore:
    profile = pipeline(request)
    if profile.id == NATIVE.id:
        return request.app.state.predictions
    stores = request.app.state.connected_predictions
    if profile.id not in stores:
        stores[profile.id] = PredictionStore(os.environ["DATABASE_URL"], profile.id)
    return stores[profile.id]


def connector_store(request: Request, pipeline_id: str, token: str | None):
    profile = request.app.state.registry.authenticate(pipeline_id, token)
    if profile is None:
        raise HTTPException(401, "Invalid connector credentials")
    stores = request.app.state.connected_stores
    if pipeline_id not in stores:
        stores[pipeline_id] = ControlStore(os.environ["DATABASE_URL"], pipeline_id)
    return profile, stores[pipeline_id]


def connected_action(profile: ConnectedPipeline, record: dict, action: dict) -> bool:
    run = record["evidence"].get("run", {})
    source_run_id = run.get("run_id") if isinstance(run, dict) else None
    return bool(profile.allow_rerun and isinstance(source_run_id, str) and source_run_id
                and action == {"tool": "connected_rerun", "pipeline_id": profile.id,
                               "source_run_id": source_run_id})


def quality_summary(profile, rows: list[dict], version: str | None):
    if profile.task == "custom":
        return {"status": "unknown", "sample_count": 0, "required": profile.min_labels}
    labels = [row for row in rows if row["model_version"] == version and row["label"] is not None]
    quality = {"status": "insufficient_data" if version else "unknown",
               "sample_count": len(labels), "required": profile.min_labels}
    if len(labels) >= profile.min_labels:
        truth = [row["label"] for row in labels]
        predicted = [row["outcome"] for row in labels]
        if profile.task == "regression":
            quality.update(status="measured", mae=float(mean_absolute_error(truth, predicted)),
                           rmse=float(root_mean_squared_error(truth, predicted)))
        else:
            quality.update(status="measured", accuracy=sum(a == b for a, b in zip(truth, predicted)) / len(labels),
                           f1_weighted=float(f1_score(truth, predicted, average="weighted", zero_division=0)))
    return quality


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


@app.get("/pipelines")
def list_pipelines(request: Request, user: dict = Depends(require_role("viewer"))):
    return request.app.state.registry.list()


@app.post("/pipelines/connected")
def register_pipeline(body: ConnectedPipeline, request: Request,
                      user: dict = Depends(require_role("admin"))):
    try:
        token = request.app.state.registry.register(body)
    except ValueError as exc:
        raise HTTPException(409, str(exc)) from None
    return {"pipeline": public_profile(body), "connector_token": token}


@app.post("/pipelines/{pipeline_id}/rotate-token")
def rotate_connector_token(pipeline_id: str, request: Request,
                           user: dict = Depends(require_role("admin"))):
    try:
        token = request.app.state.registry.rotate_token(pipeline_id)
    except ValueError as exc:
        raise HTTPException(404, str(exc)) from None
    return {"connector_token": token}


@app.post("/connectors/{pipeline_id}/events")
def ingest_event(pipeline_id: str, body: ConnectorEvent, request: Request,
                 token: str | None = Header(default=None, alias="X-Connector-Token")):
    profile, db = connector_store(request, pipeline_id, token)
    if profile.rule and body.state == "success" and profile.rule.metric not in body.metrics:
        raise HTTPException(422, "Configured metric is missing from the run event")
    breached = bool(profile.rule and body.state == "success" and profile.rule.breached(body.metrics))
    try:
        created = db.add_pipeline_event(body.event_id, body.run_id, body.state,
                                        body.metrics, body.source_run_id, breached)
    except ValueError as exc:
        raise HTTPException(409, str(exc)) from None
    return {"accepted": created, "duplicate": not created, "breached": breached}


@app.post("/connectors/{pipeline_id}/predictions")
def ingest_prediction(pipeline_id: str, body: ConnectorPrediction, request: Request,
                      token: str | None = Header(default=None, alias="X-Connector-Token")):
    profile, _ = connector_store(request, pipeline_id, token)
    if profile.task == "custom" or not profile.features:
        raise HTTPException(422, "Prediction ingestion requires a configured prediction schema")
    try:
        features = profile.parse_features(body.features)
        outcome = profile.outcome(body.outcome)
    except ValueError as exc:
        raise HTTPException(422, str(exc)) from None
    predictions = request.app.state.connected_predictions
    if pipeline_id not in predictions:
        predictions[pipeline_id] = PredictionStore(os.environ["DATABASE_URL"], pipeline_id)
    db = predictions[pipeline_id]
    prediction_id = str(body.prediction_id)
    existing = db.get(prediction_id)
    if existing is None:
        try:
            db.record(prediction_id, body.model_version, outcome, features)
            return {"accepted": True, "duplicate": False}
        except IntegrityError:
            existing = db.get(prediction_id)
    expected_hash = db.payload_hash(body.model_version, outcome, features)
    if (existing is None or existing["model_version"] != body.model_version or existing["outcome"] != outcome
            or existing["payload_hash"] not in (None, expected_hash)):
        raise HTTPException(409, "Prediction ID was already used with different values")
    return {"accepted": False, "duplicate": True}


@app.post("/connectors/{pipeline_id}/reference")
def ingest_reference(pipeline_id: str, body: ConnectorReference, request: Request,
                     token: str | None = Header(default=None, alias="X-Connector-Token")):
    profile, db = connector_store(request, pipeline_id, token)
    if not profile.features:
        raise HTTPException(422, "Reference data requires a configured feature schema")
    try:
        rows = [profile.parse_features(row) for row in body.rows]
        created = db.add_reference(body.model_version, rows)
    except ValueError as exc:
        raise HTTPException(409 if "already has" in str(exc) else 422, str(exc)) from None
    return {"accepted": created, "duplicate": not created}


@app.post("/connectors/{pipeline_id}/reruns/claim")
def claim_connector_rerun(pipeline_id: str, request: Request,
                          token: str | None = Header(default=None, alias="X-Connector-Token")):
    profile, db = connector_store(request, pipeline_id, token)
    if not profile.allow_rerun:
        raise HTTPException(403, "Reruns are disabled for this pipeline")
    return {"job": db.claim_rerun()}


@app.post("/connectors/{pipeline_id}/reruns/{incident_id}/result")
def complete_connector_rerun(pipeline_id: str, incident_id: str, body: RerunResult, request: Request,
                             token: str | None = Header(default=None, alias="X-Connector-Token")):
    _, db = connector_store(request, pipeline_id, token)
    try:
        db.complete_rerun(incident_id, body.run_id)
    except ValueError as exc:
        raise HTTPException(409, str(exc)) from None
    return incident_or_404(db, incident_id)


@app.get("/overview")
def overview(request: Request, user: dict = Depends(require_role("viewer"))):
    db = store(request)
    profile = pipeline(request)
    if isinstance(profile, ConnectedPipeline):
        latest = db.latest_pipeline_event()
        count, attention = db.attention()
        rows = prediction_store(request).recent()
        version = latest["run_id"] if latest else None
        report = db.latest_report(version) if version else None
        drift = report or {"status": "unknown", "model_version": version,
                           "summary": {"reason": "No reference data or monitoring report for this run"}}
        return {"pipeline_id": profile.id, "pipeline_name": profile.name, "task": profile.task,
                "pipeline_kind": "connected",
                "checked_at": datetime.now(timezone.utc), "health": "unknown",
                "model_name": profile.model_name, "model_version": version,
                "predictions_30d": len(rows), "prediction_window_days": RECENT_DAYS,
                "label_names": profile.classes, "labeled_quality": quality_summary(profile, rows, version),
                "drift": drift,
                "registry": {"status": "unknown"}, "deployment": {"status": "unknown"},
                "serving": {"status": "unknown"},
                "pipeline": {"status": "success" if latest else "unknown",
                             "state": latest["state"] if latest else None,
                             "run_id": latest["run_id"] if latest else None},
                "action_templates": ({"connected_rerun": {"pipeline_id": profile.id}}
                                     if profile.allow_rerun else {}),
                "replica_bounds": [workflow.MIN_REPLICAS, workflow.MAX_REPLICAS],
                "attention_count": count, "attention": attention, "incidents": db.list_incidents()[:10],
                "links": {}}
    rows = prediction_store(request).recent()
    version = None
    model_name = NATIVE.model_name
    try:
        response = requests.get(os.getenv("INFERENCE_URL", "http://api:8000") + "/version", timeout=3)
        if response.ok:
            metadata = response.json()
            if metadata.get("model_name") == model_name and metadata.get("pipeline_id") == NATIVE.id:
                version = metadata.get("model_version")
    except (requests.RequestException, ValueError, AttributeError):
        pass
    report = db.latest_report(version) if version else None
    drift = report or {"status": "unknown", "model_version": version, "summary": {
        "reason": "No monitoring report for this version yet" if version else "Serving version unavailable"}}
    report_at = report["created_at"] if report else None
    if report_at and report_at.tzinfo is None:
        report_at = report_at.replace(tzinfo=timezone.utc)
    if report_at and report_at < datetime.now(timezone.utc) - timedelta(hours=24):
        drift = {**report, "status": "stale_telemetry"}
    rows = [row for row in rows if row["model_version"] == version]
    quality = quality_summary(NATIVE, rows, version)
    pipeline_state = airflow_get_dag_run_status()
    if pipeline_state.get("status") != "success":
        pipeline_state = {"status": "unknown"}
    serving = k8s_list_pods_and_deployments()
    if serving.get("status") != "success":
        serving = {"status": "unknown"}
    deployment = k8s_get_deployed_version()
    if deployment.get("status") != "success":
        deployment = {"status": "unknown"}
    registry = registry_aliases(workflow.MODEL_NAME)
    count, attention = db.attention()
    action_templates = {name: target for name, target in workflow.ACTION_TEMPLATES.items()
                        if name not in {"deploy", "rollback"} or workflow.model_changes_configured()}
    return {"model_version": version, "model_name": model_name,
            "pipeline_id": NATIVE.id, "pipeline_name": NATIVE.name, "pipeline_kind": "native", "task": NATIVE.task,
            "checked_at": datetime.now(timezone.utc), "health": "ready" if version else "unknown",
            "predictions_30d": len(rows) if version else None, "labeled_quality": quality, "drift": drift,
            "prediction_window_days": RECENT_DAYS, "label_names": NATIVE.classes,
            "registry": registry, "action_templates": action_templates,
            "replica_bounds": [workflow.MIN_REPLICAS, workflow.MAX_REPLICAS],
            "attention_count": count, "attention": attention,
            "pipeline": pipeline_state, "serving": serving, "deployment": deployment,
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
    try:
        label = pipeline(request).outcome(body.label)
    except ValueError as exc:
        raise HTTPException(422, str(exc)) from None
    predictions = prediction_store(request)
    if not predictions.add_label(prediction_id, label):
        if not predictions.exists(prediction_id):
            raise HTTPException(404, "Prediction not found")
        raise HTTPException(409, "This prediction already has a label.")
    db = store(request)
    with db.engine.begin() as conn:
        db._audit(conn, user["id"], "label_submitted", None, {"prediction_id": prediction_id, "label": label})
    return {"prediction_id": prediction_id, "status": "labeled"}


@app.get("/provider-keys")
def key_status(request: Request, user: dict = Depends(require_role("viewer"))):
    return {"saved_providers": store(request).key_providers(user["id"]), "available_providers": providers.PROVIDERS}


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
    db = store(request)
    if isinstance(pipeline(request), ConnectedPipeline) and body.collect_evidence:
        raise HTTPException(422, "Connected pipeline evidence comes from ingested run events")
    observations = workflow.collect_evidence() if body.collect_evidence else None
    record = db.create_incident(body.title, body.source, body.evidence, user["id"])
    if observations is not None:
        db.set_evidence(record["id"], {**body.evidence, **observations}, user["id"])
        return incident_or_404(db, record["id"])
    return record


@app.get("/incidents/{incident_id}")
def incident_detail(incident_id: str, request: Request,
                    user: dict = Depends(require_role("viewer"))):
    db = store(request)
    record = incident_or_404(db, incident_id)
    return {**record, "events": db.audit_events(incident_id), "evidence_digest": digest(record["evidence"])}


@app.post("/incidents/{incident_id}/evidence")
def refresh_evidence(incident_id: str, request: Request,
                     user: dict = Depends(require_role("viewer"))):
    db = store(request)
    record = incident_or_404(db, incident_id)
    try:
        if isinstance(pipeline(request), ConnectedPipeline):
            recorded = record["evidence"].get("run", {})
            source_run = recorded.get("run_id") if isinstance(recorded, dict) else None
            latest = db.latest_pipeline_event(source_run)
            if latest is None:
                raise HTTPException(409, "No connected run event is available")
            evidence = {**record["evidence"], "run": latest}
        else:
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
    record = incident_or_404(db, incident_id)
    if record["status"] != "open":
        raise HTTPException(409, "Only open incidents can be diagnosed")
    evidence_digest = digest(record["evidence"])
    if body.evidence_digest and body.evidence_digest != evidence_digest:
        raise HTTPException(409, "Evidence changed. Review the current evidence before diagnosis.")
    if not db.key(user["id"], body.provider):
        raise HTTPException(409, "Save a provider key before diagnosis")
    if isinstance(pipeline(request), ConnectedPipeline):
        try:
            encrypted = db.key(user["id"], body.provider)
            key = providers.cipher().decrypt(encrypted.encode()).decode()
            prompt = ("Diagnose this connected MLOps pipeline incident using only this evidence. "
                      "State uncertainty and do not request mutations.\n"
                      + json.dumps(record["evidence"], sort_keys=True))
            diagnosis = providers.chat(body.provider, key, prompt)[:4000]
            db.set_diagnosis(incident_id, diagnosis, user["id"], record["evidence"], body.provider)
        except ValueError as exc:
            raise HTTPException(409, str(exc)) from None
        except Exception:
            db.record_event(user["id"], "diagnosis_failed", incident_id, {"provider": body.provider})
            raise HTTPException(502, "Diagnosis failed; evidence remains available") from None
        return incident_or_404(db, incident_id)
    try:
        with workflow.graph_for(db) as graph:
            graph.invoke({"incident_id": incident_id, "user_id": user["id"], "evidence_digest": evidence_digest,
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
    record = incident_or_404(db, incident_id)
    profile = pipeline(request)
    if isinstance(profile, ConnectedPipeline):
        action = record["proposal"]
        if action is None or not connected_action(profile, record, action):
            raise HTTPException(403, "Action target is no longer allowed")
        try:
            db.approve_rerun(incident_id, body.action_digest, user["id"], action["source_run_id"])
        except ValueError as exc:
            raise HTTPException(409, str(exc)) from None
        return incident_or_404(db, incident_id)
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


@app.post("/incidents/{incident_id}/cancel")
def cancel(incident_id: str, body: ApprovalInput, request: Request,
           user: dict = Depends(require_role("operator"))):
    db = store(request)
    incident_or_404(db, incident_id)
    try:
        db.claim_approval(incident_id, body.action_digest, user["id"], cancel=True)
    except ValueError as exc:
        raise HTTPException(409, str(exc)) from None
    return incident_or_404(db, incident_id)


@app.post("/incidents/{incident_id}/propose")
def propose(incident_id: str, body: ProposalInput, request: Request,
            user: dict = Depends(require_role("operator"))):
    db = store(request)
    record = incident_or_404(db, incident_id)
    if not record["diagnosis"]:
        raise HTTPException(409, "Record a diagnosis before proposing an action")
    profile = pipeline(request)
    allowed = (connected_action(profile, record, body.action) if isinstance(profile, ConnectedPipeline)
               else workflow.allowed_action(body.action))
    if not allowed:
        raise HTTPException(422, "Action or target is outside approved scope")
    try:
        db.propose(incident_id, body.action, user["id"], record["diagnosis"])
    except ValueError as exc:
        raise HTTPException(409, str(exc)) from None
    return incident_or_404(db, incident_id)


@app.post("/incidents/{incident_id}/verify")
def verify(incident_id: str, request: Request, user: dict = Depends(require_role("operator"))):
    db = store(request)
    record = incident_or_404(db, incident_id)
    if record["status"] != "verifying":
        raise HTTPException(409, "Incident is not awaiting verification")
    if isinstance(pipeline(request), ConnectedPipeline):
        raise HTTPException(409, "Connected rerun verification requires a linked terminal run event")
    outcome = workflow.verify_action(record["proposal"], record["outcome"])
    db.finish_verification(incident_id, outcome, user["id"])
    return incident_or_404(db, incident_id)


@app.get("/audit")
def audit_events(request: Request, user: dict = Depends(require_role("viewer")), incident_id: uuid.UUID | None = None):
    return store(request).audit_events(str(incident_id) if incident_id else None)


@app.get("/reports/{report_id}/summary")
def report_summary(report_id: uuid.UUID, request: Request, user: dict = Depends(require_role("viewer"))):
    record = store(request).report(str(report_id))
    if record is None:
        raise HTTPException(404, "Report not found")
    return record


@app.get("/reports/{report_id}")
def report(report_id: str, request: Request, user: dict = Depends(require_role("viewer"))):
    try:
        uuid.UUID(report_id)
    except ValueError:
        raise HTTPException(404, "Report not found") from None
    path = Path(os.getenv("REPORT_DIR", "/reports")) / f"{report_id}.html"
    if store(request).report(report_id) is None or not path.is_file():
        raise HTTPException(404, "Report not found")
    return FileResponse(path, media_type="text/html")
