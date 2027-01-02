"""Durable incident, audit, report, and provider-key records."""

import hashlib
import json
import uuid
from datetime import datetime, timezone

from sqlalchemy import (JSON, Column, DateTime, ForeignKey, String,
                        Table, delete, func, insert, select, update)
from sqlalchemy.dialects.postgresql import insert as pg_insert

from api.storage import metadata as prediction_metadata, workspace_engine

incidents = Table(
    "incidents", prediction_metadata,
    Column("id", String(36), primary_key=True),
    Column("created_at", DateTime(timezone=True), nullable=False),
    Column("title", String(200), nullable=False),
    Column("source", String(80), nullable=False),
    Column("evidence", JSON, nullable=False),
    Column("diagnosis", String(4000), nullable=True),
    Column("proposal", JSON, nullable=True),
    Column("proposal_digest", String(64), nullable=True),
    Column("status", String(32), nullable=False),
    Column("approved_by", String(200), nullable=True),
    Column("outcome", JSON, nullable=True),
)
audit = Table(
    "audit_events", prediction_metadata,
    Column("id", String(36), primary_key=True),
    Column("incident_id", String(36), ForeignKey("incidents.id"), nullable=True),
    Column("actor", String(200), nullable=False),
    Column("event", String(80), nullable=False),
    Column("at", DateTime(timezone=True), nullable=False),
    Column("detail", JSON, nullable=False),
)
provider_keys = Table(
    "provider_keys", prediction_metadata,
    Column("user_id", String(200), primary_key=True),
    Column("provider", String(20), primary_key=True),
    Column("ciphertext", String(3000), nullable=False),
    Column("updated_at", DateTime(timezone=True), nullable=False),
)
drift_reports = Table(
    "drift_reports", prediction_metadata,
    Column("id", String(36), primary_key=True),
    Column("model_version", String(80), nullable=False),
    Column("created_at", DateTime(timezone=True), nullable=False),
    Column("status", String(40), nullable=False),
    Column("summary", JSON, nullable=False),
    Column("report_link", String(1000), nullable=True),
)
pipeline_events = Table(
    "pipeline_events", prediction_metadata,
    Column("event_id", String(128), primary_key=True),
    Column("run_id", String(200), nullable=False),
    Column("source_run_id", String(200), nullable=True),
    Column("state", String(24), nullable=False),
    Column("metrics", JSON, nullable=False),
    Column("at", DateTime(timezone=True), nullable=False),
)
rerun_jobs = Table(
    "rerun_jobs", prediction_metadata,
    Column("incident_id", String(36), ForeignKey("incidents.id"), primary_key=True),
    Column("source_run_id", String(200), nullable=False),
    Column("state", String(24), nullable=False),
    Column("claimed_at", DateTime(timezone=True), nullable=True),
)
reference_samples = Table(
    "reference_samples", prediction_metadata,
    Column("model_version", String(80), primary_key=True),
    Column("features", JSON, nullable=False),
    Column("digest", String(64), nullable=False),
    Column("created_at", DateTime(timezone=True), nullable=False),
)


def digest(action: dict) -> str:
    return hashlib.sha256(json.dumps(action, sort_keys=True, separators=(",", ":")).encode()).hexdigest()


class ControlStore:
    def __init__(self, url: str, pipeline_id: str | None = None):
        self.engine = workspace_engine(url, pipeline_id)

    @staticmethod
    def _audit(conn, actor: str, event: str, incident_id: str | None, detail: dict):
        conn.execute(insert(audit).values(id=str(uuid.uuid4()), actor=actor, event=event,
                                          incident_id=incident_id, at=datetime.now(timezone.utc), detail=detail))

    def create_incident(self, title: str, source: str, evidence: dict, actor: str = "monitor") -> dict:
        incident_id = str(uuid.uuid4())
        record = dict(id=incident_id, created_at=datetime.now(timezone.utc), title=title,
                      source=source, evidence=evidence, diagnosis=None, proposal=None,
                      proposal_digest=None, status="open", approved_by=None, outcome=None)
        with self.engine.begin() as conn:
            conn.execute(insert(incidents).values(**record))
            self._audit(conn, actor, "incident_created", incident_id, {"source": source})
        return record

    def add_pipeline_event(self, event_id: str, run_id: str, state: str, metrics: dict,
                           source_run_id: str | None, breached: bool) -> bool:
        with self.engine.begin() as conn:
            event = dict(event_id=event_id, run_id=run_id, state=state, metrics=metrics,
                         source_run_id=source_run_id, at=datetime.now(timezone.utc))
            inserted = conn.execute(pg_insert(pipeline_events).values(**event).on_conflict_do_nothing(
                index_elements=[pipeline_events.c.event_id]).returning(pipeline_events.c.event_id)).scalar_one_or_none()
            if inserted is None:
                existing = conn.execute(select(pipeline_events).where(
                    pipeline_events.c.event_id == event_id)).first()
                if (existing.run_id != run_id or existing.state != state or existing.metrics != metrics
                        or existing.source_run_id != source_run_id):
                    raise ValueError("Event ID was already used with different values")
                return False
            if state == "failed" or breached:
                incident_id = str(uuid.uuid4())
                title = "Pipeline run failed" if state == "failed" else "Pipeline metric threshold breached"
                conn.execute(insert(incidents).values(
                    id=incident_id, created_at=event["at"], title=title,
                    source=f"run:{run_id}", evidence={"run": {**event, "at": event["at"].isoformat()}},
                    diagnosis=None,
                    proposal=None, proposal_digest=None, status="open", approved_by=None, outcome=None))
                self._audit(conn, "connector", "incident_created", incident_id,
                            {"source": f"run:{run_id}"})
            return True

    def latest_pipeline_event(self, run_id: str | None = None):
        query = select(pipeline_events)
        if run_id is not None:
            query = query.where(pipeline_events.c.run_id == run_id)
        with self.engine.connect() as conn:
            row = conn.execute(query.order_by(pipeline_events.c.at.desc()).limit(1)).first()
        return {**dict(row._mapping), "at": row.at.isoformat()} if row else None

    def add_reference(self, version: str, rows: list[list]) -> bool:
        checksum = digest(rows)
        with self.engine.begin() as conn:
            inserted = conn.execute(pg_insert(reference_samples).values(
                model_version=version, features=rows, digest=checksum,
                created_at=datetime.now(timezone.utc)).on_conflict_do_nothing(
                    index_elements=[reference_samples.c.model_version]).returning(
                        reference_samples.c.model_version)).scalar_one_or_none()
            if inserted is None:
                previous = conn.scalar(select(reference_samples.c.digest).where(
                    reference_samples.c.model_version == version))
                if previous != checksum:
                    raise ValueError("Reference version already has different data")
                return False
            return True

    def reference(self, version: str) -> list[list] | None:
        with self.engine.connect() as conn:
            return conn.scalar(select(reference_samples.c.features).where(
                reference_samples.c.model_version == version))

    def approve_rerun(self, incident_id: str, action_digest: str, actor: str, source_run_id: str):
        with self.engine.begin() as conn:
            row = conn.execute(select(incidents).where(incidents.c.id == incident_id).with_for_update()).first()
            if (row is None or row.status != "pending" or row.proposal_digest != action_digest
                    or digest(row.proposal) != action_digest or row.proposal.get("source_run_id") != source_run_id):
                raise ValueError("Proposal is missing, changed, already approved or cancelled")
            conn.execute(insert(rerun_jobs).values(
                incident_id=incident_id, source_run_id=source_run_id, state="queued"))
            conn.execute(update(incidents).where(incidents.c.id == incident_id).values(
                status="verifying", approved_by=actor,
                outcome={"status": "pending_verification", "source_run_id": source_run_id}))
            self._audit(conn, actor, "action_approved", incident_id,
                        {"action": row.proposal, "digest": action_digest})
            self._audit(conn, actor, "action_outcome", incident_id, {"status": "verifying"})

    def claim_rerun(self):
        with self.engine.begin() as conn:
            row = conn.execute(select(rerun_jobs).where(rerun_jobs.c.state == "queued")
                               .with_for_update(skip_locked=True).limit(1)).first()
            if row is None:
                return None
            conn.execute(update(rerun_jobs).where(rerun_jobs.c.incident_id == row.incident_id)
                         .values(state="claimed", claimed_at=datetime.now(timezone.utc)))
            return {"incident_id": row.incident_id, "source_run_id": row.source_run_id}

    def complete_rerun(self, incident_id: str, run_id: str):
        with self.engine.begin() as conn:
            job = conn.execute(select(rerun_jobs).where(rerun_jobs.c.incident_id == incident_id)
                               .with_for_update()).first()
            if job is None or job.state != "claimed":
                raise ValueError("Rerun was not claimed or is already completed")
            event = conn.execute(select(pipeline_events).where(
                pipeline_events.c.run_id == run_id,
                pipeline_events.c.source_run_id == job.source_run_id,
                pipeline_events.c.state.in_(("success", "failed")))
                .order_by(pipeline_events.c.at.desc()).limit(1)).first()
            if event is None or run_id == job.source_run_id:
                raise ValueError("No terminal run event linked to the approved source run")
            outcome = {"status": "success" if event.state == "success" else "error",
                       "run_id": run_id, "source_run_id": job.source_run_id}
            state = "succeeded" if event.state == "success" else "failed"
            result = conn.execute(update(incidents).where(incidents.c.id == incident_id,
                                                          incidents.c.status == "verifying")
                                  .values(status=state, outcome=outcome))
            if result.rowcount != 1:
                raise ValueError("Incident is not awaiting a linked rerun result")
            conn.execute(update(rerun_jobs).where(rerun_jobs.c.incident_id == incident_id).values(state="completed"))
            self._audit(conn, "connector", "action_verified" if state == "succeeded" else "verification_failed",
                        incident_id, {"status": state, "run_id": run_id})
            return outcome

    def incident(self, incident_id: str) -> dict | None:
        with self.engine.connect() as conn:
            row = conn.execute(select(incidents).where(incidents.c.id == incident_id)).first()
            return dict(row._mapping) if row else None

    def list_incidents(self) -> list[dict]:
        last = (select(audit.c.incident_id, func.max(audit.c.at).label("updated_at"))
                .group_by(audit.c.incident_id).subquery())
        query = (select(incidents, last.c.updated_at)
                 .outerjoin(last, incidents.c.id == last.c.incident_id)
                 .order_by(incidents.c.created_at.desc()).limit(100))
        with self.engine.connect() as conn:
            return [dict(row) for row in conn.execute(query).mappings()]

    def attention(self) -> tuple[int, list[dict]]:
        active = incidents.c.status.in_(("open", "pending", "executing", "verifying", "unknown"))
        query = (select(incidents.c.id, incidents.c.title, incidents.c.status, incidents.c.source,
                        incidents.c.created_at, func.count().over().label("total"))
                 .where(active).order_by(incidents.c.created_at.desc()).limit(3))
        with self.engine.connect() as conn:
            rows = [dict(row) for row in conn.execute(query).mappings()]
        return (rows[0]["total"] if rows else 0), rows

    def set_diagnosis(self, incident_id: str, diagnosis: str, actor: str, evidence: dict, provider: str):
        with self.engine.begin() as conn:
            query = select(incidents.c.status, incidents.c.evidence).where(
                incidents.c.id == incident_id).with_for_update()
            row = conn.execute(query).first()
            if row is None or row.status != "open":
                raise ValueError("Incident cannot be diagnosed in its current state")
            if row.evidence != evidence:
                raise ValueError("Evidence changed during diagnosis. Review the new evidence and try again.")
            conn.execute(update(incidents).where(incidents.c.id == incident_id).values(diagnosis=diagnosis))
            self._audit(conn, actor, "diagnosis_recorded", incident_id, {"provider": provider})

    def set_evidence(self, incident_id: str, evidence: dict, actor: str):
        with self.engine.begin() as conn:
            query = select(incidents.c.status).where(incidents.c.id == incident_id).with_for_update()
            row = conn.execute(query).first()
            if row is None or row.status != "open":
                raise ValueError("Evidence is fixed after a proposal")
            conn.execute(update(incidents).where(incidents.c.id == incident_id).values(
                evidence=evidence, diagnosis=None))
            self._audit(conn, actor, "evidence_refreshed", incident_id, {})

    def propose(self, incident_id: str, action: dict, actor: str, diagnosis: str) -> str:
        action_digest = digest(action)
        with self.engine.begin() as conn:
            query = select(incidents.c.status, incidents.c.diagnosis).where(
                incidents.c.id == incident_id).with_for_update()
            row = conn.execute(query).first()
            if row is None or row.status != "open":
                raise ValueError("Incident already has a proposal or is closed")
            if not diagnosis or row.diagnosis != diagnosis:
                raise ValueError("Diagnosis changed. Review the current evidence before proposing an action.")
            conn.execute(update(incidents).where(incidents.c.id == incident_id).values(
                proposal=action, proposal_digest=action_digest, status="pending"))
            self._audit(conn, actor, "action_proposed", incident_id,
                        {"action": action, "digest": action_digest})
        return action_digest

    def claim_approval(self, incident_id: str, action_digest: str, actor: str, *, cancel: bool = False) -> dict:
        with self.engine.begin() as conn:
            row = conn.execute(select(incidents).where(incidents.c.id == incident_id).with_for_update()).first()
            if (row is None or row.status != "pending" or row.proposal_digest != action_digest
                    or digest(row.proposal) != action_digest):
                raise ValueError("Proposal is missing, changed, already approved or cancelled")
            if cancel:
                conn.execute(update(incidents).where(incidents.c.id == incident_id).values(status="cancelled"))
                self._audit(conn, actor, "proposal_cancelled", incident_id, {"digest": action_digest})
                return row.proposal
            conn.execute(update(incidents).where(incidents.c.id == incident_id).values(
                status="executing", approved_by=actor))
            self._audit(conn, actor, "action_approved", incident_id,
                        {"action": row.proposal, "digest": action_digest})
            return row.proposal

    def finish(self, incident_id: str, outcome: dict, actor: str):
        state = {"success": "succeeded", "pending_verification": "verifying", "unknown": "unknown"}.get(
            outcome.get("status"), "failed")
        with self.engine.begin() as conn:
            query = update(incidents).where(incidents.c.id == incident_id,
                                            incidents.c.status == "executing")
            result = conn.execute(query.values(status=state, outcome=outcome))
            if result.rowcount != 1:
                raise ValueError("Action outcome is no longer claimable")
            self._audit(conn, actor, "action_outcome", incident_id, {"status": state})
            if state == "succeeded":
                self._audit(conn, actor, "action_verified", incident_id, {"status": state})

    def finish_verification(self, incident_id: str, outcome: dict, actor: str):
        state = {"success": "succeeded", "error": "failed"}.get(outcome.get("status"), "verifying")
        with self.engine.begin() as conn:
            query = select(incidents.c.status).where(incidents.c.id == incident_id).with_for_update()
            row = conn.execute(query).first()
            if row is None or row.status != "verifying":
                raise ValueError("Incident is not awaiting verification")
            conn.execute(update(incidents).where(incidents.c.id == incident_id).values(status=state, outcome=outcome))
            event = {"succeeded": "action_verified", "failed": "verification_failed"}.get(
                state, "verification_checked")
            self._audit(conn, actor, event, incident_id, {"status": state})

    def audit_events(self, incident_id: str | None = None) -> list[dict]:
        query = select(audit).order_by(audit.c.at.desc())
        if incident_id:
            query = query.where(audit.c.incident_id == incident_id)
        with self.engine.connect() as conn:
            return [dict(row) for row in conn.execute(query.limit(200)).mappings()]

    def record_event(self, actor: str, event: str, incident_id: str | None = None,
                     detail: dict | None = None):
        with self.engine.begin() as conn:
            self._audit(conn, actor, event, incident_id, detail or {})

    def save_key(self, user_id: str, provider: str, ciphertext: str):
        with self.engine.begin() as conn:
            query = delete(provider_keys).where(provider_keys.c.user_id == user_id,
                                                provider_keys.c.provider == provider)
            conn.execute(query)
            conn.execute(insert(provider_keys).values(
                user_id=user_id, provider=provider, ciphertext=ciphertext,
                updated_at=datetime.now(timezone.utc)))
            self._audit(conn, user_id, "provider_key_saved", None, {"provider": provider})

    def key(self, user_id: str, provider: str) -> str | None:
        with self.engine.connect() as conn:
            return conn.execute(select(provider_keys.c.ciphertext).where(
                provider_keys.c.user_id == user_id, provider_keys.c.provider == provider)).scalar_one_or_none()

    def key_providers(self, user_id: str) -> list[str]:
        with self.engine.connect() as conn:
            return list(conn.execute(select(provider_keys.c.provider).where(
                provider_keys.c.user_id == user_id)).scalars())

    def delete_key(self, user_id: str, provider: str):
        with self.engine.begin() as conn:
            query = delete(provider_keys).where(provider_keys.c.user_id == user_id,
                                                provider_keys.c.provider == provider)
            conn.execute(query)
            self._audit(conn, user_id, "provider_key_deleted", None, {"provider": provider})

    def add_report(self, version: str, status: str, summary: dict, link: str | None,
                   report_id: str | None = None) -> str:
        report_id = report_id or str(uuid.uuid4())
        with self.engine.begin() as conn:
            conn.execute(insert(drift_reports).values(
                id=report_id, model_version=version, created_at=datetime.now(timezone.utc),
                status=status, summary=summary, report_link=link))
        return report_id

    def latest_report(self, version: str) -> dict | None:
        with self.engine.connect() as conn:
            row = conn.execute(select(drift_reports).where(drift_reports.c.model_version == version)
                               .order_by(drift_reports.c.created_at.desc()).limit(1)).first()
            return dict(row._mapping) if row else None

    def report(self, report_id: str) -> dict | None:
        with self.engine.connect() as conn:
            row = conn.execute(select(drift_reports).where(drift_reports.c.id == report_id)).first()
            return dict(row._mapping) if row else None
