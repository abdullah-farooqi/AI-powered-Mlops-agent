"""Durable incident, audit, report, and provider-key records."""

import hashlib
import json
import uuid
from datetime import datetime, timezone

from sqlalchemy import (JSON, Column, DateTime, ForeignKey, String,
                        Table, create_engine, delete, insert, select, update)

from api.storage import metadata as prediction_metadata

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


def digest(action: dict) -> str:
    return hashlib.sha256(json.dumps(action, sort_keys=True, separators=(",", ":")).encode()).hexdigest()


class ControlStore:
    def __init__(self, url: str):
        self.engine = create_engine(url, pool_pre_ping=True)
        prediction_metadata.create_all(self.engine)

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

    def incident(self, incident_id: str) -> dict | None:
        with self.engine.connect() as conn:
            row = conn.execute(select(incidents).where(incidents.c.id == incident_id)).first()
            return dict(row._mapping) if row else None

    def list_incidents(self) -> list[dict]:
        with self.engine.connect() as conn:
            return [dict(row._mapping) for row in conn.execute(
                select(incidents).order_by(incidents.c.created_at.desc()).limit(100))]

    def set_diagnosis(self, incident_id: str, diagnosis: str, actor: str):
        with self.engine.begin() as conn:
            query = select(incidents.c.status).where(incidents.c.id == incident_id).with_for_update()
            row = conn.execute(query).first()
            if row is None or row.status != "open":
                raise ValueError("Incident cannot be diagnosed in its current state")
            conn.execute(update(incidents).where(incidents.c.id == incident_id).values(diagnosis=diagnosis))
            self._audit(conn, actor, "diagnosis_recorded", incident_id, {})

    def set_evidence(self, incident_id: str, evidence: dict, actor: str):
        with self.engine.begin() as conn:
            query = select(incidents.c.status).where(incidents.c.id == incident_id).with_for_update()
            row = conn.execute(query).first()
            if row is None or row.status != "open":
                raise ValueError("Evidence is fixed after a proposal")
            conn.execute(update(incidents).where(incidents.c.id == incident_id).values(evidence=evidence))
            self._audit(conn, actor, "evidence_refreshed", incident_id, {})

    def propose(self, incident_id: str, action: dict, actor: str) -> str:
        action_digest = digest(action)
        with self.engine.begin() as conn:
            query = select(incidents.c.status).where(incidents.c.id == incident_id).with_for_update()
            row = conn.execute(query).first()
            if row is None or row.status != "open":
                raise ValueError("Incident already has a proposal or is closed")
            conn.execute(update(incidents).where(incidents.c.id == incident_id).values(
                proposal=action, proposal_digest=action_digest, status="pending"))
            self._audit(conn, actor, "action_proposed", incident_id,
                        {"action": action, "digest": action_digest})
        return action_digest

    def claim_approval(self, incident_id: str, action_digest: str, actor: str) -> dict:
        with self.engine.begin() as conn:
            row = conn.execute(select(incidents).where(incidents.c.id == incident_id).with_for_update()).first()
            if (row is None or row.status != "pending" or row.proposal_digest != action_digest
                    or digest(row.proposal) != action_digest):
                raise ValueError("Proposal is missing, changed, or already approved")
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

    def audit_events(self) -> list[dict]:
        with self.engine.connect() as conn:
            return [dict(row._mapping) for row in conn.execute(
                select(audit).order_by(audit.c.at.desc()).limit(200))]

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
