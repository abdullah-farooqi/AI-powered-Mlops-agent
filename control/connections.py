"""Registered external pipelines and their isolated connector credentials."""

import hashlib
import hmac
import secrets
from datetime import datetime, timezone

from sqlalchemy import JSON, Column, DateTime, MetaData, String, Table, create_engine, insert, select, text, update
from sqlalchemy.exc import IntegrityError

from training.contract import ConnectedPipeline
from training.runtime import NATIVE

metadata = MetaData()
connections = Table(
    "connected_pipelines", metadata,
    Column("id", String(61), primary_key=True),
    Column("profile", JSON, nullable=False),
    Column("token_hash", String(64), nullable=False),
    Column("created_at", DateTime(timezone=True), nullable=False),
)


def public_profile(profile):
    return {"id": profile.id, "name": profile.name, "task": profile.task,
            "kind": "native" if profile.id == NATIVE.id else "connected",
            "features": [feature.model_dump() for feature in profile.features],
            "classes": profile.classes,
            "allow_rerun": getattr(profile, "allow_rerun", False),
            "rule": profile.rule.model_dump() if isinstance(profile, ConnectedPipeline) and profile.rule else None}


class PipelineRegistry:
    def __init__(self, url: str):
        self.engine = create_engine(url, pool_pre_ping=True)
        metadata.create_all(self.engine)

    def list(self):
        with self.engine.connect() as conn:
            profiles = [ConnectedPipeline.model_validate(row)
                        for row in conn.execute(select(connections.c.profile)).scalars()]
        return [public_profile(NATIVE), *(public_profile(profile) for profile in profiles)]

    def get(self, pipeline_id: str):
        if pipeline_id == NATIVE.id:
            return NATIVE
        with self.engine.connect() as conn:
            data = conn.scalar(select(connections.c.profile).where(connections.c.id == pipeline_id))
        return ConnectedPipeline.model_validate(data) if data else None

    def register(self, profile: ConnectedPipeline) -> str:
        if profile.id == NATIVE.id:
            raise ValueError("Pipeline ID is already in use")
        token = secrets.token_urlsafe(32)
        with self.engine.begin() as conn:
            if self.engine.dialect.name == "postgresql" and conn.scalar(text(
                    "SELECT 1 FROM pg_namespace WHERE nspname = :schema"), {"schema": "p_" + profile.id}):
                raise ValueError("Pipeline storage already exists for this ID")
            try:
                conn.execute(insert(connections).values(
                    id=profile.id, profile=profile.model_dump(),
                    token_hash=hashlib.sha256(token.encode()).hexdigest(),
                    created_at=datetime.now(timezone.utc)))
            except IntegrityError:
                raise ValueError("Pipeline ID is already in use") from None
        return token

    def authenticate(self, pipeline_id: str, token: str | None) -> ConnectedPipeline | None:
        if not token or len(token) > 256:
            return None
        with self.engine.connect() as conn:
            row = conn.execute(select(connections.c.profile, connections.c.token_hash).where(
                connections.c.id == pipeline_id)).first()
        if row is None or not hmac.compare_digest(row.token_hash, hashlib.sha256(token.encode()).hexdigest()):
            return None
        return ConnectedPipeline.model_validate(row.profile)

    def rotate_token(self, pipeline_id: str) -> str:
        token = secrets.token_urlsafe(32)
        with self.engine.begin() as conn:
            result = conn.execute(update(connections).where(connections.c.id == pipeline_id).values(
                token_hash=hashlib.sha256(token.encode()).hexdigest()))
        if result.rowcount != 1:
            raise ValueError("Connected pipeline not found")
        return token
