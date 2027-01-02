"""Prediction and delayed label records shared by serving and the control plane."""

import hashlib
import json
import os
from datetime import datetime, timedelta, timezone

from sqlalchemy import (JSON, Column, DateTime, Float, MetaData, String, Table,
                        create_engine, delete, insert, select, text, update)
from sqlalchemy.schema import CreateSchema
from pydantic import TypeAdapter
from training.contract import Resource
from training.runtime import NATIVE

metadata = MetaData()
RECENT_DAYS = 30
predictions = Table(
    "predictions", metadata,
    Column("id", String(36), primary_key=True),
    Column("model_version", String(80), nullable=False),
    Column("outcome", Float, nullable=False),
    Column("created_at", DateTime(timezone=True), nullable=False),
    Column("features", JSON, nullable=True),
    Column("label", Float, nullable=True),
    Column("labeled_at", DateTime(timezone=True), nullable=True),
    Column("payload_hash", String(64), nullable=True),
)


def workspace_engine(url: str, pipeline_id: str | None = None):
    """Isolate a deployment's records without rewriting existing tables."""
    pipeline_id = TypeAdapter(Resource).validate_python(pipeline_id or NATIVE.id)
    engine = create_engine(url, pool_pre_ping=True)
    if engine.dialect.name == "postgresql":
        schema = "p_" + pipeline_id
        if len(schema) > 63:
            raise ValueError("Pipeline ID is too long for a PostgreSQL schema")
        engine = engine.execution_options(schema_translate_map={None: schema})
        with engine.begin() as conn:
            conn.execute(text("SELECT pg_advisory_xact_lock(hashtext(:schema))"), {"schema": schema})
            conn.execute(CreateSchema(schema, if_not_exists=True))
            metadata.create_all(conn)
            conn.execute(text(f"ALTER TABLE {conn.dialect.identifier_preparer.quote(schema)}.predictions "
                              "ADD COLUMN IF NOT EXISTS payload_hash varchar(64)"))
            old_columns = conn.execute(text("""
                SELECT column_name FROM information_schema.columns
                WHERE table_schema = :schema AND table_name = 'predictions'
                  AND column_name IN ('outcome', 'label')
                  AND data_type IN ('smallint', 'integer', 'bigint')
            """), {"schema": schema}).scalars().all()
            table_name = conn.dialect.identifier_preparer.quote(schema) + ".predictions"
            for column in old_columns:
                conn.execute(text(f"ALTER TABLE {table_name} ALTER COLUMN {column} "
                                  f"TYPE DOUBLE PRECISION USING {column}::DOUBLE PRECISION"))
    else:
        if pipeline_id != NATIVE.id:
            raise ValueError("Connected pipeline storage requires PostgreSQL")
        metadata.create_all(engine)
        if engine.dialect.name == "sqlite":
            with engine.begin() as conn:
                columns = {row[1] for row in conn.execute(text("PRAGMA table_info(predictions)"))}
                if "payload_hash" not in columns:
                    conn.execute(text("ALTER TABLE predictions ADD COLUMN payload_hash varchar(64)"))
    return engine


class PredictionStore:
    def __init__(self, url: str, pipeline_id: str | None = None):
        self.engine = workspace_engine(url, pipeline_id)

    def record(self, prediction_id: str, version: str, outcome: int | float, features: list[float | str]) -> None:
        sampling_rate = float(os.getenv("FEATURE_SAMPLE_RATE", "0.1"))
        if not 0 <= sampling_rate <= 1:
            raise ValueError("FEATURE_SAMPLE_RATE must be between 0 and 1")
        # The ID gives stable sampling across retries and processes.
        sampled = int(prediction_id.replace("-", "")[:8], 16) / 0xFFFFFFFF < sampling_rate
        with self.engine.begin() as conn:
            conn.execute(insert(predictions).values(
                id=prediction_id, model_version=version, outcome=outcome,
                created_at=datetime.now(timezone.utc), features=features if sampled else None,
                payload_hash=self.payload_hash(version, outcome, features),
            ))

    @staticmethod
    def payload_hash(version: str, outcome: int | float, features: list[float | str]) -> str:
        payload = json.dumps([version, outcome, features], separators=(",", ":"), ensure_ascii=False)
        return hashlib.sha256(payload.encode()).hexdigest()

    def add_label(self, prediction_id: str, label: int | float) -> bool:
        with self.engine.begin() as conn:
            result = conn.execute(update(predictions).where(
                predictions.c.id == prediction_id, predictions.c.label.is_(None)
            ).values(label=label, labeled_at=datetime.now(timezone.utc)))
            return result.rowcount == 1

    def exists(self, prediction_id: str) -> bool:
        with self.engine.connect() as conn:
            return conn.scalar(select(predictions.c.id).where(predictions.c.id == prediction_id)) is not None

    def get(self, prediction_id: str) -> dict | None:
        with self.engine.connect() as conn:
            row = conn.execute(select(predictions).where(predictions.c.id == prediction_id)).first()
        return dict(row._mapping) if row else None

    def recent(self, days: int = RECENT_DAYS) -> list[dict]:
        since = datetime.now(timezone.utc) - timedelta(days=days)
        with self.engine.connect() as conn:
            return [dict(row._mapping) for row in conn.execute(
                select(predictions).where(predictions.c.created_at >= since)
            )]

    def prune(self) -> int:
        days = int(os.getenv("PREDICTION_RETENTION_DAYS", "30"))
        if days < 1:
            raise ValueError("PREDICTION_RETENTION_DAYS must be positive")
        with self.engine.begin() as conn:
            result = conn.execute(delete(predictions).where(
                predictions.c.created_at < datetime.now(timezone.utc) - timedelta(days=days)
            ))
            return result.rowcount
