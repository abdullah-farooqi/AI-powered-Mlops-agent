"""Prediction and delayed label records shared by serving and the control plane."""

import os
from datetime import datetime, timedelta, timezone

from sqlalchemy import (JSON, Column, DateTime, Integer, MetaData, String, Table,
                        create_engine, delete, insert, select, update)

metadata = MetaData()
predictions = Table(
    "predictions", metadata,
    Column("id", String(36), primary_key=True),
    Column("model_version", String(80), nullable=False),
    Column("outcome", Integer, nullable=False),
    Column("created_at", DateTime(timezone=True), nullable=False),
    Column("features", JSON, nullable=True),
    Column("label", Integer, nullable=True),
    Column("labeled_at", DateTime(timezone=True), nullable=True),
)


class PredictionStore:
    def __init__(self, url: str):
        self.engine = create_engine(url, pool_pre_ping=True)
        metadata.create_all(self.engine)

    def record(self, prediction_id: str, version: str, outcome: int, features: list[float]) -> None:
        sampling_rate = float(os.getenv("FEATURE_SAMPLE_RATE", "0.1"))
        if not 0 <= sampling_rate <= 1:
            raise ValueError("FEATURE_SAMPLE_RATE must be between 0 and 1")
        # The ID gives stable sampling across retries and processes.
        sampled = int(prediction_id.replace("-", "")[:8], 16) / 0xFFFFFFFF < sampling_rate
        with self.engine.begin() as conn:
            conn.execute(insert(predictions).values(
                id=prediction_id, model_version=version, outcome=outcome,
                created_at=datetime.now(timezone.utc), features=features if sampled else None,
            ))

    def add_label(self, prediction_id: str, label: int) -> bool:
        with self.engine.begin() as conn:
            result = conn.execute(update(predictions).where(
                predictions.c.id == prediction_id, predictions.c.label.is_(None)
            ).values(label=label, labeled_at=datetime.now(timezone.utc)))
            return result.rowcount == 1

    def recent(self, days: int = 30) -> list[dict]:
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
