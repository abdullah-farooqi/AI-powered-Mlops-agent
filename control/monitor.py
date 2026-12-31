"""Scheduled model drift and service checks for the single Iris deployment."""

import os
import time
import uuid
import logging
from datetime import datetime, timedelta, timezone
from pathlib import Path

import pandas as pd
import requests
from mlflow.tracking import MlflowClient

from api.storage import PredictionStore
from control.storage import ControlStore

FEATURES = ["sepal_length", "sepal_width", "petal_length", "petal_width"]
logger = logging.getLogger("mlops.monitor")


def drift_share(result: dict) -> float | None:
    """Find the dataset-level drift share, or return unknown for an unexpected report schema."""
    if isinstance(result, dict):
        metric_name = result.get("metric_name", "")
        metric_type = result.get("config", {}).get("type", "")
        value = result.get("value", {})
        if (("DriftedColumnsCount" in metric_name or metric_type == "evidently:metric_v2:DriftedColumnsCount")
                and isinstance(value, dict) and isinstance(value.get("share"), (int, float))):
            share = float(value["share"])
            return share if 0 <= share <= 1 else None
        for value in result.values():
            found = drift_share(value)
            if found is not None:
                return found
    elif isinstance(result, list):
        for value in result:
            found = drift_share(value)
            if found is not None:
                return found
    return None


def evaluate_drift(current: pd.DataFrame, reference: pd.DataFrame, path: Path) -> float | None:
    from evidently import Report
    from evidently.presets import DataDriftPreset

    snapshot = Report([DataDriftPreset(columns=FEATURES)]).run(current[FEATURES], reference[FEATURES])
    snapshot.save_html(str(path))
    return drift_share(snapshot.dict())


def _create_once(db: ControlStore, source: str, title: str, evidence: dict):
    cutoff = datetime.now(timezone.utc) - timedelta(hours=24)

    def recent(row):
        created = row["created_at"]
        return (created if created.tzinfo else created.replace(tzinfo=timezone.utc)) >= cutoff

    if not any(row["source"] == source and recent(row) for row in db.list_incidents()):
        db.create_incident(title, source, evidence)


def check_once(db: ControlStore, predictions: PredictionStore):
    predictions.prune()
    try:
        response = requests.get(os.getenv("ALERTMANAGER_URL", "http://alertmanager:9093")
                                + "/api/v2/alerts", timeout=5)
        response.raise_for_status()
        alerts = response.json()
        if not isinstance(alerts, list):
            raise ValueError("Alertmanager did not return an alert list")
        for alert in alerts:
            if alert.get("status", {}).get("state") == "active":
                labels = alert.get("labels", {})
                name = labels.get("alertname", "Service alert")
                _create_once(db, f"alert:{name}", name,
                             {"alert": {"status": "firing", "labels": labels}})
    except (requests.RequestException, ValueError, TypeError):
        pass
    try:
        response = requests.get(os.getenv("INFERENCE_URL", "http://api:8000") + "/version", timeout=5)
        response.raise_for_status()
        version = response.json().get("model_version")
        if not version:
            raise ValueError("No serving model version")
    except (requests.RequestException, ValueError):
        _create_once(db, "service", "Inference service unavailable", {"service": {"status": "unknown"}})
        return

    rows = [row for row in predictions.recent() if row["model_version"] == version and row["features"]]
    min_samples = int(os.getenv("DRIFT_MIN_SAMPLES", "30"))
    if min_samples < 20:
        raise ValueError("DRIFT_MIN_SAMPLES must be at least 20")
    if len(rows) < min_samples:
        db.add_report(version, "insufficient_data",
                      {"sample_count": len(rows), "required": min_samples}, None)
        return
    newest = max(row["created_at"] for row in rows)
    if newest.tzinfo is None:
        newest = newest.replace(tzinfo=timezone.utc)
    if newest < datetime.now(timezone.utc) - timedelta(hours=24):
        db.add_report(version, "stale_telemetry", {"last_sample_at": newest.isoformat()}, None)
        return

    try:
        registry = MlflowClient(tracking_uri=os.getenv("MLFLOW_TRACKING_URI", "http://mlflow:5000"))
        model = registry.get_model_version("iris_classifier", version)
        reference_path = registry.download_artifacts(model.run_id, "reference/raw_data.csv")
        reference = pd.read_csv(reference_path)[FEATURES]
        current = pd.DataFrame([row["features"] for row in rows], columns=FEATURES)
        report_id = str(uuid.uuid4())
        report_dir = Path(os.getenv("REPORT_DIR", "/reports"))
        report_dir.mkdir(parents=True, exist_ok=True)
        path = report_dir / f"{report_id}.html"
        share = evaluate_drift(current, reference, path)
        status = "drift_detected" if share is not None and share >= 0.5 else (
            "measured" if share is not None else "unknown")
        summary = {"drifted_column_share": share, "sample_count": len(current),
                   "reference_run_id": model.run_id}
        db.add_report(version, status, summary, f"/reports/{report_id}", report_id)
        if status == "drift_detected":
            _create_once(db, "drift", "Input feature drift detected", {"drift": {
                "status": status, **summary, "report_link": f"/reports/{report_id}"}})
    except Exception:
        db.add_report(version, "unknown", {"reason": "Reference data or drift evaluation unavailable"}, None)


def main():
    db = ControlStore(os.environ["DATABASE_URL"])
    predictions = PredictionStore(os.environ["DATABASE_URL"])
    interval = max(60, int(os.getenv("MONITOR_INTERVAL_SECONDS", "300")))
    while True:
        try:
            check_once(db, predictions)
        except Exception as exc:
            # A later cycle can recover; never report an unmeasured model as healthy.
            logger.warning("Monitoring cycle failed: %s", type(exc).__name__)
        time.sleep(interval)


if __name__ == "__main__":
    main()
