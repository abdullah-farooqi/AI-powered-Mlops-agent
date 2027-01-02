"""Scheduled feature drift and service checks for the configured deployment."""

import os
import math
import time
import uuid
import logging
from datetime import datetime, timedelta, timezone
from pathlib import Path

import pandas as pd
import requests
from mlflow.tracking import MlflowClient

from api.storage import PredictionStore
from control.connections import PipelineRegistry
from control.storage import ControlStore
from training.runtime import NATIVE

FEATURES = NATIVE.columns
DRIFT_THRESHOLD = NATIVE.drift_threshold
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


def feature_results(result: dict, current: pd.DataFrame, reference: pd.DataFrame) -> list[dict]:
    def mean(series):
        if not pd.api.types.is_numeric_dtype(series):
            return None
        value = float(series.mean())
        return value if math.isfinite(value) else None

    # Evidently chooses the test and its direction per column. Use its verdict.
    verdicts = {test["metric_config"]["metric_id"]: test["status"]
                for test in result.get("tests", []) if test.get("id") == "drift"}
    rows = []
    for metric in result.get("metrics", []):
        config = metric.get("config", {})
        column = config.get("column")
        if config.get("type") != "evidently:metric_v2:ValueDrift" or column not in current or column not in reference:
            continue
        score = metric.get("value")
        rows.append({
            "feature": column, "method": config.get("method"),
            "drifted": {"FAIL": True, "SUCCESS": False}.get(verdicts.get(metric["id"])),
            "score": float(score) if isinstance(score, (float, int)) and math.isfinite(score) else None,
            "current_mean": mean(current[column]), "reference_mean": mean(reference[column]),
        })
    return rows


def evaluate_drift(current: pd.DataFrame, reference: pd.DataFrame, path: Path,
                   features: list[str] | None = None, threshold: float | None = None) -> dict:
    from evidently import Report
    from evidently.presets import DataDriftPreset

    columns = features or FEATURES
    preset = DataDriftPreset(columns=columns, drift_share=threshold or DRIFT_THRESHOLD)
    snapshot = Report([preset], include_tests=True).run(current[columns], reference[columns])
    snapshot.save_html(str(path))
    result = snapshot.dict()
    return {"drifted_column_share": drift_share(result), "features": feature_results(result, current, reference)}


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
        metadata = response.json()
        version = metadata.get("model_version")
        if not version or metadata.get("pipeline_id") != NATIVE.id or metadata.get("model_name") != NATIVE.model_name:
            raise ValueError("No serving model version")
    except (requests.RequestException, ValueError):
        _create_once(db, "service", "Inference service unavailable", {"service": {"status": "unknown"}})
        return

    rows = [row for row in predictions.recent() if row["model_version"] == version and row["features"]]
    min_samples = int(os.getenv("DRIFT_MIN_SAMPLES", "30"))
    if min_samples < 20:
        raise ValueError("DRIFT_MIN_SAMPLES must be at least 20")
    summary = {"sample_count": len(rows), "required": min_samples,
               "column_count": len(FEATURES), "incident_threshold": DRIFT_THRESHOLD}
    if len(rows) < min_samples:
        db.add_report(version, "insufficient_data", summary, None)
        return
    newest = max(row["created_at"] for row in rows)
    if newest.tzinfo is None:
        newest = newest.replace(tzinfo=timezone.utc)
    summary["last_sample_at"] = newest.isoformat()
    if newest < datetime.now(timezone.utc) - timedelta(hours=24):
        db.add_report(version, "stale_telemetry", summary, None)
        return

    try:
        registry = MlflowClient(tracking_uri=os.getenv("MLFLOW_TRACKING_URI", "http://mlflow:5000"))
        model = registry.get_model_version(NATIVE.model_name, version)
        tags = registry.get_run(model.run_id).data.tags
        if tags.get("pipeline_id") != NATIVE.id:
            raise ValueError("Serving reference belongs to a different pipeline")
        artifact = tags["reference_path"]
        if not artifact.startswith("reference/") or Path(artifact).parts != ("reference", Path(artifact).name):
            raise ValueError("Invalid reference artifact")
        reference_path = registry.download_artifacts(model.run_id, artifact)
        categories = {f.name: str for f in NATIVE.features if f.kind == "category"}
        reference = pd.read_csv(reference_path, usecols=FEATURES, dtype=categories)[FEATURES]
        current = pd.DataFrame([row["features"] for row in rows], columns=FEATURES)
        report_id = str(uuid.uuid4())
        report_dir = Path(os.getenv("REPORT_DIR", "/reports"))
        report_dir.mkdir(parents=True, exist_ok=True)
        path = report_dir / f"{report_id}.html"
        summary["reference_run_id"] = model.run_id
        summary.update(evaluate_drift(current, reference, path))
        share = summary["drifted_column_share"]
        status = "drift_detected" if share is not None and share >= DRIFT_THRESHOLD else (
            "measured" if share is not None else "unknown")
        db.add_report(version, status, summary, f"/reports/{report_id}", report_id)
        if status == "drift_detected":
            _create_once(db, "drift", "Input feature drift detected", {"drift": {
                "status": status, **{k: v for k, v in summary.items() if k != "features"},
                "model_version": version, "report_link": f"/reports/{report_id}"}})
    except Exception:
        db.add_report(version, "unknown", {**summary, "reason": "Reference data or drift evaluation unavailable"}, None)


def check_connected_once(url: str, registry: PipelineRegistry,
                         stores: dict[str, tuple[ControlStore, PredictionStore]] | None = None):
    min_samples = int(os.getenv("DRIFT_MIN_SAMPLES", "30"))
    if min_samples < 20:
        raise ValueError("DRIFT_MIN_SAMPLES must be at least 20")
    if stores is None:
        stores = {}
    for item in registry.list():
        if item["kind"] != "connected":
            continue
        profile = registry.get(item["id"])
        if not profile.features:
            continue
        if profile.id not in stores:
            stores[profile.id] = (ControlStore(url, profile.id), PredictionStore(url, profile.id))
        db, predictions = stores[profile.id]
        latest = db.latest_pipeline_event()
        if latest is None:
            continue
        version = latest["run_id"]
        rows = [row for row in predictions.recent() if row["model_version"] == version and row["features"]]
        summary = {"sample_count": len(rows), "required": min_samples,
                   "column_count": len(profile.features), "incident_threshold": profile.drift_threshold}
        reference = db.reference(version)
        if reference is None:
            db.add_report(version, "unknown", {**summary, "reason": "No reference data for this run"}, None)
            continue
        if len(rows) < min_samples:
            db.add_report(version, "insufficient_data", summary, None)
            continue
        newest = max(row["created_at"] for row in rows)
        if newest.tzinfo is None:
            newest = newest.replace(tzinfo=timezone.utc)
        summary["last_sample_at"] = newest.isoformat()
        if newest < datetime.now(timezone.utc) - timedelta(hours=24):
            db.add_report(version, "stale_telemetry", summary, None)
            continue
        try:
            columns = profile.columns
            current_frame = pd.DataFrame([row["features"] for row in rows], columns=columns)
            reference_frame = pd.DataFrame(reference, columns=columns)
            report_id = str(uuid.uuid4())
            report_dir = Path(os.getenv("REPORT_DIR", "/reports"))
            report_dir.mkdir(parents=True, exist_ok=True)
            path = report_dir / f"{report_id}.html"
            summary.update(evaluate_drift(current_frame, reference_frame, path, columns, profile.drift_threshold))
            share = summary["drifted_column_share"]
            status = "drift_detected" if share is not None and share >= profile.drift_threshold else (
                "measured" if share is not None else "unknown")
            db.add_report(version, status, summary, f"/reports/{report_id}", report_id)
            if status == "drift_detected":
                _create_once(db, "drift", "Input feature drift detected", {"drift": {
                    "status": status, "model_version": version, "report_link": f"/reports/{report_id}",
                    "drifted_column_share": share}})
        except Exception:
            db.add_report(version, "unknown", {**summary, "reason": "Drift evaluation unavailable"}, None)


def main():
    url = os.environ["DATABASE_URL"]
    db = ControlStore(url)
    predictions = PredictionStore(url)
    registry = PipelineRegistry(url)
    connected_stores = {}
    interval = max(60, int(os.getenv("MONITOR_INTERVAL_SECONDS", "300")))
    while True:
        try:
            check_once(db, predictions)
            check_connected_once(url, registry, connected_stores)
        except Exception as exc:
            # A later cycle can recover; never report an unmeasured model as healthy.
            logger.warning("Monitoring cycle failed: %s", type(exc).__name__)
        time.sleep(interval)


if __name__ == "__main__":
    main()
