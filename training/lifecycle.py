"""Registry and quality-gate operations shared by the DAG and local checks."""

from datetime import datetime, timezone

from mlflow.tracking import MlflowClient


def evaluate_run(run_id: str, tracking_uri: str) -> dict:
    client = MlflowClient(tracking_uri=tracking_uri)
    try:
        metrics = client.get_run(run_id).data.metrics
    except Exception as exc:
        raise RuntimeError(f"Failed retrieving MLflow metrics for run '{run_id}': {exc}") from exc
    if not metrics:
        raise ValueError(f"Run '{run_id}' contains no logged metrics.")
    return {"f1_score": float(metrics.get("f1_score", 0.0)), "accuracy": float(metrics.get("accuracy", 0.0))}


def enforce_quality(f1: float, minimum: float = 0.75) -> None:
    if f1 < minimum:
        raise ValueError(
            f"Quality Gate Failed! Model F1 score ({f1:.4f}) is below minimum threshold ({minimum}). "
            "Downstream model promotion is strictly blocked."
        )


def promote_run(run_id: str, tracking_uri: str, model_name: str = "iris_classifier") -> str:
    client = MlflowClient(tracking_uri=tracking_uri)
    try:
        versions = client.search_model_versions(f"name='{model_name}'")
        matches = [version for version in versions if version.run_id == run_id]
        if len(matches) != 1:
            raise ValueError(f"Expected one registered version for run '{run_id}', found {len(matches)}")
        version = str(matches[0].version)
        client.set_model_version_tag(model_name, version, "promoted_at", datetime.now(timezone.utc).isoformat())
        client.set_registered_model_alias(model_name, "candidate", version)
        return version
    except Exception as exc:
        raise RuntimeError(f"Registry promotion failed for run '{run_id}': {exc}") from exc
