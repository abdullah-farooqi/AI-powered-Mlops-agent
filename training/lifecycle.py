"""Registry and quality-gate operations shared by the DAG and local checks."""

from datetime import datetime, timezone
import math

from mlflow.tracking import MlflowClient
from training.runtime import NATIVE


def evaluate_run(run_id: str, tracking_uri: str, profile=NATIVE) -> dict:
    client = MlflowClient(tracking_uri=tracking_uri)
    try:
        metrics = client.get_run(run_id).data.metrics
    except Exception as exc:
        raise RuntimeError(f"Failed retrieving MLflow metrics for run '{run_id}': {exc}") from exc
    if not metrics:
        raise ValueError(f"Run '{run_id}' contains no logged metrics.")
    required = ("f1_score", "accuracy") if profile.task == "classification" else ("mae", "rmse")
    if any(name not in metrics for name in required):
        raise ValueError(f"Run '{run_id}' is missing required quality metrics.")
    scores = {name: float(metrics[name]) for name in required}
    if any(not math.isfinite(value) or value < 0 or (profile.task == "classification" and value > 1)
           for value in scores.values()):
        raise ValueError(f"Run '{run_id}' has invalid quality metrics.")
    return scores


def enforce_quality(score: float, minimum: float | None = None, profile=NATIVE) -> None:
    threshold = profile.quality_threshold if minimum is None else minimum
    classification = profile.task == "classification"
    if any(type(value) not in (int, float) or not math.isfinite(value) or value < 0
           or (classification and value > 1) for value in (score, threshold)):
        raise ValueError("Quality scores and thresholds must be finite numbers within the metric's range.")
    failed = score < threshold if classification else score > threshold
    if failed:
        bound = "minimum" if classification else "maximum"
        raise ValueError(f"Quality Gate Failed! {profile.metric}={score:.4f} violates the {bound} of {threshold}.")


def promote_run(run_id: str, tracking_uri: str, model_name: str = NATIVE.model_name) -> str:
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
