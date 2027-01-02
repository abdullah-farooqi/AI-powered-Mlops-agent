import os
import math
from typing import Dict, Any, List, Optional
import mlflow
from mlflow.tracking import MlflowClient
from training.runtime import NATIVE


def _get_client() -> MlflowClient:
    """Connect to MLflow server. Sets strict timeouts and retries so failures fail fast."""
    os.environ["MLFLOW_HTTP_REQUEST_TIMEOUT"] = os.getenv("MLFLOW_HTTP_REQUEST_TIMEOUT", "3")
    os.environ["MLFLOW_HTTP_REQUEST_MAX_RETRIES"] = os.getenv("MLFLOW_HTTP_REQUEST_MAX_RETRIES", "1")
    tracking_uri = os.getenv("MLFLOW_TRACKING_URI", "http://localhost:5060")
    mlflow.set_tracking_uri(tracking_uri)
    return MlflowClient(tracking_uri=tracking_uri)


def mlflow_list_experiments_and_runs(
    experiment_name: str = NATIVE.experiment, max_results: int = 5
) -> Dict[str, Any]:
    """Task 2.1: List experiments and recent training runs with metrics."""
    try:
        client = _get_client()
        exp = client.get_experiment_by_name(experiment_name)
        if not exp:
            return {"status": "error", "error": f"Experiment '{experiment_name}' not found on MLflow server."}

        runs = client.search_runs(
            experiment_ids=[exp.experiment_id], max_results=max_results, order_by=["attributes.start_time DESC"]
        )

        run_summaries = []
        for r in runs:
            run_summaries.append(
                {
                    "run_id": r.info.run_id,
                    "status": r.info.status,
                    "start_time": r.info.start_time,
                    "metrics": r.data.metrics,
                    "tags": {k: v for k, v in r.data.tags.items() if not k.startswith("mlflow.")},
                }
            )

        return {
            "status": "success",
            "experiment_id": exp.experiment_id,
            "experiment_name": experiment_name,
            "runs_count": len(run_summaries),
            "runs": run_summaries,
        }
    except Exception as e:
        return {"status": "error", "error": f"MLflow connection error: {str(e)}"}


def mlflow_get_run_details(run_id: str) -> Dict[str, Any]:
    """Task 2.2: Retrieve model metrics, parameters, tags, and artifacts for a specific run."""
    try:
        client = _get_client()
        run = client.get_run(run_id)
        artifacts = client.list_artifacts(run_id)
        return {
            "status": "success",
            "run_id": run_id,
            "lifecycle_stage": run.info.status,
            "metrics": run.data.metrics,
            "parameters": run.data.params,
            "tags": run.data.tags,
            "dvc_data_version": run.data.tags.get("dvc_data_version", "unknown"),
            "dvc_data_hash": run.data.tags.get("dvc_data_hash", "unknown"),
            "git_commit": run.data.tags.get("git_commit", "unknown"),
            "dataset_rows": run.data.tags.get("dataset_rows", "unknown"),
            "artifacts": [a.path for a in artifacts],
        }
    except Exception as e:
        return {"status": "error", "error": f"Failed to retrieve run details for '{run_id}': {str(e)}"}


def mlflow_get_best_run(
    experiment_name: str = NATIVE.experiment,
    metric_name: str = NATIVE.metric,
    mode: str = NATIVE.metric_mode,
) -> Dict[str, Any]:
    """
    Task 2.3: Identify best run according to a specified evaluation metric.
    Enforces the configured quality gate for finished runs of the active pipeline.
    """
    try:
        if mode not in {"min", "max"}:
            return {"status": "error", "error": "mode must be min or max"}
        client = _get_client()
        exp = client.get_experiment_by_name(experiment_name)
        if not exp:
            return {"status": "error", "error": f"Experiment '{experiment_name}' not found."}

        runs = client.search_runs(experiment_ids=[exp.experiment_id])
        if not runs:
            return {"status": "error", "error": f"No runs found in experiment '{experiment_name}'."}

        # Filter strictly for FINISHED runs containing the evaluation metric
        valid_runs = [r for r in runs if r.info.status == "FINISHED" and metric_name in r.data.metrics
                      and math.isfinite(r.data.metrics[metric_name])]
        if not valid_runs:
            return {
                "status": "error",
                "error": f"No finished runs with metric '{metric_name}' found in experiment '{experiment_name}'.",
            }

        reverse_sort = mode.lower() == "max"
        sorted_runs = sorted(valid_runs, key=lambda r: r.data.metrics[metric_name], reverse=reverse_sort)
        best_run = sorted_runs[0]
        metrics = best_run.data.metrics

        score = metrics[metric_name]
        passes_quality_gate = (metric_name == NATIVE.metric and mode == NATIVE.metric_mode
                               and (score >= NATIVE.quality_threshold if mode == "max"
                                    else 0 <= score <= NATIVE.quality_threshold))
        has_provenance = "dvc_data_hash" in best_run.data.tags and "git_commit" in best_run.data.tags

        notes = []
        if not passes_quality_gate:
            notes.append("The run did not meet the configured quality criteria.")
        if not has_provenance:
            notes.append("Warning: Run lacks complete DVC data hash and Git commit provenance tags.")
        if not notes:
            notes.append("Model candidate satisfies performance gates and contains full reproducibility tags.")

        notes.append(
            "Check live serving readiness and drift alongside the training score."
        )

        return {
            "status": "success",
            "best_run_id": best_run.info.run_id,
            "target_metric": metric_name,
            "best_metric_value": metrics[metric_name],
            "all_metrics": metrics,
            "parameters": best_run.data.params,
            "dvc_data_version": best_run.data.tags.get("dvc_data_version", "unknown"),
            "dvc_data_hash": best_run.data.tags.get("dvc_data_hash", "unknown"),
            "git_commit": best_run.data.tags.get("git_commit", "unknown"),
            "production_ready_candidate": passes_quality_gate and has_provenance,
            "evaluation_assessment": " ".join(notes),
        }
    except Exception as e:
        return {"status": "error", "error": f"Error finding best run: {str(e)}"}


def mlflow_compare_runs(
    run_ids: Optional[List[str]] = None,
    experiment_name: str = NATIVE.experiment,
    last_n: int = 5,
    metric_names: Optional[List[str]] = None,
) -> Dict[str, Any]:
    """
    Task 2.4: Compare two or more runs or the last N runs of an experiment side-by-side.
    Returns structured comparison table and defensible recommendation reasoning.
    """
    try:
        client = _get_client()
        metrics_to_compare = metric_names or (["f1_score", "accuracy", "precision", "recall"]
                                              if NATIVE.task == "classification" else ["mae", "rmse"])
        runs_to_eval = []

        if run_ids:
            for rid in run_ids:
                try:
                    runs_to_eval.append(client.get_run(rid))
                except Exception as e:
                    return {"status": "error", "error": f"Failed fetching run '{rid}': {e}"}
        else:
            exp = client.get_experiment_by_name(experiment_name)
            if not exp:
                return {"status": "error", "error": f"Experiment '{experiment_name}' not found."}
            runs_to_eval = client.search_runs(
                experiment_ids=[exp.experiment_id], max_results=last_n, order_by=["attributes.start_time DESC"]
            )

        if not runs_to_eval:
            return {"status": "error", "error": "No runs available for comparison."}

        comparison = []
        for r in runs_to_eval:
            extracted_metrics = {m: r.data.metrics.get(m, None) for m in metrics_to_compare}
            comparison.append(
                {
                    "run_id": r.info.run_id,
                    "status": r.info.status,
                    "score": r.data.metrics.get(NATIVE.metric),
                    "metrics": extracted_metrics,
                    "params": r.data.params,
                    "dvc_version": r.data.tags.get("dvc_data_version", "unknown"),
                    "dvc_hash": r.data.tags.get("dvc_data_hash", "unknown"),
                    "git_commit": r.data.tags.get("git_commit", "unknown"),
                }
            )

        ranked = sorted(
            [c for c in comparison if c["status"] == "FINISHED" and c["score"] is not None
             and math.isfinite(c["score"])],
            key=lambda x: x["score"],
            reverse=NATIVE.metric_mode == "max",
        )

        recommended_run = ranked[0] if ranked else None
        reasoning = (
            f"Run {recommended_run['run_id']} has the best {NATIVE.metric} ({recommended_run['score']:.4f})."
            if recommended_run
            else "No run has valid evaluation metrics."
        )

        return {
            "status": "success",
            "compared_count": len(comparison),
            "comparison": comparison,
            "recommended_candidate": recommended_run["run_id"] if recommended_run else None,
            "recommendation_reasoning": reasoning,
        }
    except Exception as e:
        return {"status": "error", "error": f"Run comparison error: {str(e)}"}


def registry_aliases(model_name: str) -> dict:
    """Read aliases directly, since version searches can omit the alias field."""
    try:
        aliases = _get_client().get_registered_model(model_name).aliases
        return {"status": "success", "candidate": aliases.get("candidate"), "champion": aliases.get("champion")}
    except Exception:
        return {"status": "unknown"}


def mlflow_get_registered_model_info(model_name: str = NATIVE.model_name) -> Dict[str, Any]:
    """Retrieve registered versions and aliases, including candidate and champion."""
    try:
        client = _get_client()
        versions = client.search_model_versions(f"name='{model_name}'")
        ver_details = [
            {"version": str(v.version), "stage": v.current_stage, "aliases": list(v.aliases or []),
             "run_id": v.run_id, "status": v.status}
            for v in versions
        ]
        return {
            "status": "success",
            "model_name": model_name,
            "registered_versions_count": len(ver_details),
            "registered_versions": ver_details,
        }
    except Exception as e:
        return {"status": "error", "error": f"Model registry error for '{model_name}': {str(e)}"}
