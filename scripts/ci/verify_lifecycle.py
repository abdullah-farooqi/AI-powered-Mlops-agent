"""Exercise the shipped Airflow, MLflow, and containerized inference path."""

import os
import subprocess
import time
from pathlib import Path

import requests
from mlflow.tracking import MlflowClient

from agent.tools.airflow_tools import airflow_get_dag_run_status, airflow_get_failed_tasks, airflow_trigger_dag
from training.lifecycle import enforce_quality
from training.runtime import NATIVE


def prepare_dataset():
    fixture_path = os.getenv("CI_DATA_FIXTURE")
    if not fixture_path:
        raise ValueError("CI_DATA_FIXTURE must name the isolated integration dataset")
    fixture = Path(fixture_path).read_bytes()
    path = Path(os.getenv("CI_DATA_TARGET", NATIVE.data_path))
    if path.exists():
        if path.read_bytes() != fixture:
            raise AssertionError("Existing dataset differs from the CI fixture; refusing to overwrite it")
    else:
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_bytes(fixture)


def wait_for_http(url: str, timeout: int):
    deadline = time.monotonic() + timeout
    last_error = "no response"
    while time.monotonic() < deadline:
        try:
            response = requests.get(url, timeout=5)
            if response.status_code == 200:
                return response
            last_error = f"HTTP {response.status_code}"
        except requests.RequestException as exc:
            last_error = str(exc)
        time.sleep(3)
    raise TimeoutError(f"{url} was not ready within {timeout}s: {last_error}")


def wait_for_run(run_id: str, timeout: int):
    deadline = time.monotonic() + timeout
    last_error = "no response"
    while time.monotonic() < deadline:
        result = airflow_get_dag_run_status(run_id=run_id)
        if result.get("status") == "error":
            last_error = result["error"]
            if "(401)" in last_error or "(403)" in last_error:
                raise RuntimeError(f"Airflow run lookup denied: {last_error}")
            time.sleep(5)
            continue
        state = result.get("state")
        if state == "success":
            return
        if state in {"failed", "upstream_failed"}:
            failed = airflow_get_failed_tasks(run_id=run_id)
            task_ids = [task["task_id"] for task in failed.get("failed_tasks", [])]
            raise RuntimeError(f"Airflow run {run_id} ended in state {state}; failed tasks: {task_ids}")
        time.sleep(5)
    raise TimeoutError(f"Airflow run {run_id} did not finish within {timeout}s: {last_error}")


def main():
    prepare_dataset()
    airflow_url = os.getenv("AIRFLOW_BASE_URL", "http://127.0.0.1:8080").rstrip("/")
    tracking_uri = os.getenv("MLFLOW_TRACKING_URI", "http://127.0.0.1:5060")
    api_url = os.getenv("API_BASE_URL", "http://127.0.0.1:8001").rstrip("/")
    wait_for_http(f"{tracking_uri}/health", 180)
    wait_for_http(f"{airflow_url}/health", 600)

    run_id = os.getenv("CI_RUN_ID")
    if not run_id:
        trigger = airflow_trigger_dag(confirmed=True)
        if trigger.get("status") != "success" or not trigger.get("run_id"):
            raise RuntimeError(f"Airflow trigger failed: {trigger}")
        run_id = trigger["run_id"]
    wait_for_run(run_id, 600)

    registry = MlflowClient(tracking_uri=tracking_uri)
    candidate = registry.get_model_version_by_alias(NATIVE.model_name, "candidate")
    version = str(candidate.version)
    experiment = registry.get_experiment_by_name(NATIVE.experiment)
    if experiment is None:
        raise AssertionError("Training experiment was not created")
    matching_runs = [
        run for run in registry.search_runs([experiment.experiment_id], max_results=100)
        if run.data.tags.get("airflow_dag_run_id") == run_id
    ]
    if len(matching_runs) != 1 or candidate.run_id != matching_runs[0].info.run_id or candidate.status != "READY":
        raise AssertionError("Candidate version does not match the successful Airflow run")
    score = matching_runs[0].data.metrics.get(NATIVE.metric)
    if score is None:
        raise AssertionError(f"Candidate run is missing {NATIVE.metric}")
    enforce_quality(score)

    env = os.environ.copy()
    env["MODEL_VERSION"] = version
    subprocess.run(
        ["docker", "compose", "up", "-d", "--build", "--no-deps", "api"],
        env=env, check=True,
    )
    ready = wait_for_http(f"{api_url}/ready", 180)
    metadata = requests.get(f"{api_url}/version", timeout=5)
    prediction = requests.post(
        f"{api_url}/predict", json={"features": NATIVE.probe}, timeout=5,
    )
    invalid = requests.post(f"{api_url}/predict", json={"features": NATIVE.probe[:-1]}, timeout=5)
    wrong_type = [*NATIVE.probe]
    wrong_type[0] = True if NATIVE.features[0].kind == "number" else 123
    invalid_value = requests.post(f"{api_url}/predict", json={"features": wrong_type}, timeout=5)
    served = prediction.json() if prediction.status_code == 200 else {}
    served_outcome = served.get("prediction")
    valid_outcome = (type(served_outcome) is int if NATIVE.task == "classification"
                     else type(served_outcome) in (int, float))
    if not (ready.json().get("model_version") == version
            and metadata.status_code == 200 and metadata.json().get("model_version") == version
            and metadata.json().get("pipeline_id") == NATIVE.id
            and metadata.json().get("model_name") == NATIVE.model_name
            and prediction.status_code == 200 and served.get("model_version") == version
            and served.get("prediction_id") and valid_outcome
            and invalid.status_code == invalid_value.status_code == 422):
        raise AssertionError("Containerized API did not serve the exact promoted version or reject invalid input")
    metrics = requests.get(f"{api_url}/metrics", timeout=5)
    if metrics.status_code != 200 or "inference_model_ready 1" not in metrics.text:
        raise AssertionError("Inference metrics did not report the ready model")

    env["MODEL_VERSION"] = "999999"
    subprocess.run(["docker", "compose", "up", "-d", "--no-deps", "api"],
                   env=env, check=True)
    wait_for_http(f"{api_url}/health", 60)
    unready = requests.get(f"{api_url}/ready", timeout=5)
    if unready.status_code != 503:
        raise AssertionError("API claimed readiness for a missing registry version")

    env["MODEL_VERSION"] = version
    subprocess.run(["docker", "compose", "up", "-d", "--no-deps", "api"],
                   env=env, check=True)
    restored = wait_for_http(f"{api_url}/ready", 120)
    if restored.json().get("model_version") != version:
        raise AssertionError("API did not restore the verified registry version")
    print(f"Verified Airflow run {run_id}, MLflow version {version}, "
          f"{NATIVE.metric} {score:.4f}, inference and fail-closed startup")


if __name__ == "__main__":
    main()
