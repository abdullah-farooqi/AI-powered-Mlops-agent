"""Approve a candidate registry version for Kubernetes serving, or roll it back."""

import argparse
import os
import time

import requests
from mlflow.tracking import MlflowClient

from agent.tools.kubernetes_tools import ALLOWED_DEPLOYMENT, ALLOWED_NAMESPACE, _get_k8s_clients
from training.runtime import NATIVE

DEPLOYMENT = ALLOWED_DEPLOYMENT
MODEL_NAME = NATIVE.model_name


def _environment(deployment):
    container = next((c for c in deployment.spec.template.spec.containers if c.name == NATIVE.container), None)
    if container is None:
        raise RuntimeError("Inference container is missing from deployment")
    return {item.name: item.value for item in (container.env or [])}


def _patch(apps, version, tracking_uri, previous_version, previous_uri):
    body = {"spec": {"template": {
        "metadata": {"annotations": {
            "mlops.example/previous-version": previous_version or "",
            "mlops.example/previous-tracking-uri": previous_uri or "",
        }},
        "spec": {"containers": [{"name": NATIVE.container, "env": [
            {"name": "MODEL_VERSION", "value": version},
            {"name": "MLFLOW_TRACKING_URI", "value": tracking_uri},
        ]}]},
    }}}
    return apps.patch_namespaced_deployment(
        name=DEPLOYMENT, namespace=ALLOWED_NAMESPACE, body=body, _request_timeout=10,
    )


def _wait_rollout(apps, generation, deadline):
    while time.monotonic() < deadline:
        dep = apps.read_namespaced_deployment(name=DEPLOYMENT, namespace=ALLOWED_NAMESPACE, _request_timeout=10)
        desired = dep.spec.replicas or 0
        if (desired > 0 and (dep.status.observed_generation or 0) >= generation
                and (dep.status.updated_replicas or 0) == desired
                and (dep.status.ready_replicas or 0) == desired
                and (dep.status.available_replicas or 0) == desired):
            return
        time.sleep(2)
    raise TimeoutError("Kubernetes deployment did not become fully ready before timeout")


def _verify_api(base_url, version, deadline):
    base_url = base_url.rstrip("/")
    last_error = "API did not respond"
    while time.monotonic() < deadline:
        try:
            ready = requests.get(f"{base_url}/ready", timeout=5)
            meta = requests.get(f"{base_url}/version", timeout=5)
            prediction = requests.post(f"{base_url}/predict", json={"features": NATIVE.probe}, timeout=5)
            if (ready.status_code == 200 and ready.json().get("model_version") == version
                    and meta.status_code == 200 and meta.json().get("model_version") == version
                    and meta.json().get("pipeline_id") == NATIVE.id and meta.json().get("model_name") == MODEL_NAME
                    and prediction.status_code == 200
                    and prediction.json().get("model_version") == version):
                outcome = prediction.json().get("prediction")
                if (type(outcome) is not int if NATIVE.task == "classification"
                        else type(outcome) not in (int, float)):
                    raise ValueError("Served prediction has the wrong type")
                NATIVE.outcome(outcome)
                return
            last_error = f"ready={ready.status_code}, version={meta.status_code}, predict={prediction.status_code}"
        except (requests.RequestException, ValueError) as exc:
            last_error = str(exc)
        time.sleep(2)
    raise TimeoutError(f"API did not verify model version {version}: {last_error}")


def switch_model(action, tracking_uri, pod_tracking_uri, api_url, approved=False, timeout=120,
                 expected_version=None):
    """Change the pinned version only after explicit approval and verify the served result."""
    if not approved:
        raise PermissionError("Deployment and rollback require --approve")
    if action not in {"deploy", "rollback"}:
        raise ValueError("Action must be deploy or rollback")
    if not api_url.startswith(("http://", "https://")):
        raise ValueError("api_url must be an HTTP(S) endpoint reachable from this machine")
    if not pod_tracking_uri.startswith(("http://", "https://")):
        raise ValueError("pod_tracking_uri must be an HTTP(S) MLflow endpoint reachable by pods")
    if timeout <= 0:
        raise ValueError("timeout must be positive")

    registry = MlflowClient(tracking_uri=tracking_uri)
    _, apps = _get_k8s_clients()
    current = apps.read_namespaced_deployment(name=DEPLOYMENT, namespace=ALLOWED_NAMESPACE, _request_timeout=10)
    env = _environment(current)
    old_version = env.get("MODEL_VERSION", "")
    old_uri = env.get("MLFLOW_TRACKING_URI", "")
    if action == "deploy":
        candidate = registry.get_model_version_by_alias(MODEL_NAME, "candidate")
        if candidate.status != "READY":
            raise RuntimeError(f"Candidate model version is not ready: {candidate.status}")
        if registry.get_run(candidate.run_id).data.tags.get("pipeline_id") != NATIVE.id:
            raise ValueError("Candidate version belongs to another pipeline")
        version = str(candidate.version)
        target_uri = pod_tracking_uri
    else:
        annotations = current.spec.template.metadata.annotations or {}
        version = annotations.get("mlops.example/previous-version", "")
        target_uri = annotations.get("mlops.example/previous-tracking-uri", "")
        if not version or version == "0" or not target_uri:
            raise ValueError("No previous deployed model version is recorded")
        previous = registry.get_model_version(MODEL_NAME, version)
        if previous.status != "READY":
            raise RuntimeError(f"Previous model version is not ready: {previous.status}")
        if registry.get_run(previous.run_id).data.tags.get("pipeline_id") != NATIVE.id:
            raise ValueError("Previous version belongs to another pipeline")
    if version == old_version and target_uri == old_uri:
        raise ValueError(f"Version {version} is already deployed")
    if expected_version is not None and version != str(expected_version):
        raise ValueError(f"Approved model version {expected_version} no longer matches target {version}")

    patched = _patch(apps, version, target_uri, old_version, old_uri)
    deadline = time.monotonic() + timeout
    try:
        _wait_rollout(apps, patched.metadata.generation, deadline)
        _verify_api(api_url, version, deadline)
        registry.set_registered_model_alias(MODEL_NAME, "champion", version)
    except Exception as exc:
        if old_version and old_version != "0" and old_uri:
            try:
                restored = _patch(apps, old_version, old_uri, version, target_uri)
                _wait_rollout(apps, restored.metadata.generation, time.monotonic() + timeout)
                _verify_api(api_url, old_version, time.monotonic() + timeout)
            except Exception as restore_exc:
                raise RuntimeError(f"{action} failed: {exc}; restore also failed: {restore_exc}") from exc
            raise RuntimeError(f"{action} failed and prior version {old_version} was restored: {exc}") from exc
        raise RuntimeError(f"{action} failed; no previous serving version to restore: {exc}") from exc
    return {"action": action, "model_name": MODEL_NAME, "model_version": version, "previous_version": old_version}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("action", choices=["deploy", "rollback"])
    parser.add_argument("--tracking-uri", default=os.getenv("MLFLOW_TRACKING_URI", "http://localhost:5060"))
    parser.add_argument("--pod-tracking-uri", required=True)
    parser.add_argument("--api-url", required=True, help="Reachable prediction API URL, for example a port-forward")
    parser.add_argument("--approve", action="store_true")
    parser.add_argument("--timeout", type=int, default=120)
    args = parser.parse_args()
    print(switch_model(args.action, args.tracking_uri, args.pod_tracking_uri, args.api_url,
                       approved=args.approve, timeout=args.timeout))


if __name__ == "__main__":
    main()
