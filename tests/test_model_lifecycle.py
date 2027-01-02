from pathlib import Path
import math
from types import SimpleNamespace
from unittest.mock import MagicMock
import asyncio

import pytest
from fastapi import HTTPException
from mlflow.tracking import MlflowClient
from pydantic import ValidationError

from api.main import app, lifespan, PredictionRequest, readiness_probe, get_version, predict
from deployment.lifecycle import switch_model, _verify_api
from training.train import train_and_log
from training.runtime import NATIVE
from training.contract import NativePipeline
from training.lifecycle import evaluate_run, enforce_quality, promote_run


def test_ci_dataset_preparation_preserves_existing_data(tmp_path, monkeypatch):
    from scripts.ci import verify_lifecycle

    source = Path(__file__).resolve().parent / "fixtures" / "test_quality.csv"
    destination = tmp_path / "data" / "quality.csv"
    monkeypatch.setenv("CI_DATA_FIXTURE", str(source))
    monkeypatch.setattr(verify_lifecycle, "NATIVE", NATIVE.model_copy(update={"data_path": str(destination)}))
    verify_lifecycle.prepare_dataset()
    verify_lifecycle.prepare_dataset()
    assert destination.read_bytes() == source.read_bytes()
    destination.write_text("user data\n")
    with pytest.raises(AssertionError, match="refusing to overwrite"):
        verify_lifecycle.prepare_dataset()
    assert destination.read_text() == "user data\n"


@pytest.fixture
def registered_run(tmp_path, monkeypatch):
    uri = (tmp_path / "registry").as_uri()
    monkeypatch.setenv("MLFLOW_TRACKING_URI", uri)
    monkeypatch.chdir(tmp_path)
    data = Path(__file__).resolve().parent / "fixtures" / "test_quality.csv"
    run_id = train_and_log(data_path=str(data), register_model=True,
                           airflow_dag_run_id="manual__test", save_local_model=False)
    assert not (tmp_path / "training" / "model.joblib").exists()
    return uri, run_id


def test_training_promotion_and_serving_uses_exact_registry_version(registered_run, monkeypatch):
    uri, run_id = registered_run
    metrics = evaluate_run(run_id, uri)
    assert metrics["f1_score"] >= 0.75
    enforce_quality(metrics["f1_score"])
    version = promote_run(run_id, uri)
    registry = MlflowClient(tracking_uri=uri)
    assert registry.get_model_version_by_alias(NATIVE.model_name, "candidate").run_id == run_id
    assert registry.get_run(run_id).data.tags["airflow_dag_run_id"] == "manual__test"

    monkeypatch.setenv("MODEL_VERSION", version)

    async def exercise_api():
        async with lifespan(app):
            assert readiness_probe()["model_version"] == version
            assert get_version()["model_version"] == version
            prediction = predict(PredictionRequest(features=NATIVE.probe))
            assert prediction.model_version == version
            for invalid in ([1, 2], [1, 2, "web", 4], [1, -1, "web"], [1, 2, 3], [True, 2, "web"],
                            [1, float("nan"), "web"], {"wrong": 1, "duration": 2, "channel": "web"}):
                with pytest.raises(ValidationError):
                    PredictionRequest.model_validate({"features": invalid})

    asyncio.run(exercise_api())


def test_regression_with_categories_preserves_fractional_prediction(tmp_path, monkeypatch):
    import api.main as serving

    data = tmp_path / "regression.csv"
    rows = ["offset,channel,target"]
    for index in range(60):
        offset = index - 30
        channel = "web" if index % 2 else "store"
        rows.append(f"{offset},{channel},{offset * 0.37 + (0.2 if channel == 'web' else -0.2)}")
    data.write_text("\n".join(rows) + "\n")
    profile = NativePipeline.model_validate({
        **NATIVE.model_dump(), "id": "regression-check", "name": "Regression check",
        "task": "regression", "model_name": "regression_check", "experiment": "regression-check",
        "data_path": str(data), "target": "target", "features": [
            {"name": "offset"}, {"name": "channel", "kind": "category"}],
        "classes": [], "probe": [-3, "web"], "quality_threshold": 3,
    })
    uri = (tmp_path / "registry").as_uri()
    monkeypatch.setenv("MLFLOW_TRACKING_URI", uri)
    monkeypatch.setattr(serving, "NATIVE", profile)
    run_id = train_and_log(profile=profile, register_model=True, save_local_model=False)
    metrics = evaluate_run(run_id, uri, profile)
    enforce_quality(metrics["mae"], profile=profile)
    version = promote_run(run_id, uri, profile.model_name)
    monkeypatch.setenv("MODEL_VERSION", version)

    async def exercise_api():
        async with lifespan(app):
            response = serving.predict(PredictionRequest(features=profile.probe))
            assert type(response.prediction) is float
            assert response.model_version == version

    asyncio.run(exercise_api())


@pytest.mark.parametrize("score", [math.nan, math.inf, -math.inf, -0.1, 1.1])
def test_quality_gate_rejects_invalid_scores(score):
    with pytest.raises(ValueError, match="finite numbers"):
        enforce_quality(score)


@pytest.mark.parametrize("metrics", [
    {"accuracy": 0.8}, {"f1_score": 0.8},
    {"f1_score": math.nan, "accuracy": 0.8},
    {"f1_score": 0.8, "accuracy": 1.2},
])
def test_evaluate_run_rejects_missing_or_invalid_metrics(mocker, metrics):
    registry = mocker.patch("training.lifecycle.MlflowClient")
    registry.return_value.get_run.return_value.data.metrics = metrics
    with pytest.raises(ValueError, match="quality metrics"):
        evaluate_run("run", "file:///unused")


def test_promotion_fails_if_registry_update_fails(registered_run, mocker):
    uri, run_id = registered_run
    registry = mocker.patch("training.lifecycle.MlflowClient")
    registry.return_value.search_model_versions.side_effect = RuntimeError("registry offline")
    with pytest.raises(RuntimeError, match="Registry promotion failed.*registry offline"):
        promote_run(run_id, uri)


def test_promotion_fails_when_alias_update_fails(registered_run, mocker):
    uri, run_id = registered_run
    registry = mocker.patch("training.lifecycle.MlflowClient")
    version = SimpleNamespace(run_id=run_id, version=1)
    registry.return_value.search_model_versions.return_value = [version]
    registry.return_value.set_registered_model_alias.side_effect = RuntimeError("alias write failed")
    with pytest.raises(RuntimeError, match="alias write failed"):
        promote_run(run_id, uri)


def test_training_does_not_fall_back_when_server_is_offline(monkeypatch):
    monkeypatch.setenv("MLFLOW_TRACKING_URI", "http://127.0.0.1:59999")
    monkeypatch.setattr("urllib.request.urlopen", MagicMock(side_effect=OSError("offline")))
    with pytest.raises(RuntimeError, match="tracking server unavailable"):
        train_and_log(register_model=True)


def test_unavailable_version_keeps_api_unready(monkeypatch, tmp_path):
    monkeypatch.setenv("MLFLOW_TRACKING_URI", (tmp_path / "missing").as_uri())
    monkeypatch.setenv("MODEL_VERSION", "9999")

    async def exercise_api():
        async with lifespan(app):
            with pytest.raises(HTTPException) as exc:
                readiness_probe()
            assert exc.value.status_code == 503
            assert get_version()["model_version"] is None
            with pytest.raises(HTTPException) as exc:
                predict(PredictionRequest(features=NATIVE.probe))
            assert exc.value.status_code == 503

    asyncio.run(exercise_api())


def test_deploy_requires_approval_and_verifies_served_version(registered_run, mocker):
    uri, run_id = registered_run
    version = promote_run(run_id, uri)
    dep = MagicMock()
    dep.spec.template.spec.containers = [SimpleNamespace(name="inference-service", env=[
        SimpleNamespace(name="MODEL_VERSION", value="0"),
        SimpleNamespace(name="MLFLOW_TRACKING_URI", value="http://old:5000"),
    ])]
    dep.spec.replicas = 2
    dep.status.observed_generation = 2
    dep.status.updated_replicas = 2
    dep.status.ready_replicas = 2
    dep.status.available_replicas = 2
    dep.metadata.generation = 2
    apps = MagicMock()
    apps.read_namespaced_deployment.return_value = dep
    apps.patch_namespaced_deployment.return_value = dep
    mocker.patch("deployment.lifecycle._get_k8s_clients", return_value=(None, apps))
    mocker.patch("deployment.lifecycle._verify_api")

    with pytest.raises(PermissionError):
        switch_model("deploy", uri, "http://mlflow:5000", "http://api", approved=False)
    assert not apps.patch_namespaced_deployment.called
    with pytest.raises(ValueError, match="no longer matches"):
        switch_model("deploy", uri, "http://mlflow:5000", "http://api",
                     approved=True, expected_version="999")
    assert not apps.patch_namespaced_deployment.called
    result = switch_model("deploy", uri, "http://mlflow:5000", "http://api", approved=True)
    assert result["model_version"] == version
    champion = MlflowClient(tracking_uri=uri).get_model_version_by_alias(NATIVE.model_name, "champion")
    assert str(champion.version) == version
    patch = apps.patch_namespaced_deployment.call_args.kwargs["body"]
    env_patch = patch["spec"]["template"]["spec"]["containers"][0]["env"]
    assert {v["name"]: v["value"] for v in env_patch}["MODEL_VERSION"] == version


def test_rollout_failure_restores_previous_version(registered_run, mocker):
    uri, run_id = registered_run
    promote_run(run_id, uri)
    dep = MagicMock()
    dep.spec.template.spec.containers = [SimpleNamespace(name="inference-service", env=[
        SimpleNamespace(name="MODEL_VERSION", value="7"),
        SimpleNamespace(name="MLFLOW_TRACKING_URI", value="http://old:5000"),
    ])]
    dep.metadata.generation = 2
    apps = MagicMock()
    apps.read_namespaced_deployment.return_value = dep
    apps.patch_namespaced_deployment.return_value = dep
    mocker.patch("deployment.lifecycle._get_k8s_clients", return_value=(None, apps))
    mocker.patch("deployment.lifecycle._wait_rollout", side_effect=[TimeoutError("new rollout failed"), None])
    verify = mocker.patch("deployment.lifecycle._verify_api")
    with pytest.raises(RuntimeError, match="prior version 7 was restored"):
        switch_model("deploy", uri, "http://new:5000", "http://api", approved=True)
    assert apps.patch_namespaced_deployment.call_count == 2
    restore = apps.patch_namespaced_deployment.call_args.kwargs["body"]
    assert restore["spec"]["template"]["spec"]["containers"][0]["env"][0]["value"] == "7"
    verify.assert_called_once()


def test_api_verification_requires_matching_version_and_prediction(mocker):
    import time

    ready = MagicMock(status_code=200)
    ready.json.return_value = {"model_version": "3"}
    metadata = MagicMock(status_code=200)
    metadata.json.return_value = {"model_version": "3", "pipeline_id": NATIVE.id, "model_name": NATIVE.model_name}
    prediction = MagicMock(status_code=200)
    prediction.json.return_value = {"model_version": "3", "prediction": 1}
    mocker.patch("deployment.lifecycle.requests.get", side_effect=[ready, metadata])
    mocker.patch("deployment.lifecycle.requests.post", return_value=prediction)
    _verify_api("http://api", "3", time.monotonic() + 1)


def test_rollback_restores_recorded_registry_version(registered_run, mocker):
    uri, _ = registered_run
    dep = MagicMock()
    dep.spec.template.spec.containers = [SimpleNamespace(name="inference-service", env=[
        SimpleNamespace(name="MODEL_VERSION", value="2"),
        SimpleNamespace(name="MLFLOW_TRACKING_URI", value="http://new:5000"),
    ])]
    dep.spec.template.metadata.annotations = {
        "mlops.example/previous-version": "1",
        "mlops.example/previous-tracking-uri": "http://old:5000",
    }
    dep.metadata.generation = 2
    apps = MagicMock()
    apps.read_namespaced_deployment.return_value = dep
    apps.patch_namespaced_deployment.return_value = dep
    mocker.patch("deployment.lifecycle._get_k8s_clients", return_value=(None, apps))
    mocker.patch("deployment.lifecycle._wait_rollout")
    mocker.patch("deployment.lifecycle._verify_api")
    result = switch_model("rollback", uri, "http://new:5000", "http://api", approved=True)
    assert result["model_version"] == "1"
    patch = apps.patch_namespaced_deployment.call_args.kwargs["body"]
    env = patch["spec"]["template"]["spec"]["containers"][0]["env"]
    assert {item["name"]: item["value"] for item in env} == {
        "MODEL_VERSION": "1", "MLFLOW_TRACKING_URI": "http://old:5000",
    }
    champion = MlflowClient(tracking_uri=uri).get_model_version_by_alias(NATIVE.model_name, "champion")
    assert str(champion.version) == "1"
