import uuid
from types import SimpleNamespace

import pytest
from cryptography.fernet import Fernet
from fastapi import HTTPException
from starlette.requests import Request

from api.storage import PredictionStore
from control.main import TestKeyInput, test_key as check_provider_key
from control.monitor import check_once, drift_share
from control.providers import cipher
from control.security import require_role
from control.storage import ControlStore
from control.workflow import allowed_action, execute_action, plan_action


def test_prediction_records_labels_and_retention(tmp_path, monkeypatch):
    monkeypatch.setenv("FEATURE_SAMPLE_RATE", "1")
    monkeypatch.setenv("PREDICTION_RETENTION_DAYS", "30")
    db = PredictionStore(f"sqlite:///{tmp_path / 'predictions.db'}")
    prediction_id = str(uuid.uuid4())
    db.record(prediction_id, "7", 1, [5.1, 3.5, 1.4, 0.2])
    assert db.recent()[0]["features"] == [5.1, 3.5, 1.4, 0.2]
    assert db.add_label(prediction_id, 1)
    assert not db.add_label(prediction_id, 2)
    assert db.recent()[0]["label"] == 1
    assert db.prune() == 0


def test_approval_is_exact_and_once(tmp_path):
    db = ControlStore(f"sqlite:///{tmp_path / 'control.db'}")
    incident = db.create_incident("Serving failure", "service", {"serving": "unknown"})
    action = {"tool": "k8s_restart", "namespace": "mlops-app",
              "deployment": "mlops-prediction-deployment"}
    action_digest = db.propose(incident["id"], action, "analyst")
    with pytest.raises(ValueError, match="already has a proposal"):
        db.propose(incident["id"], action, "analyst")
    with pytest.raises(ValueError, match="changed"):
        db.claim_approval(incident["id"], "0" * 64, "operator")
    assert db.claim_approval(incident["id"], action_digest, "operator") == action
    with pytest.raises(ValueError, match="already approved"):
        db.claim_approval(incident["id"], action_digest, "operator")
    db.finish(incident["id"], {"status": "pending_verification"}, "operator")
    assert db.incident(incident["id"])["status"] == "verifying"
    db.finish_verification(incident["id"], {"status": "success"}, "operator")
    assert db.incident(incident["id"])["status"] == "succeeded"
    assert [event["event"] for event in db.audit_events()][:2] == ["action_verified", "action_outcome"]


def test_provider_key_is_encrypted_and_audit_is_secret_free(tmp_path, monkeypatch):
    monkeypatch.setenv("KEY_ENCRYPTION_KEY", Fernet.generate_key().decode())
    db = ControlStore(f"sqlite:///{tmp_path / 'keys.db'}")
    secret = "test-secret-value"
    encrypted = cipher().encrypt(secret.encode()).decode()
    db.save_key("user-a", "openai", encrypted)
    assert db.key("user-a", "openai") != secret
    assert db.key("user-b", "openai") is None
    assert cipher().decrypt(db.key("user-a", "openai").encode()).decode() == secret
    assert secret not in str(db.audit_events())
    db.delete_key("user-a", "openai")
    assert db.key("user-a", "openai") is None


def test_roles_and_target_allowlist():
    with pytest.raises(HTTPException) as denied:
        require_role("operator")({"id": "viewer", "roles": {"viewer"}})
    assert denied.value.status_code == 403
    action = {"tool": "k8s_restart", "namespace": "other",
              "deployment": "mlops-prediction-deployment"}
    assert not allowed_action(action)
    assert execute_action(action)["status"] == "denied"
    scale = {"tool": "k8s_scale", "namespace": "mlops-app",
             "deployment": "mlops-prediction-deployment", "replicas": 11}
    assert not allowed_action(scale)
    scale["replicas"] = 3
    assert allowed_action(scale)
    assert plan_action({"serving": {"status": "unknown"}}) is None


def test_drift_summary_requires_explicit_metric():
    metric = {"metric_name": "DriftedColumnsCount(drift_share=0.5)",
              "config": {"type": "evidently:metric_v2:DriftedColumnsCount"},
              "value": {"count": 3, "share": 0.75}}
    assert drift_share({"metrics": [metric]}) == 0.75
    assert drift_share({"metrics": [{"metric_name": "OtherMetric", "value": {"share": 0.75}}]}) is None


def test_monitor_reports_insufficient_samples(tmp_path, monkeypatch):
    db_url = f"sqlite:///{tmp_path / 'monitor.db'}"
    controls = ControlStore(db_url)
    predictions = PredictionStore(db_url)

    class Response:
        def __init__(self, payload):
            self.payload = payload

        def raise_for_status(self):
            pass

        def json(self):
            return self.payload

    monkeypatch.setattr("control.monitor.requests.get", lambda url, timeout: Response(
        [] if url.endswith("/api/v2/alerts") else {"model_version": "7"}))
    check_once(controls, predictions)
    assert controls.latest_report("7")["status"] == "insufficient_data"
    assert not any(item["source"] == "drift" for item in controls.list_incidents())


def test_invalid_provider_key_fails_without_leaking_secret(tmp_path, monkeypatch):
    monkeypatch.setenv("KEY_ENCRYPTION_KEY", Fernet.generate_key().decode())
    db = ControlStore(f"sqlite:///{tmp_path / 'invalid-key.db'}")
    request = Request({"type": "http", "app": SimpleNamespace(state=SimpleNamespace(store=db))})
    monkeypatch.setattr("control.main.providers.chat", lambda *_: (_ for _ in ()).throw(ValueError("bad key")))
    with pytest.raises(HTTPException) as error:
        check_provider_key("openai", TestKeyInput(key="invalid-test-secret"), request,
                           {"id": "test-user", "roles": {"viewer"}})
    assert error.value.status_code == 502
    assert "invalid-test-secret" not in str(db.audit_events())
