"""PostgreSQL integration checks for isolated external pipeline workspaces."""

import os
import uuid

import pytest
from sqlalchemy import create_engine, text

from api.storage import workspace_engine
from api.storage import PredictionStore
from control.connections import PipelineRegistry
from control.main import connected_action
from control.monitor import check_connected_once
from control.storage import ControlStore, digest
from training.contract import ConnectedPipeline


@pytest.mark.skipif(not os.getenv("TEST_DATABASE_URL"), reason="PostgreSQL integration URL is required")
def test_connected_pipeline_ingestion_isolation_and_single_claim():
    url = os.environ["TEST_DATABASE_URL"]
    first = "external-" + uuid.uuid4().hex[:10]
    second = "external-" + uuid.uuid4().hex[:10]
    profile = ConnectedPipeline.model_validate({
        "id": first, "name": "External quality", "task": "custom",
        "rule": {"metric": "loss", "operator": "gt", "threshold": 0.5},
        "allow_rerun": True,
    })
    registry = PipelineRegistry(url)
    token = registry.register(profile)
    assert registry.authenticate(first, token) == profile
    assert registry.authenticate(first, "wrong") is None
    db = ControlStore(url, first)
    other = ControlStore(url, second)

    assert db.add_pipeline_event("event-1", "run-1", "success", {"loss": 0.8}, None, True)
    assert not db.add_pipeline_event("event-1", "run-1", "success", {"loss": 0.8}, None, True)
    with pytest.raises(ValueError, match="different values"):
        db.add_pipeline_event("event-1", "run-1", "success", {"loss": 0.2}, None, False)
    incident = db.list_incidents()[0]
    assert incident["evidence"]["run"]["run_id"] == "run-1"
    assert other.list_incidents() == []

    db.set_diagnosis(incident["id"], "Review run", "operator", incident["evidence"], "test")
    action = {"tool": "connected_rerun", "pipeline_id": first, "source_run_id": "run-1"}
    assert connected_action(profile, incident, action)
    assert not connected_action(profile, incident, {**action, "pipeline_id": second})
    action_digest = db.propose(incident["id"], action, "operator", "Review run")
    assert action_digest == digest(action)
    db.approve_rerun(incident["id"], action_digest, "operator", "run-1")
    with pytest.raises(ValueError, match="already approved"):
        db.approve_rerun(incident["id"], action_digest, "operator", "run-1")
    assert db.claim_rerun() == {"incident_id": incident["id"], "source_run_id": "run-1"}
    assert db.claim_rerun() is None
    with pytest.raises(ValueError, match="No terminal run event"):
        db.complete_rerun(incident["id"], "run-2")
    assert db.add_pipeline_event("event-2", "run-2", "success", {"loss": 0.2}, "run-1", False)
    outcome = db.complete_rerun(incident["id"], "run-2")
    assert outcome["status"] == "success"
    assert db.incident(incident["id"])["status"] == "succeeded"


@pytest.mark.skipif(not os.getenv("TEST_DATABASE_URL"), reason="PostgreSQL integration URL is required")
def test_integer_prediction_columns_migrate_without_losing_rows():
    url = os.environ["TEST_DATABASE_URL"]
    pipeline_id = "migration-" + uuid.uuid4().hex[:10]
    schema = "p_" + pipeline_id
    engine = create_engine(url)
    with engine.begin() as conn:
        conn.execute(text(f'CREATE SCHEMA "{schema}"'))
        conn.execute(text(f'CREATE TABLE "{schema}".predictions ('
                          'id varchar(36) PRIMARY KEY, model_version varchar(80) NOT NULL, '
                          'outcome integer NOT NULL, created_at timestamptz NOT NULL, '
                          'features json, label integer, labeled_at timestamptz)'))
        conn.execute(text(f'INSERT INTO "{schema}".predictions '
                          "(id, model_version, outcome, created_at, label) "
                          "VALUES ('old-prediction', '1', 2, now(), 1)"))
    migrated = workspace_engine(url, pipeline_id)
    with migrated.begin() as conn:
        conn.execute(text(f'UPDATE "{schema}".predictions SET label = 1.25 WHERE id = \'old-prediction\''))
        row = conn.execute(text(f'SELECT outcome, label FROM "{schema}".predictions '
                                "WHERE id = 'old-prediction'")).first()
        assert row == (2.0, 1.25)


@pytest.mark.skipif(not os.getenv("TEST_DATABASE_URL"), reason="PostgreSQL integration URL is required")
def test_connected_reference_and_categorical_drift(tmp_path, monkeypatch):
    url = os.environ["TEST_DATABASE_URL"]
    pipeline_id = "drift-" + uuid.uuid4().hex[:10]
    profile = ConnectedPipeline.model_validate({
        "id": pipeline_id, "name": "External regression", "task": "regression",
        "features": [{"name": "offset"}, {"name": "channel", "kind": "category"}],
    })
    registry = PipelineRegistry(url)
    registry.register(profile)
    db = ControlStore(url, pipeline_id)
    predictions = PredictionStore(url, pipeline_id)
    run_id = "run-" + uuid.uuid4().hex[:8]
    assert db.add_pipeline_event("event-" + uuid.uuid4().hex, run_id, "success", {}, None, False)
    assert db.add_reference(run_id, [[index - 30, "web" if index % 2 else "store"] for index in range(30)])
    assert not db.add_reference(run_id, [[index - 30, "web" if index % 2 else "store"] for index in range(30)])
    with pytest.raises(ValueError, match="different data"):
        db.add_reference(run_id, [[index, "web"] for index in range(30)])
    monkeypatch.setenv("FEATURE_SAMPLE_RATE", "1")
    monkeypatch.setenv("DRIFT_MIN_SAMPLES", "20")
    monkeypatch.setenv("REPORT_DIR", str(tmp_path))
    for index in range(30):
        predictions.record(str(uuid.uuid4()), run_id, index + 0.25, [index + 100, "store"])
    check_connected_once(url, registry)
    report = db.latest_report(run_id)
    assert report["status"] in {"measured", "drift_detected"}
    assert report["summary"]["column_count"] == 2
    categories = [row for row in report["summary"]["features"] if row["feature"] == "channel"]
    assert categories and categories[0]["current_mean"] is None
