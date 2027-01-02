"""Bounded, checkpointed incident investigation and approval workflow."""

import json
import os
from contextlib import contextmanager
from typing import TypedDict

from agent.tools.airflow_tools import TRAINING_DAG, airflow_get_dag_run_status, airflow_trigger_dag
from agent.tools.dvc_tools import dvc_dataset_status
from agent.tools.kubernetes_tools import (ALLOWED_NAMESPACE, MIN_REPLICAS, MAX_REPLICAS, k8s_execute_cluster_action,
                                          k8s_list_pods_and_deployments, _get_k8s_clients)
from agent.tools.mlflow_tools import mlflow_get_best_run
from deployment.lifecycle import DEPLOYMENT, MODEL_NAME, _wait_rollout, switch_model
from control.providers import chat, cipher
from control.storage import ControlStore, digest

SERVING_TARGET = {"namespace": ALLOWED_NAMESPACE, "deployment": DEPLOYMENT}
ACTION_TEMPLATES = {
    "airflow_trigger_dag": {"dag_id": TRAINING_DAG},
    "k8s_restart": SERVING_TARGET,
    "k8s_scale": SERVING_TARGET,
    "deploy": {**SERVING_TARGET, "model_name": MODEL_NAME},
    "rollback": {**SERVING_TARGET, "model_name": MODEL_NAME},
}


def model_changes_configured() -> bool:
    return (os.getenv("POD_MLFLOW_TRACKING_URI", "").startswith(("http://", "https://"))
            and os.getenv("K8S_INFERENCE_URL", "").startswith(("http://", "https://")))


class State(TypedDict, total=False):
    incident_id: str
    user_id: str
    provider: str
    evidence: dict
    evidence_digest: str
    diagnosis: str
    proposal: dict | None
    outcome: dict


def collect_evidence() -> dict:
    """Only explicitly selected read-only fields can leave the infrastructure boundary."""
    checks = (
        ("serving", k8s_list_pods_and_deployments, ("pods", "deployments", "namespace")),
        ("pipeline", airflow_get_dag_run_status, ("dag_id", "state", "run_id", "start_date", "end_date")),
        ("tracked_dataset", dvc_dataset_status, ("data_has_changed",)),
        ("training", mlflow_get_best_run, ("best_run_id", "best_metric_value", "target_metric")),
    )
    evidence = {}
    for name, fn, fields in checks:
        try:
            result = fn()
            evidence[name] = ({"status": "ok", **{field: result.get(field) for field in fields}}
                              if result.get("status") == "success" else {"status": "unknown"})
        except Exception:
            evidence[name] = {"status": "unknown"}
    return evidence


def allowed_action(action: dict) -> bool:
    tool = action.get("tool")
    if not isinstance(tool, str) or tool not in ACTION_TEMPLATES:
        return False
    expected = {"tool": tool, **ACTION_TEMPLATES[tool]}
    if tool == "k8s_scale":
        replicas = action.get("replicas")
        if type(replicas) is not int or not MIN_REPLICAS <= replicas <= MAX_REPLICAS:
            return False
        expected["replicas"] = replicas
    if tool in {"deploy", "rollback"}:
        if not model_changes_configured():
            return False
        version = action.get("model_version")
        if not isinstance(version, str) or not version.isascii() or not version.isdecimal() or version.startswith("0"):
            return False
        expected["model_version"] = version
    return action == expected


def plan_action(evidence: dict) -> dict | None:
    serving = evidence.get("serving", {})
    if serving.get("status") == "ok":
        pods = serving.get("pods")
        if pods and any(not pod.get("ready") for pod in pods):
            return {"tool": "k8s_restart", **SERVING_TARGET}
    drift = evidence.get("drift", {})
    if drift.get("status") == "drift_detected":
        return {"tool": "airflow_trigger_dag", "dag_id": TRAINING_DAG}
    return None


def execute_action(action: dict) -> dict:
    if not allowed_action(action):
        return {"status": "denied", "reason": "Action or target is outside the approved scope"}
    if action["tool"] == "airflow_trigger_dag":
        result = airflow_trigger_dag(dag_id=action["dag_id"], confirmed=True)
        return {"status": result.get("status"), "run_id": result.get("run_id")}
    if action["tool"] in {"deploy", "rollback"}:
        try:
            outcome = switch_model(action["tool"],
                                   os.getenv("MLFLOW_TRACKING_URI", "http://mlflow:5000"),
                                   os.environ["POD_MLFLOW_TRACKING_URI"],
                                   os.environ["K8S_INFERENCE_URL"], approved=True,
                                   expected_version=action["model_version"])
            return {"status": "success", **outcome}
        except Exception:
            return {"status": "error", "reason": "Deployment or rollback failed; inspect target"}
    verb = "scale" if action["tool"] == "k8s_scale" else "restart"
    result = k8s_execute_cluster_action(verb, namespace=action["namespace"],
                                        deployment_name=action["deployment"],
                                        replicas=action.get("replicas"), confirmed=True)
    return {"status": result.get("status"), "deployment": result.get("deployment"),
            "restarted_at": result.get("restarted_at"), "replicas": result.get("replicas")}


def verify_action(action: dict, result: dict) -> dict:
    if result.get("status") not in {"success", "pending_verification"}:
        return result
    if action["tool"] in {"deploy", "rollback"}:
        return result  # switch_model has already verified rollout and the served prediction.
    if action["tool"] == "airflow_trigger_dag":
        run_id = result.get("run_id")
        checked = airflow_get_dag_run_status(run_id=run_id) if run_id else {"status": "error"}
        state = checked.get("state") if checked.get("status") == "success" else None
        status = "success" if state == "success" else (
            "error" if state in {"failed", "upstream_failed"} else "pending_verification")
        return {"status": status,
                "run_id": run_id, "observed_state": state or "unknown"}
    try:
        _, apps = _get_k8s_clients()
        deployment = apps.read_namespaced_deployment(
            name=action["deployment"], namespace=action["namespace"], _request_timeout=10)
        if action["tool"] == "k8s_restart":
            annotations = deployment.spec.template.metadata.annotations or {}
            if annotations.get("kubectl.kubernetes.io/restartedAt") != result.get("restarted_at"):
                raise ValueError("Restart annotation does not match approved execution")
        elif deployment.spec.replicas != action["replicas"]:
            raise ValueError("Replica target does not match approved execution")
        import time
        _wait_rollout(apps, deployment.metadata.generation, time.monotonic() + 30)
        ready = True
    except Exception:
        ready = False
    return {"status": "success" if ready else "pending_verification",
            "deployment": action["deployment"], "rollout_ready": ready,
            "restarted_at": result.get("restarted_at"), "replicas": result.get("replicas")}


@contextmanager
def graph_for(store: ControlStore):
    from langgraph.checkpoint.postgres import PostgresSaver
    from langgraph.graph import END, START, StateGraph
    from langgraph.types import interrupt

    def collect(state: State) -> State:
        record = store.incident(state["incident_id"])
        if record["status"] != "open" or digest(record["evidence"]) != state["evidence_digest"]:
            raise ValueError("Incident changed. Review the current evidence before diagnosis.")
        return {"evidence": record["evidence"]}

    def diagnose(state: State) -> State:
        encrypted = store.key(state["user_id"], state["provider"])
        if not encrypted:
            raise ValueError("No saved key for selected provider")
        key = cipher().decrypt(encrypted.encode()).decode()
        prompt = ("Diagnose this MLOps incident using only the following evidence. "
                  "State uncertainty explicitly. Do not request infrastructure mutations.\n"
                  + json.dumps(state["evidence"], sort_keys=True))
        diagnosis = chat(state["provider"], key, prompt)[:4000]
        store.set_diagnosis(state["incident_id"], diagnosis, state["user_id"], state["evidence"], state["provider"])
        return {"diagnosis": diagnosis}

    def propose(state: State) -> State:
        action = plan_action(state["evidence"])
        if action:
            store.propose(state["incident_id"], action, state["user_id"], state["diagnosis"])
        return {"proposal": action}

    def approval(state: State) -> State:
        answer = interrupt({"action": state["proposal"], "digest": digest(state["proposal"])})
        if answer.get("digest") != digest(state["proposal"]):
            raise ValueError("Approval did not match the saved action")
        return {"user_id": answer["actor"]}

    def execute(state: State) -> State:
        return {"outcome": execute_action(state["proposal"])}

    def verify(state: State) -> State:
        outcome = verify_action(state["proposal"], state["outcome"])
        store.finish(state["incident_id"], outcome, state["user_id"])
        return {"outcome": outcome}

    builder = StateGraph(State)
    for name, fn in (("collect", collect), ("diagnose", diagnose), ("propose", propose),
                     ("approval", approval), ("execute", execute), ("verify", verify)):
        builder.add_node(name, fn)
    builder.add_edge(START, "collect")
    builder.add_edge("collect", "diagnose")
    builder.add_edge("diagnose", "propose")
    builder.add_conditional_edges("propose", lambda state: "approval" if state.get("proposal") else END)
    builder.add_edge("approval", "execute")
    builder.add_edge("execute", "verify")
    builder.add_edge("verify", END)

    database_url = os.environ["LANGGRAPH_DATABASE_URL"]
    with PostgresSaver.from_conn_string(database_url) as checkpointer:
        checkpointer.setup()
        yield builder.compile(checkpointer=checkpointer)
