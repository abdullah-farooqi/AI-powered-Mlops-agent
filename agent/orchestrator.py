import os
import re
import time
import uuid
import json
import logging
import math
from opentelemetry import trace
from typing import Dict, Any, List, Callable

from agent.schemas import ToolExecutionResult, AgentStructuredResponse, TOOL_SCHEMAS
from agent.tools import dvc_tools, mlflow_tools, airflow_tools, kubernetes_tools


# -------------------------------------------------------------
# Structured JSON Logging with Credential Redaction Filter
# -------------------------------------------------------------
class SecretRedactionFilter(logging.Filter):
    REDACT_PATTERNS = [
        (
            re.compile(r'(password|secret|token|api_key|authorization)[\s:=]+["\']?([^"\'\s,]+)["\']?', re.IGNORECASE),
            r'\1="[REDACTED]"',
        ),
        (re.compile(r"Bearer\s+[A-Za-z0-9\-\._~\+\/]+=*", re.IGNORECASE), "Bearer [REDACTED]"),
        (re.compile(r"([?&](?:key|api_key|token)=)[^&\s]+", re.IGNORECASE), r"\1[REDACTED]"),
    ]

    def filter(self, record):
        msg = record.getMessage()
        for pattern, replacement in self.REDACT_PATTERNS:
            msg = pattern.sub(replacement, msg)
        record.msg = msg
        record.args = ()
        return True


logger = logging.getLogger("MLOpsAgent")
logger.setLevel(logging.INFO)
handler = logging.StreamHandler()


class JSONFormatter(logging.Formatter):
    def format(self, record):
        return json.dumps({
            "timestamp": self.formatTime(record),
            "level": record.levelname,
            "logger": record.name,
            "message": record.getMessage(),
        })


formatter = JSONFormatter()
handler.setFormatter(formatter)
handler.addFilter(SecretRedactionFilter())
logger.handlers = [handler]
logger.propagate = False
tracer = trace.get_tracer("mlops.agent.tools")


# -------------------------------------------------------------
# LLM Providers (OpenAI, Anthropic, Gemini, Mock/Fallback)
# -------------------------------------------------------------
class MockLLMProvider:
    """
    Deterministic tool selector for offline CLI runs and tests.
    Maps a limited set of query phrases to known tools.
    """

    def select_tools(self, query: str, conversation_history: List[Dict[str, Any]]) -> List[Dict[str, Any]]:
        q = query.lower()
        tool_calls = []

        # 1. Mandatory Retraining Scenario
        if all(w in q for w in ["best", "model"]) and any(w in q for w in ["retrain", "dataset", "deployment"]):
            return [
                {"name": "mlflow_get_best_run", "args": {"metric_name": "f1_score", "mode": "max"}},
                {"name": "dvc_get_dataset_version", "args": {"dataset_path": "data/raw_data.csv"}},
                {"name": "k8s_list_pods_and_deployments", "args": {"namespace": "mlops-app"}},
                {"name": "airflow_get_dag_run_status", "args": {"dag_id": "ml_training_pipeline"}},
                {"name": "dvc_check_tracked_changes", "args": {}},
            ]

        # 2. Airflow Specific Queries
        if ("fail" in q or "error" in q) and ("task" in q or "tasks" in q or "stage" in q):
            return [{"name": "airflow_get_failed_tasks", "args": {"dag_id": "ml_training_pipeline"}}]

        if "task log" in q or "task logs" in q or "airflow log" in q:
            return [
                {
                    "name": "airflow_get_task_logs",
                    "args": {"dag_id": "ml_training_pipeline", "run_id": "latest", "task_id": "quality_gate"},
                }
            ]

        if "list dag" in q or "list dags" in q or "available dags" in q or "all dags" in q:
            return [{"name": "airflow_list_dags", "args": {}}]

        if "trigger" in q and ("dag" in q or "pipeline" in q):
            return [{"name": "airflow_trigger_dag", "args": {"dag_id": "ml_training_pipeline"}}]

        if "dag status" in q or "pipeline status" in q or "airflow status" in q or "dag run" in q:
            return [{"name": "airflow_get_dag_run_status", "args": {"dag_id": "ml_training_pipeline"}}]

        # 3. DVC Specific Queries
        if "compare" in q and ("dataset" in q or "version" in q or "data" in q):
            v1 = "data-v1" if "data-v1" in q else "HEAD~1"
            v2 = "data-v2" if "data-v2" in q else "HEAD"
            return [{"name": "dvc_compare_versions", "args": {"commit_a": v1, "commit_b": v2}}]

        if "reproduce" in q or "reproduction" in q or "checkout data" in q or "explain reproduction" in q:
            return [{"name": "dvc_explain_reproduction", "args": {"target_version": "data-v1"}}]

        if "tracked data" in q or "list tracked" in q or "dvc files" in q or "dvc list" in q:
            return [{"name": "dvc_list_tracked_data", "args": {}}]

        if "data change" in q or "dvc status" in q or "dataset modified" in q:
            return [{"name": "dvc_check_tracked_changes", "args": {}}]

        if "version" in q and ("dataset" in q or "data" in q or "dvc" in q or "commit" in q):
            return [{"name": "dvc_get_dataset_version", "args": {"dataset_path": "data/raw_data.csv"}}]

        # 4. MLflow Specific Queries
        if "compare" in q and ("run" in q or "runs" in q or "experiment" in q or "rank" in q):
            return [{"name": "mlflow_compare_runs", "args": {"last_n": 5}}]

        if "registered model" in q or "model registry" in q or "registered models" in q:
            return [{"name": "mlflow_get_registered_model_info", "args": {"model_name": "iris_classifier"}}]

        if "run details" in q or "run detail" in q or "experiment details" in q:
            return [{"name": "mlflow_get_run_details", "args": {"run_id": "latest"}}]

        if "list experiment" in q or "list experiments" in q or "recent runs" in q or "list runs" in q:
            return [{"name": "mlflow_list_experiments_and_runs", "args": {"max_results": 5}}]

        if "best run" in q or "best model" in q:
            return [{"name": "mlflow_get_best_run", "args": {"metric_name": "f1_score"}}]

        # 5. Kubernetes Specific Queries
        if "restart" in q and ("deploy" in q or "pod" in q or "cluster" in q or "service" in q):
            return [
                {
                    "name": "k8s_execute_cluster_action",
                    "args": {"action": "restart", "deployment_name": "mlops-prediction-deployment"},
                }
            ]

        if "scale" in q and ("deploy" in q or "replicas" in q or "cluster" in q):
            return [
                {
                    "name": "k8s_execute_cluster_action",
                    "args": {"action": "scale", "deployment_name": "mlops-prediction-deployment", "replicas": 3},
                }
            ]

        if "deployed version" in q or "container version" in q or "image tag" in q:
            return [{"name": "k8s_get_deployed_version", "args": {"namespace": "mlops-app"}}]

        if "pod log" in q or "pod logs" in q or "pod status" in q:
            tool_calls.append(
                {"name": "k8s_get_pod_status_and_logs", "args": {"pod_name": "auto", "namespace": "mlops-app"}}
            )
            if "service" in q or "services" in q:
                tool_calls.append({"name": "k8s_inspect_services", "args": {"namespace": "mlops-app"}})
            return tool_calls

        if "service" in q or "services" in q or "clusterip" in q:
            return [{"name": "k8s_inspect_services", "args": {"namespace": "mlops-app"}}]

        if "event" in q or "events" in q or "warning events" in q:
            return [{"name": "k8s_list_events", "args": {"namespace": "mlops-app"}}]

        if "diagnos" in q or "crashloop" in q or "unhealthy" in q or "oom" in q:
            return [{"name": "k8s_diagnose_unhealthy_pods", "args": {"namespace": "mlops-app"}}]

        if "pod" in q or "deploy" in q or "k8s" in q or "kubernetes" in q or "cluster" in q:
            return [{"name": "k8s_list_pods_and_deployments", "args": {"namespace": "mlops-app"}}]

        # Fallback default: General operational health check
        return [
            {"name": "dvc_check_tracked_changes", "args": {}},
            {"name": "mlflow_get_best_run", "args": {"metric_name": "f1_score"}},
            {"name": "k8s_list_pods_and_deployments", "args": {"namespace": "mlops-app"}},
            {"name": "airflow_get_dag_run_status", "args": {"dag_id": "ml_training_pipeline"}},
        ]


# -------------------------------------------------------------
# Core Agent Orchestrator with Function Calling Loop
# -------------------------------------------------------------
class MLOpsAgentOrchestrator:
    def __init__(self):
        # Dynamic tool dispatch registry for all 22 tools
        self.tool_registry: Dict[str, Callable] = {
            # Task 1: DVC Tools
            "dvc_list_tracked_data": lambda **kw: dvc_tools.dvc_list_tracked_data(**kw),
            "dvc_get_dataset_version": lambda **kw: dvc_tools.dvc_get_dataset_version(**kw),
            "dvc_check_tracked_changes": lambda **kw: dvc_tools.dvc_check_tracked_changes(**kw),
            "dvc_detect_changes": lambda **kw: dvc_tools.dvc_detect_changes(**kw),
            "dvc_compare_versions": lambda **kw: dvc_tools.dvc_compare_versions(**kw),
            "dvc_explain_reproduction": lambda **kw: dvc_tools.dvc_explain_reproduction(**kw),
            # Task 2: MLflow Tools
            "mlflow_list_experiments_and_runs": lambda **kw: mlflow_tools.mlflow_list_experiments_and_runs(**kw),
            "mlflow_get_run_details": lambda **kw: mlflow_tools.mlflow_get_run_details(**kw),
            "mlflow_get_best_run": lambda **kw: mlflow_tools.mlflow_get_best_run(**kw),
            "mlflow_compare_runs": lambda **kw: mlflow_tools.mlflow_compare_runs(**kw),
            "mlflow_get_registered_model_info": lambda **kw: mlflow_tools.mlflow_get_registered_model_info(**kw),
            # Task 3: Airflow Tools
            "airflow_list_dags": lambda **kw: airflow_tools.airflow_list_dags(**kw),
            "airflow_get_dag_run_status": lambda **kw: airflow_tools.airflow_get_dag_run_status(**kw),
            "airflow_trigger_dag": lambda **kw: airflow_tools.airflow_trigger_dag(**kw),
            "airflow_get_failed_tasks": lambda **kw: airflow_tools.airflow_get_failed_tasks(**kw),
            "airflow_get_task_logs": lambda **kw: airflow_tools.airflow_get_task_logs(**kw),
            # Task 4: Kubernetes Tools
            "k8s_list_pods_and_deployments": lambda **kw: kubernetes_tools.k8s_list_pods_and_deployments(**kw),
            "k8s_get_pod_status_and_logs": lambda **kw: kubernetes_tools.k8s_get_pod_status_and_logs(**kw),
            "k8s_inspect_services": lambda **kw: kubernetes_tools.k8s_inspect_services(**kw),
            "k8s_list_events": lambda **kw: kubernetes_tools.k8s_list_events(**kw),
            "k8s_diagnose_unhealthy_pods": lambda **kw: kubernetes_tools.k8s_diagnose_unhealthy_pods(**kw),
            "k8s_get_deployed_version": lambda **kw: kubernetes_tools.k8s_get_deployed_version(**kw),
            "k8s_execute_cluster_action": lambda **kw: kubernetes_tools.k8s_execute_cluster_action(**kw),
        }
        self.mock_llm = MockLLMProvider()

    def execute_tool(self, tool_name: str, args: Dict[str, Any] = None) -> ToolExecutionResult:
        """Execute a tool with structured duration timing, UUID tracking, and safe exception isolation."""
        args = args or {}
        request_id = str(uuid.uuid4())[:8]
        start_time = time.time()

        if tool_name not in self.tool_registry:
            duration = round(time.time() - start_time, 4)
            logger.error(f"req_id={request_id} tool={tool_name} status=error error='Unregistered tool'")
            return ToolExecutionResult(
                tool_name=tool_name,
                status="error",
                error=f"Tool '{tool_name}' is not registered.",
                duration_seconds=duration,
                request_id=request_id,
            )

        try:
            fn = self.tool_registry[tool_name]
            with tracer.start_as_current_span("agent.tool") as span:
                span.set_attribute("tool.name", tool_name)
                result = fn(**args)
                span.set_attribute("tool.status", result.get("status", "success"))
            duration = round(time.time() - start_time, 4)
            status_val = result.get("status", "success")
            err_msg = result.get("error")
            if err_msg:
                for pattern, replacement in SecretRedactionFilter.REDACT_PATTERNS:
                    err_msg = pattern.sub(replacement, str(err_msg))

            logger.info(f"req_id={request_id} tool={tool_name} status={status_val} duration={duration}s")
            return ToolExecutionResult(
                tool_name=tool_name,
                status=status_val,
                data=result if status_val in ["success", "needs_confirmation"] else None,
                error=err_msg,
                duration_seconds=duration,
                request_id=request_id,
            )
        except Exception as e:
            duration = round(time.time() - start_time, 4)
            logger.error("req_id=%s tool=%s status=error exception_type=%s",
                         request_id, tool_name, type(e).__name__)
            return ToolExecutionResult(
                tool_name=tool_name, status="error", error=f"{type(e).__name__} while executing tool",
                duration_seconds=duration, request_id=request_id
            )

    def evaluate_retraining_evidence(
        self,
        mlflow_result: ToolExecutionResult,
        dvc_ver_result: ToolExecutionResult,
        k8s_result: ToolExecutionResult,
        airflow_result: ToolExecutionResult,
        dvc_diff_result: ToolExecutionResult,
    ) -> Dict[str, Any]:
        """
        Evidence-Based Retraining Decision Engine:
        Evaluates factual operational evidence. Retraining is NEVER automatically initiated.
        Retraining is ONLY recommended when factual evidence warrants it:
        - Detected DVC tracked dataset change.
        - Failed Airflow quality gate.
        - Confirmed model metric degradation.
        If evidence is missing, returns an unknown decision.
        """
        offline_services = []
        if mlflow_result.status != "success":
            offline_services.append("MLflow Tracking")
        if k8s_result.status != "success":
            offline_services.append("Kubernetes Cluster")
        if airflow_result.status != "success":
            offline_services.append("Apache Airflow")
        if dvc_diff_result.status != "success":
            offline_services.append("DVC Status")

        if dvc_ver_result.status != "success":
            offline_services.append("DVC Version")
        if offline_services:
            return {
                "decision": "UNKNOWN / INCONCLUSIVE",
                "recommended_action": "Cannot determine retraining necessity due to offline services.",
                "reasoning": (
                    f"Operational tools failed to connect to: {', '.join(offline_services)}. "
                    "Operational claims require authentic tool responses."
                ),
            }

        evidence = (mlflow_result.data, dvc_ver_result.data, k8s_result.data,
                    airflow_result.data, dvc_diff_result.data)
        if any(not item for item in evidence):
            return {"decision": "UNKNOWN / INCONCLUSIVE",
                    "recommended_action": "Collect missing operational evidence.",
                    "reasoning": "One or more services returned no usable evidence."}
        has_dataset_change = dvc_diff_result.data.get("data_has_changed")
        state = airflow_result.data.get("state")
        score = mlflow_result.data.get("best_metric_value")
        pods = k8s_result.data.get("pods")
        if (not isinstance(has_dataset_change, bool) or state in (None, "no_runs_recorded")
                or not isinstance(score, (int, float)) or isinstance(score, bool)
                or not math.isfinite(score) or not 0 <= score <= 1
                or not isinstance(pods, list) or not pods):
            return {"decision": "UNKNOWN / INCONCLUSIVE",
                    "recommended_action": "Collect missing operational evidence.",
                    "reasoning": "Dataset status, pipeline run, model score, or serving pods are unavailable."}

        # Check Airflow pipeline status
        failed_pipeline = False
        if airflow_result.status == "success" and airflow_result.data:
            if state in ["failed", "upstream_failed"]:
                failed_pipeline = True

        # Check model performance metrics from MLflow
        model_degraded = False
        f1_score = score
        if mlflow_result.status == "success" and mlflow_result.data:
            if f1_score is not None and f1_score < 0.75:
                model_degraded = True

        # Check Kubernetes serving health
        k8s_degraded = False
        if k8s_result.status == "success" and k8s_result.data:
            pods = k8s_result.data.get("pods", [])
            ready_count = sum(1 for p in pods if p.get("ready") and p.get("phase") == "Running")
            if len(pods) > 0 and ready_count == 0:
                k8s_degraded = True

        # Retraining Decision Rules
        if has_dataset_change:
            return {
                "decision": "RECOMMEND RETRAINING",
                "recommended_action": "Request human confirmation to trigger training DAG ('ml_training_pipeline').",
                "reasoning": "Tracked DVC dataset changed on disk; inspect and validate it before retraining.",
            }
        elif failed_pipeline:
            return {
                "decision": "RECOMMEND RETRAINING / INVESTIGATION",
                "recommended_action": "Investigate root cause of failed pipeline before retraining.",
                "reasoning": "Airflow DAG run failed in a previous attempt (e.g. quality gate or validation failure).",
            }
        elif model_degraded:
            return {
                "decision": "RECOMMEND RETRAINING",
                "recommended_action": "Trigger retraining DAG with tuned hyperparameters.",
                "reasoning": f"Current best model F1 score ({f1_score:.4f}) is below the operational threshold (0.75).",
            }
        elif k8s_degraded:
            return {
                "decision": "MAINTAIN CURRENT MODEL (REPAIR CLUSTER)",
                "recommended_action": "Inspect Kubernetes container logs and consider rolling restart.",
                "reasoning": "Serving pods are unhealthy; investigate serving before changing model weights.",
            }
        else:
            return {
                "decision": "UNKNOWN / INCONCLUSIVE",
                "recommended_action": "Inspect live drift and labeled quality in the incident application.",
                "reasoning": (
                    "The best recorded model score meets the threshold, the tracked dataset is unchanged, "
                    "and observed serving pods are ready. Live drift and labeled quality are not included "
                    "in this CLI evidence."
                ),
            }

    def _call_llm_tool_loop(self, query: str, confirmed: bool = False) -> List[Dict[str, Any]]:
        """Select bounded tools through LangChain, or use local rules without a key."""
        for provider, variable in (("gemini", "GEMINI_API_KEY"), ("openai", "OPENAI_API_KEY"),
                                   ("anthropic", "ANTHROPIC_API_KEY")):
            key = os.getenv(variable)
            if key:
                try:
                    from control.providers import make_model
                    message = make_model(provider, key).bind_tools(TOOL_SCHEMAS).invoke(query)
                    calls = message.tool_calls
                    if calls:
                        return [{"name": call["name"], "args": call.get("args", {})} for call in calls]
                    raise RuntimeError("Provider returned no tool calls")
                except Exception as exc:
                    logger.warning("%s function calling failed: %s", provider, type(exc).__name__)
                    provider_label = {"openai": "OpenAI", "gemini": "Gemini"}.get(provider, provider)
                    raise RuntimeError(f"{provider_label} provider failed; no tools were run") from None

        return self.mock_llm.select_tools(query, [])

    def process_query(self, query: str, confirmed: bool = False, **kwargs) -> AgentStructuredResponse:
        """
        AI Agent Multi-Tool Reasoning Engine:
        Executes tool-calling loop, correlates multi-system evidence,
        enforces safety confirmation gates, and guarantees evidence-based answers.
        """
        confirmed = confirmed or kwargs.get("user_confirmation", False)
        tool_results: List[ToolExecutionResult] = []
        known_facts: List[str] = []
        uncertainties: List[str] = []
        recommended_actions: List[str] = []
        confirmation_required = None

        # 1. Determine tool calls via LLM function calling loop
        try:
            planned_tools = self._call_llm_tool_loop(query, confirmed=confirmed)
        except RuntimeError as exc:
            return AgentStructuredResponse(
                query=query, known_facts=[], uncertainties=[str(exc)], recommended_actions=[],
                tool_results=[], final_narrative=str(exc), confirmation_required=None,
            )

        # 2. Check for Mandatory Scenario
        q_lower = query.lower()
        is_mandatory_scenario = all(w in q_lower for w in ["best", "model"]) and any(
            w in q_lower for w in ["retrain", "dataset", "deployment"]
        )

        res_mlflow = None
        res_dvc = None
        res_k8s = None
        res_airflow = None
        res_dvc_status = None

        for item in planned_tools:
            tool_name = item["name"]
            tool_args = item.get("args", {})

            # Enforce confirmation parameter pass-through for mutating tools
            if tool_name in ["k8s_execute_cluster_action", "airflow_trigger_dag"]:
                tool_args["confirmed"] = confirmed

            # Execute Tool
            exec_res = self.execute_tool(tool_name, tool_args)
            tool_results.append(exec_res)

            # Check if confirmation is required
            if exec_res.status == "needs_confirmation":
                confirmation_required = {
                    "tool": tool_name,
                    "arguments": tool_args,
                    "prompt": (
                        exec_res.data.get("message")
                        if exec_res.data
                        else "Safety Gate: Action requires human confirmation."
                    ),
                }

            # Map results for mandatory evidence evaluation
            if tool_name == "mlflow_get_best_run":
                res_mlflow = exec_res
            elif tool_name == "dvc_get_dataset_version":
                res_dvc = exec_res
            elif tool_name == "k8s_list_pods_and_deployments":
                res_k8s = exec_res
            elif tool_name == "airflow_get_dag_run_status":
                res_airflow = exec_res
            elif tool_name in {"dvc_check_tracked_changes", "dvc_detect_changes"}:
                res_dvc_status = exec_res

            # Extract facts from tool executions
            if exec_res.status == "success" and exec_res.data:
                data = exec_res.data
                if tool_name == "mlflow_get_best_run":
                    bid = data.get("best_run_id")
                    mval = data.get("best_metric_value")
                    if isinstance(mval, (int, float)) and math.isfinite(mval):
                        known_facts.append(f"Best model candidate from MLflow: Run ID '{bid}' with F1={mval:.4f}.")
                    else:
                        uncertainties.append("MLflow returned no valid model quality score.")
                elif tool_name == "dvc_get_dataset_version":
                    tag = data.get("dvc_version_tag", data.get("git_tag"))
                    hsh = data.get("dvc_md5_hash")
                    known_facts.append(f"DVC dataset version: Tag '{tag}', MD5 '{hsh}'.")
                elif tool_name == "k8s_list_pods_and_deployments":
                    pods = data.get("pods", [])
                    ready = sum(1 for p in pods if p.get("ready") and p.get("phase") == "Running")
                    known_facts.append(f"Kubernetes status: {ready}/{len(pods)} Pods Ready in namespace 'mlops-app'.")
                elif tool_name == "airflow_get_dag_run_status":
                    st = data.get("state", "unknown")
                    known_facts.append(f"Airflow pipeline 'ml_training_pipeline' status: '{st}'.")
                elif tool_name == "airflow_list_dags":
                    known_facts.append(f"Airflow DAGs registered: {data.get('dags_count')} available.")
                elif tool_name == "airflow_get_failed_tasks":
                    fc = data.get("failed_count", 0)
                    failed_list = data.get("failed_tasks", [])
                    known_facts.append(f"Airflow failed task count: {fc}.")
                    if failed_list and ("log" in q_lower or "logs" in q_lower):
                        top = failed_list[0]
                        tid = top.get("task_id")
                        rid = data.get("run_id")
                        t_try = top.get("try_number", 1)
                        log_res = self.execute_tool(
                            "airflow_get_task_logs",
                            {
                                "dag_id": data.get("dag_id", "ml_training_pipeline"),
                                "run_id": rid,
                                "task_id": tid,
                                "try_number": t_try,
                            },
                        )
                        tool_results.append(log_res)
                        if log_res.status == "success" and log_res.data:
                            tail = log_res.data.get("logs_tail", "").strip()
                            known_facts.append(f"Failed task '{tid}' log excerpt: {tail[-250:]}")
                elif tool_name == "dvc_compare_versions":
                    known_facts.append(f"DVC version comparison: {data.get('summary')}")
                elif tool_name == "dvc_explain_reproduction":
                    known_facts.append(f"DVC reproduction command: {data.get('safe_reproduction_command')}")
                elif tool_name == "mlflow_compare_runs":
                    reasoning_text = data.get("recommendation_reasoning") or data.get("defensible_recommendation")
                    known_facts.append(f"MLflow run comparison: {reasoning_text}")
                elif tool_name == "mlflow_get_registered_model_info":
                    known_facts.append(f"MLflow registered model info: {data.get('model_name')}.")
                elif tool_name == "k8s_inspect_services":
                    known_facts.append(f"Kubernetes services: {data.get('services_count')} active.")
                elif tool_name == "k8s_diagnose_unhealthy_pods":
                    known_facts.append(f"Kubernetes diagnosis: {data.get('summary')}")
                elif tool_name == "k8s_get_deployed_version":
                    known_facts.append(f"Deployed version: {data.get('image')} (Version: {data.get('app_version')}).")
                elif tool_name == "k8s_execute_cluster_action":
                    known_facts.append(f"Cluster action executed: {data.get('message')}")
                elif tool_name == "airflow_trigger_dag":
                    known_facts.append(f"Airflow DAG triggered: {data.get('message')}")
            elif exec_res.status == "error":
                uncertainties.append(f"Tool '{tool_name}' failed: {exec_res.error}")

        # 3. Correlation & Retraining Evaluation (Mandatory Scenario)
        if is_mandatory_scenario and all([res_mlflow, res_dvc, res_k8s, res_airflow, res_dvc_status]):
            evidence = self.evaluate_retraining_evidence(
                mlflow_result=res_mlflow,
                dvc_ver_result=res_dvc,
                k8s_result=res_k8s,
                airflow_result=res_airflow,
                dvc_diff_result=res_dvc_status,
            )
            recommended_actions.append(evidence["recommended_action"])
            narrative = (
                f"Multi-Tool Operational Diagnosis:\n"
                f"- Candidate Model: Run ID {res_mlflow.data.get('best_run_id') if res_mlflow.data else 'UNKNOWN'}\n"
                f"- Retraining Decision: {evidence['decision']}\n"
                f"- Decision Reasoning: {evidence['reasoning']}\n"
                f"- Safety Constraint: Retraining is not triggered automatically from this request."
            )
        else:
            # Build general narrative from facts and uncertainties
            if confirmation_required:
                recommended_actions.append(
                    f"Safety Gate: Provide confirmation to execute {confirmation_required['tool']}."
                )
                narrative = f"Action Paused: {confirmation_required['prompt']}"
            elif known_facts:
                narrative = "Operational Evidence Collected:\n" + "\n".join(f"- {f}" for f in known_facts)
                if uncertainties:
                    narrative += "\n\nUncertainties & Warnings:\n" + "\n".join(f"- {u}" for u in uncertainties)
            else:
                narrative = "No actionable evidence found or services unreachable.\n" + "\n".join(
                    f"- {u}" for u in uncertainties
                )

        return AgentStructuredResponse(
            query=query,
            known_facts=known_facts,
            uncertainties=uncertainties,
            recommended_actions=recommended_actions,
            tool_results=tool_results,
            final_narrative=narrative,
            confirmation_required=confirmation_required,
        )
