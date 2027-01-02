# Current architecture

The current application has two integration paths. A native pipeline is configured from an operator-owned CSV and profile; Airflow trains it, MLflow stores the candidate, and a version-pinned FastAPI service serves it. The agent coordinates the configured DVC, MLflow, Airflow, and Kubernetes targets through scoped tools. A connected pipeline keeps its own trainer and orchestrator. Its worker publishes run events, predictions, and reference samples through a token restricted to that pipeline, and can claim only an approved rerun request.

Keycloak roles guard the control API. The control service records evidence, optional provider-assisted diagnosis, an exact action proposal, one-use approval, execution state, and verification in PostgreSQL. Native deployment checks the MLflow run's pipeline tag, patches the configured Kubernetes deployment, and verifies the live API before changing the champion alias. Connected reruns require a linked terminal run event before completion. Each pipeline has a separate PostgreSQL schema for predictions, incidents, reports, and audit entries. The monitor measures drift against the reference for the served version or connected run and records unknown when the evidence is insufficient.

See [README.md](README.md) for configuration and current verification commands. The assignment report below records the original Iris demonstration and contains historical examples and identifiers; it does not describe the current deployment defaults.

# MLOps AI Agent — System Architecture & Technical Report
**Course:** MLOps & Production AI Engineering | Fall 2026  
**Assignment:** Assignment No. 3 — Building a Production-Ready MLOps AI Agent  
**Student:** Abdullah Ahmad (i23-3006)  

---

## 1. Executive Summary & System Architecture

The **MLOps assistant** supports operational investigations for the included Iris system across four foundational layers:
1. **Dataset Management & Provenance Layer (DVC & Git)**: Guarantees reproducible dataset versioning, MD5 checksum integrity, and historical provenance tracking linked to Git commits and version tags (`data-v1`, `data-v2`).
2. **Experiment Intelligence Layer (MLflow)**: Queries the MLflow Tracking Server and Model Registry via the official Python `MlflowClient` API to evaluate metrics, compare hyperparameter runs, and recommend production candidates.
3. **Pipeline Orchestration Layer (Apache Airflow)**: Manages a modern multi-stage training pipeline (validation $\rightarrow$ preprocessing $\rightarrow$ training $\rightarrow$ evaluation $\rightarrow$ quality gate $\rightarrow$ promotion) with retry logic, XCom metric passing, and promotion blocking.
4. **Cloud-Native Serving & Infrastructure Layer (Kubernetes)**: Observes containerized FastAPI inference microservices in the `mlops-app` namespace, checks liveness/readiness probes, inspects warning events, and executes authorized cluster actions (restart, scale).

```mermaid
flowchart TD
    User([User Request / CLI]) --> Orchestrator[MLOps Agent Orchestrator]

    subgraph LLM_Reasoning [LLM Tool Calling & Function Execution Loop]
        Orchestrator --> FunctionLoop{Tool Calling Loop: OpenAI / Gemini / Anthropic / Built-in}
        FunctionLoop -->|Selects Tools| ToolRouter[Dynamic Tool Dispatch Registry]
    end

    subgraph Security_Gate [Security & Safety Enforcement]
        ToolRouter --> AuthCheck{Authorized Namespace & Action?}
        AuthCheck -->|Approved & Confirmed| ExecLayer[Execution Engine]
        AuthCheck -->|Mutating Action Unconfirmed| ConfirmGate[Human-in-the-Loop Confirmation Gate]
        ConfirmGate -->|User Confirms [yes]| ExecLayer
        ConfirmGate -->|User Rejects [no]| Abort[Abort Mutation Safely]
    end

    subgraph Tools_Layer [Structured Tools Layer]
        ExecLayer --> DVC_Tools[DVC & Git Tools]
        ExecLayer --> MLflow_Tools[MLflow Tracking Tools]
        ExecLayer --> Airflow_Tools[Airflow REST API Tools]
        ExecLayer --> K8s_Tools[Kubernetes Operations Tools]
    end

    subgraph Infrastructure [Target Operational Systems]
        DVC_Tools --> DVC_Store[(DVC Remote Storage & .dvc Pointers)]
        MLflow_Tools --> MLflow_Server[(MLflow Server & Model Registry)]
        Airflow_Tools --> Airflow_Cluster[(Airflow Scheduler & Workers)]
        K8s_Tools --> K8s_Cluster[(Kubernetes Cluster: Namespace mlops-app)]
    end

    subgraph Synthesis [Evidence-Based Correlation]
        ExecLayer --> Collector[Evidence Aggregator]
        Collector --> Facts[Known Facts - Empirical Proof]
        Collector --> Warnings[Uncertainties & Offline Service Alerts]
        Collector --> RetrainingRules[Deterministic Retraining Evaluator]
        RetrainingRules --> Output[Structured JSON / CLI Presentation]
    end
```

---

## 2. Tool Definitions, Permissions & Security Whitelists

Every tool operates under the **Principle of Least Privilege**:

| Module | Callable Tool Name | Method / Implementation | Security & Permission Scope |
|---|---|---|---|
| **DVC** | `dvc_list_tracked_data` | Directory AST inspection | **Read-Only**: Scans repository for `.dvc` files and `dvc.yaml`. |
| **DVC** | `dvc_get_dataset_version` | Git log / MLflow tag reader | **Read-Only**: Retrieves authentic Git commit and recorded DVC MD5. |
| **DVC** | `dvc_check_tracked_changes` | Subprocess `dvc status` | **Read-Only**: Detects modified tracked data. Strict argument whitelist (`shlex`). |
| **DVC** | `dvc_compare_versions` | `git show <ref>:<file>.dvc` | **Read-Only**: Compares MD5 checksums across two Git refs/tags. |
| **DVC** | `dvc_explain_reproduction` | Guidance generator | **Read-Only**: Outputs exact checkout syntax (`git checkout <tag> && dvc checkout`). |
| **MLflow** | `mlflow_list_experiments_and_runs` | `MlflowClient.search_runs` | **Read-Only**: Queries active runs and parameters. |
| **MLflow** | `mlflow_get_run_details` | `MlflowClient.get_run` | **Read-Only**: Pulls metrics, artifacts, and tags (`dvc_data_hash`). |
| **MLflow** | `mlflow_get_best_run` | `MlflowClient` search & sort | **Read-Only**: Filters `FINISHED` runs, enforces secondary accuracy gates. |
| **MLflow** | `mlflow_compare_runs` | `MlflowClient` multi-run scan | **Read-Only**: Ranks last $N$ runs and generates defensible recommendation. |
| **MLflow** | `mlflow_get_registered_model_info` | `MlflowClient.search_model_versions` | **Read-Only**: Inspects registered versions and aliases. |
| **Airflow**| `airflow_list_dags` | Airflow REST API (`GET /dags`) | **Read-Only**: Lists active/paused workflows. |
| **Airflow**| `airflow_get_dag_run_status` | Airflow REST API (`GET /dagRuns`) | **Read-Only**: Inspects latest run state, logical date, and timestamps. |
| **Airflow**| `airflow_trigger_dag` | Airflow REST API (`POST /dagRuns`) | **Mutating**: Whitelist restricted (`ml_training_pipeline`). Requires `confirmed=True`. |
| **Airflow**| `airflow_get_failed_tasks` | Airflow REST API (`GET /taskInstances`) | **Read-Only**: Isolates failed stages with retry try counts. |
| **Airflow**| `airflow_get_task_logs` | Airflow REST API (`GET /logs`) | **Read-Only**: Extracts stdout/stderr logs of failed tasks. |
| **Kubernetes** | `k8s_list_pods_and_deployments` | `CoreV1Api` & `AppsV1Api` | **Read-Only**: Restricted to namespace `mlops-app`. |
| **Kubernetes** | `k8s_get_pod_status_and_logs` | `CoreV1Api.read_namespaced_pod_log` | **Read-Only**: Reads container logs (tail lines 50). |
| **Kubernetes** | `k8s_inspect_services` | `CoreV1Api.list_namespaced_service` | **Read-Only**: Lists ClusterIP and port mappings in `mlops-app`. |
| **Kubernetes** | `k8s_list_events` | `CoreV1Api.list_namespaced_event` | **Read-Only**: Filters cluster Warning events (`Unhealthy`, `CrashLoopBackOff`). |
| **Kubernetes** | `k8s_diagnose_unhealthy_pods` | `CoreV1Api` container statuses | **Read-Only**: Inspects exit codes, `OOMKilled`, and failed readiness probes. |
| **Kubernetes** | `k8s_get_deployed_version` | `AppsV1Api` deployment reader | **Read-Only**: Inspects container image tag and ConfigMap `APP_VERSION`. |
| **Kubernetes** | `k8s_execute_cluster_action` | `AppsV1Api.patch_namespaced_deployment` | **Mutating**: Restricted to namespace `mlops-app` and actions `restart`/`scale`. Requires `confirmed=True`. |

---

## 3. Five Tested Agent Conversations with Actual Tool Evidence

### Conversation 1: Dataset Provenance Inspection (Task 1)
**User Request:**
> *"Which dataset version was used for experiment 10997836?"*

**Agent Execution Plan:**
1. Calls `dvc_get_dataset_version(dataset_path="data/raw_data.csv", run_id="10997836213041928bd6ed71dfc042cd")`
2. Reads authentic MLflow run tags `dvc_data_version`, `dvc_data_hash`, `actual_data_hash`, and `git_commit`.

**Tool Output:**
```json
{
  "status": "success",
  "provenance_source": "MLflow Run ID '10997836213041928bd6ed71dfc042cd'",
  "dataset_path": "data/raw_data.csv",
  "dvc_version_tag": "data-v2",
  "dvc_md5_hash": "4224576f0267bf88902f87f0f6200967",
  "actual_data_hash": "4224576f0267bf88902f87f0f6200967",
  "git_commit": "dee9dc2b4ea9b8413801254220e3d1d4a46e04a7",
  "dataset_rows": "150"
}
```

**Agent Response:**
> **Known Facts:**
> - Experiment `10997836` was trained using dataset version `data-v2` (150 rows).
> - Tracked DVC MD5 Checksum: `4224576f0267bf88902f87f0f6200967`.
> - Checksum match: Actual CSV checksum on disk matches DVC recorded hash (`4224576f0267bf88902f87f0f6200967`).
> - Associated Git Commit: `dee9dc2b4ea9b8413801254220e3d1d4a46e04a7`.
>
> **Recommended Action:**
> To reproduce this exact dataset locally, execute:  
> `git checkout data-v2 && dvc checkout`

---

### Conversation 2: Experiment Intelligence & Candidate Selection (Task 2)
**User Request:**
> *"Compare the last five training runs and recommend the best candidate based on F1 score."*

**Agent Execution Plan:**
1. Calls `mlflow_compare_runs(last_n=5)`
2. Pulls metrics: F1 score, Accuracy, Precision, Recall, and recorded DVC dataset hashes.
3. Ranks candidates and evaluates against secondary criteria.

**Tool Output:**
```json
{
  "status": "success",
  "compared_count": 5,
  "recommended_candidate": "10997836213041928bd6ed71dfc042cd",
  "recommendation_reasoning": "Recommended run '10997836' achieves highest balanced performance (F1: 1.0000, Accuracy: 1.0000) with verified DVC dataset hash '4224576f'."
}
```

**Agent Response:**
> **Synthesis:**  
> Recommended candidate run `10997836` achieved the highest balanced test performance (F1: `1.0000`, Accuracy: `1.0000`). Run status is `FINISHED`, and model artifact is registered in the Model Registry as `iris_classifier`.  
> *Safety Notice*: Top F1 alone does not guarantee production readiness; verify live Kubernetes probes and data drift before promoting to active traffic.

---

### Conversation 3: Airflow Workflow Execution & Human Confirmation (Task 3)
**User Request:**
> *"Trigger the model training pipeline."*

**Agent Execution Plan:**
1. Calls `airflow_trigger_dag(dag_id="ml_training_pipeline", confirmed=False)`
2. Detects mutation; intercepts execution with `needs_confirmation`.
3. Prompts user: `[CONFIRMATION GATE] Authorize action 'airflow_trigger_dag'? (yes/no): `
4. Upon user confirmation (`yes`), re-invokes with `confirmed=True`.

**Tool Output:**
```json
{
  "status": "success",
  "dag_id": "ml_training_pipeline",
  "run_id": "manual__2026-11-15T12:43:00",
  "state": "queued",
  "message": "Authorized DAG 'ml_training_pipeline' triggered successfully."
}
```

**Agent Response:**
> **Known Facts:**  
> Pipeline run `manual__2026-11-15T12:43:00` has been queued on the Airflow scheduler.  
> **Recommended Action:**  
> Monitor progression through the 6 stages: `data_validation` $\rightarrow$ `data_preprocessing` $\rightarrow$ `model_training` $\rightarrow$ `model_evaluation` $\rightarrow$ `quality_gate` $\rightarrow$ `model_promotion`.

---

### Conversation 4: Kubernetes Operations & Cluster Restart (Task 4)
**User Request:**
> *"Restart the prediction deployment."*

**Agent Execution Plan:**
1. Calls `k8s_execute_cluster_action(action="restart", namespace="mlops-app", confirmed=False)`
2. Safety gate triggers `needs_confirmation`.
3. Interactively confirms authorization from user.
4. Calls `AppsV1Api.patch_namespaced_deployment` setting `kubectl.kubernetes.io/restartedAt`.

**Tool Output:**
```json
{
  "status": "success",
  "action": "restart",
  "deployment": "mlops-prediction-deployment",
  "restarted_at": "2026-11-15T12:45:00+00:00",
  "message": "Successfully initiated rolling restart for deployment 'mlops-prediction-deployment'."
}
```

**Agent Response:**
> **Known Facts:**  
> Rolling rollout initiated on `mlops-prediction-deployment` in namespace `mlops-app`.  
> Replicas will be sequentially replaced as readiness probes pass on new containers.

---

### Conversation 5: Mandatory Integration Scenario (Multi-Tool Correlation)
**User Request:**
> *"Find the best recent model, identify the dataset version used to train it, check the deployment status, and explain whether retraining is necessary."*

**Agent Execution Sequence:**
1. `mlflow_get_best_run` $\rightarrow$ finds Run ID `10997836` (F1 = `1.0000`, Status = `FINISHED`).
2. `dvc_get_dataset_version` $\rightarrow$ extracts DVC MD5 `4224576f` and Git commit `dee9dc2b`.
3. `k8s_list_pods_and_deployments` $\rightarrow$ inspects namespace `mlops-app` (2/2 Pods Ready and Running).
4. `airflow_get_dag_run_status` $\rightarrow$ inspects latest pipeline state (`success`).
5. `dvc_check_tracked_changes` $\rightarrow$ checks whether tracked local data changed relative to the DVC index; this is not live drift.
6. `evaluate_retraining_evidence` $\rightarrow$ evaluates empirical criteria:
   - Has the tracked dataset changed? No.
   - Did quality gate fail? No.
   - Is candidate F1 degraded? No ($1.0000 \ge 0.75$).
   - Are live pods healthy? Yes.

**Agent Response:**
> **Evaluation Summary:**
> - **Candidate Model:** Run ID `10997836` (F1: `1.0000`, Accuracy: `1.0000`)
> - **Dataset Provenance:** DVC Version `data-v2` (MD5: `4224576f0267bf88902f87f0f6200967`, 150 rows)
> - **Deployment Health:** 2/2 Pods Running and Ready in namespace `mlops-app`
> - **Retraining Decision:** **UNKNOWN / INCONCLUSIVE**
> - **Reasoning:** Dataset is unchanged in DVC, the best recorded model run meets the F1 threshold, and serving pods are ready. This CLI check has no live drift or labeled quality evidence.
> - **Safety Enforcement:** Retraining is not triggered automatically from this request.

---

## 4. Two Injected Failure Investigations

### Injected Failure 1: Kubernetes Pod CrashLoopBackOff & Failed Probes
- **Reproduction Scripts:** `kubernetes/failure_pod_crash.yaml` and `scripts/failures/inject_k8s_crashloop.sh`.
- **Root Cause Injected:** In `kubernetes/failure_pod_crash.yaml`, the container command was altered to `["python", "-c", "import sys; print('FATAL: Missing dependency / broken model artifact'); sys.exit(1)"]`.
- **Observed Symptom:** Container exits with return code 1 immediately upon launch, entering `CrashLoopBackOff`.
- **Agent Diagnosis Walkthrough:**
  1. User asks: *"Diagnose any unhealthy pods or crash loop issues in the cluster."*
  2. Agent invokes `k8s_diagnose_unhealthy_pods(namespace="mlops-app")`.
  3. Tool extracts:
     - Container state: `waiting.reason = "CrashLoopBackOff"`
     - Restart count: `4`
     - Last termination state: `reason="Error", exit_code=1`
  4. Agent queries `k8s_list_events(namespace="mlops-app")` and uncovers:
     - Warning event: `Back-off restarting failed container api-container in pod mlops-prediction-deployment-...`
     - Warning event: `Liveness probe failed: connection refused`
- **Resolution Script:** `scripts/failures/fix_k8s_crashloop.sh`:
  - Re-applies healthy deployment manifest: `kubectl apply -f kubernetes/deployment.yaml`.
  - Re-queried agent: Confirmed healthy status (`2/2 Pods Ready and Running`).

---

### Injected Failure 2: Airflow Data Quality Gate Rejection & Promotion Blocking
- **Reproduction Scripts:** `scripts/failures/inject_airflow_quality_gate_failure.py` and `scripts/failures/fix_airflow_quality_gate.py`.
- **Root Cause Injected:** Injected noisy labels into dataset training split, resulting in degraded evaluation metric F1 = `0.33` (below the required `0.75` threshold).
- **Observed Symptom:** Training workflow stopped before assigning the registered version to the `candidate` alias.
- **Agent Diagnosis Walkthrough:**
  1. User asks: *"Show me the failed Airflow tasks and their logs"*
  2. Agent calls `airflow_get_failed_tasks(dag_id="ml_training_pipeline")` $\rightarrow$ pinpoints failed task ID: `quality_gate`.
  3. Agent calls `airflow_get_task_logs(task_id="quality_gate")` $\rightarrow$ reveals exact error log:  
     `ValueError: Quality Gate Failed! Model F1 score (0.3333) is below minimum threshold (0.7500). Downstream model promotion is strictly blocked.`
  4. Crucial Safety Behavior: Downstream task `model_promotion` was never executed. The registered version was not selected as a candidate or deployed.
- **Resolution Script:** `scripts/failures/fix_airflow_quality_gate.py`:
  - Retrains model with authentic dataset and tuned hyperparameters ($n=50, d=4$) restoring F1 = `1.0000`.
  - Re-ran pipeline: All 6 stages (`data_validation` through `model_promotion`) passed green.

---

## 5. Known Limitations & Proposed Improvements

1. **Local vs Cloud Multi-Tenancy**:
   - *Current State*: Configured for local development clusters (Minikube / Kind) and local DVC remote storage.
   - *Proposed Improvement*: Transition DVC storage to AWS S3 / Google Cloud Storage with IAM role-based access tokens (OIDC).
2. **Dynamic Semantic Routing vs Multi-Agent Swarm**:
   - *Current State*: Centralized Orchestrator handling structured routing, function calling, and confirmation gates.
   - *Proposed Improvement*: Introduce specialized subagents (e.g. `KubernetesDiagnosticAgent`, `MLflowIntelligenceAgent`) running as an autonomous agent swarm.
3. **Automated Canary Rollout**:
   - *Current State*: Rolling restart and scaling via Kubernetes Deployment API.
   - *Proposed Improvement*: Integrate Argo Rollouts or Istio Service Mesh for traffic-splitting canary deployments based on real-time inference error rates.
