# AI-powered MLOps Agent

A self-hosted Iris MLOps incident assistant integrating DVC, MLflow, Apache Airflow, and Kubernetes.

---

## 📌 Overview

This repository implements an intelligent MLOps AI Agent that integrates four foundational pillars of modern machine learning operations:
1. **DVC (Data Version Control)**: Dataset versioning, lineage tracking, and Git-backed commit provenance.
2. **MLflow**: Experiment tracking, candidate model ranking, parameter/metric logging, and model registry governance.
3. **Apache Airflow**: Directed Acyclic Graph (DAG) pipeline orchestration with multi-stage evaluation and automated quality gates.
4. **Kubernetes**: Containerized FastAPI prediction service deployment (`mlops-app` namespace), health/readiness probe diagnostics, crash loop analysis, and human-in-the-loop safe cluster mutation.

---

## 📂 Project Structure

```
assignment-03-mlops-agent/
├── .github/workflows/ci.yml # GitHub Actions automated CI workflow (lint + test)
├── .env.example            # Environment variable configuration template
├── .flake8                 # Flake8 linting rules (max-line-length = 120)
├── agent/                  # AI Agent core & structured tools
│   ├── tools/
│   │   ├── airflow_tools.py    # Airflow REST API integration & DAG execution
│   │   ├── dvc_tools.py        # DVC dataset versioning & provenance tools
│   │   ├── kubernetes_tools.py # K8s diagnostics, pod logs, events & mutations
│   │   └── mlflow_tools.py     # MLflow run comparisons, best run & registry tools
│   ├── main.py             # Interactive Rich CLI interface
│   ├── orchestrator.py     # Multi-tool reasoning & evidence correlation engine
│   └── schemas.py          # Pydantic schemas and LLM function-calling declarations
├── api/                    # Production FastAPI serving service
│   ├── main.py             # REST API endpoints (/health, /ready, /predict)
│   ├── requirements.txt     # Runtime-only dependencies for the API image
│   └── test_api.py         # Test client for FastAPI service
├── deployment/             # Approved model deployment and rollback command
├── dags/
│   └── training_pipeline.py# Airflow 2.10 DAG with quality gate
├── data/
│   ├── raw_data.csv        # Iris dataset (150 samples)
│   └── raw_data.csv.dvc    # DVC tracking descriptor
├── docker-compose.yaml     # Spin up MLflow tracking server and Airflow webserver
├── Dockerfile              # Multi-stage production container build for API
├── kubernetes/             # Kubernetes manifests
│   ├── namespace.yaml      # Dedicated 'mlops-app' namespace
│   ├── configmap.yaml      # Application environment configuration
│   ├── deployment.yaml     # 2-replica deployment with liveness & readiness probes
│   └── service.yaml        # ClusterIP service routing port 80 -> 8000
├── screenshots/            # Demonstration screenshots checklist and defense evidence
├── scripts/ci/             # Repeatable service integration check for CI
├── tests/                  # Automated unit, safety, and lifecycle tests
│   ├── test_agent_orchestrator.py
│   ├── test_airflow_tools.py
│   ├── test_dvc_tools.py
│   ├── test_kubernetes_tools.py
│   ├── test_mlflow_tools.py
│   └── test_safety_and_failures.py
├── training/
│   └── train.py            # Iris classifier training script with MLflow logging
├── architecture.md         # Comprehensive technical architecture & report
└── requirements.txt        # Pinned production and development dependencies
```

---

## ⚙️ Prerequisites & Setup

### 1. Python Environment Setup
Create and activate a Python 3.10+ virtual environment:
```bash
python3 -m venv venv
source venv/bin/activate
pip install --upgrade pip
pip install -r requirements.txt
```

### 2. Environment Configuration
Copy the template configuration file:
```bash
cp .env.example .env
```
Default parameters in `.env.example`:
- `MLFLOW_TRACKING_URI=http://127.0.0.1:5060`
- `AIRFLOW_BASE_URL=http://127.0.0.1:8080`
- `AIRFLOW_USERNAME=admin`
- `AIRFLOW_PASSWORD=admin`
- `K8S_NAMESPACE=mlops-app`

---

## 🚀 Service Orchestration

### Option A: Spin Up Infrastructure via Docker Compose
To launch MLflow and Apache Airflow simultaneously:
```bash
docker compose up -d
```
- **MLflow Tracking UI**: [http://127.0.0.1:5060](http://127.0.0.1:5060)
- **Airflow Webserver**: [http://127.0.0.1:8080](http://127.0.0.1:8080)

### Option B: Standalone MLflow Server
```bash
mlflow server --backend-store-uri sqlite:///mlflow.db --default-artifact-root ./mlruns --host 127.0.0.1 --port 5000
```

---

## 📊 Data Management & Model Training

### 1. DVC Data Tracking
Track data changes with DVC:
```bash
dvc add data/raw_data.csv
git add data/raw_data.csv.dvc .gitignore
git commit -m "chore(data): track updated raw dataset with DVC"
```

### 2. Model Training with MLflow & DVC Lineage
Run the Iris classification training script:
```bash
python training/train.py --n-estimators 150 --max-depth 4 --register
```
This logs:
- Hyperparameters (`n_estimators`, `max_depth`, `criterion`)
- Metrics (`accuracy`, `f1_score`, `precision`, `recall`)
- Provenance tags: `dataset_version_md5` and `git_commit`
- Artifacts: serialized model registered under `iris_classifier`

Registered training fails if MLflow is unavailable. The Airflow quality gate promotes the
registered version from that run to the `candidate` alias; it does not deploy it.

---

## 🚢 Kubernetes Deployment

### 1. Build Prediction API Container Image
```bash
docker build -t mlops-prediction-api:1.0.0 .
```

### 2. Deploy to Minikube / Local Cluster
Ensure your Kubernetes cluster is running (`minikube status` or `kubectl cluster-info`):
```bash
kubectl apply -f kubernetes/namespace.yaml
kubectl apply -f kubernetes/configmap.yaml
kubectl apply -f kubernetes/deployment.yaml
kubectl apply -f kubernetes/service.yaml
```

The API loads its pinned `MODEL_VERSION` from MLflow at startup. Its readiness probe
returns 503 until that exact version loads. Configure an MLflow tracking URL reachable
from the Kubernetes pods before deployment. The URL in `kubernetes/deployment.yaml`
is an example service name and requires a reachable MLflow service in that namespace.

For a local HTTP check without Kubernetes, start the Compose API with the candidate
version shown by the Airflow promotion task:

```bash
MODEL_VERSION=3 docker compose up -d --build api
curl -f http://localhost:8001/ready
curl -f http://localhost:8001/version
curl -f http://localhost:8001/predict -H 'Content-Type: application/json' \
  -d '{"features":[5.1,3.5,1.4,0.2]}'
```

### Team incident application

Copy `.env.example` to `.env`, set unique values for the required passwords and
`KEY_ENCRYPTION_KEY`, then start the stack with `docker compose up -d --build`.
The UI is at `http://localhost:5173`, Keycloak at `http://localhost:8081`, the
control API at `http://localhost:8002`, and Grafana at `http://localhost:3000`.
These Compose ports bind to localhost. Put TLS and access control in front of
them before exposing the service to a team network.

The administrator creates named users in the `mlops` Keycloak realm and grants
`viewer`, `operator`, or `admin`. A viewer can inspect incidents and save their
own OpenAI, Gemini, or Anthropic key. An operator can submit delayed labels and
approve an exact proposed action. The imported Keycloak client uses PKCE and
the control API validates the token issuer, audience, signature, and role.

Prometheus scrapes `/metrics`; Alertmanager groups rules, and the monitor polls
active alerts into incidents. The monitor compares sampled inputs with the
reference artifact logged by the matching MLflow training run. It stores
Evidently report summaries in PostgreSQL and report files in the `reports`
volume. A new model version trained before this change has no reference artifact;
run training again to enable drift checks for it. Missing samples or stale
telemetry show an explicit non-healthy status.

Kubernetes access is configured by the administrator. Mount a read-only
Kubernetes credential into the control container at `/home/mlops/.kube/config`
with a Compose override, restricted to the `mlops-app` namespace and the
`mlops-prediction-deployment`. An AI key provides diagnostic text only; it does
not grant Airflow or Kubernetes access. The UI shows the evidence sent to the
provider before diagnosis. The workflow records an immutable action proposal,
requires a named operator to approve its digest, and then checks the outcome.
Approvals are single-use. If execution stops after approval, the incident is
marked unknown for manual inspection rather than replaying the mutation.

To connect a second model later, add its reference artifact at training time,
configure a serving endpoint and target allowlist, and extend the monitor's
model identifier and feature schema. The current release is scoped to Iris.

Replace `3` with the version from your own run. The Compose API uses MLflow at
`http://mlflow:5000` inside the Compose network.

Approve and verify the candidate deployment with a stable API URL reachable during
rollout, such as an Ingress or NodePort endpoint:

```bash
python -m deployment.lifecycle deploy --tracking-uri http://localhost:5060 \
  --pod-tracking-uri http://YOUR_REACHABLE_MLFLOW_HOST:5060 \
  --api-url http://localhost:8000 --approve
```

This waits for every replica, checks `/ready`, `/version`, and `/predict`, then sets
the registry `champion` alias. A failed rollout attempts to restore the prior version.
To roll back deliberately, run the same command with `rollback` in place of `deploy`.
Rollback uses the previous version saved on the deployment template. The first
deployment has no previous version to restore.

Verify deployment status:
```bash
kubectl get pods -n mlops-app
kubectl get svc -n mlops-app
```

---

## 🤖 Running the AI Agent

### 1. Interactive CLI Mode
Launch the rich interactive CLI:
```bash
python -m agent.main
```

### 2. Single Query Mode
Run standard multi-tool diagnostic queries directly:
```bash
# General operational query (DVC + MLflow + K8s + Airflow correlation)
python -m agent.main --query "Find the best recent model, identify the dataset version used to train it, check the deployment status, and explain whether retraining is necessary."

# Model comparison query
python -m agent.main --query "Compare the last 3 training runs and rank them by validation accuracy."

# Cluster diagnostics query
python -m agent.main --query "Diagnose any unhealthy pods or crash loop issues in the cluster."
```

### 3. Human-in-the-Loop Safe Execution
Mutating actions (such as restarting pods or triggering Airflow DAGs) require confirmation. When running queries that propose actions:
```bash
# Dry-run / recommendation:
python -m agent.main --query "Restart the prediction service deployment."

# Explicitly authorized execution:
python -m agent.main --query "Restart the prediction service deployment." --confirm
```

---

## 🧪 Testing & Code Quality

GitHub Actions runs lint, unit and local registry tests, manifest validation,
then a separate integration job with the pinned Airflow 2.10.2 and MLflow 2.18.0
containers. That job triggers a real DAG run and verifies the promoted model
through the containerized API. Its committed CSV fixture matches the DVC pointer
so a fresh checkout can run without the machine-local DVC remote.

### 1. Code Quality & Linting
Enforce PEP8 compliance with zero warnings:
```bash
flake8 agent/ api/ training/ tests/
```

### 2. Pytest Automated Test Suite
Run the automated suite:
```bash
pytest -v tests/ api/
```

With coverage report:
```bash
pytest -v --cov=agent --cov=api --cov=training tests/ api/
```

---

## 🛡️ Safety & Reliability Principles

1. **Evidence Guard**: If required infrastructure is offline or returns incomplete evidence, the agent marks the retraining decision `UNKNOWN / INCONCLUSIVE` and lists the unavailable dependencies.
2. **Retraining Guardrails**: Retraining is never initiated automatically from casual user queries. DVC reports tracked dataset file changes, not live drift. A pipeline failure or recorded metric degradation also warrants investigation. State-changing tools require explicit human confirmation (`confirmed=True`).
3. **Namespace Isolation**: All Kubernetes inspection and mutation tools strictly validate operations against the authorized `mlops-app` namespace, blocking unauthorized cluster-wide actions.
4. **Structured Redaction**: Sensitive tokens, passwords, and private connection strings are scrubbed before reaching agent logs.
