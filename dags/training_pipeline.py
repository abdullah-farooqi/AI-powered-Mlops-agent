import csv
from datetime import datetime, timedelta
import os
import sys
import logging
from airflow import DAG

# Ensure project root is in sys.path
for p in ["/opt/airflow", "."]:
    if p not in sys.path:
        sys.path.insert(0, p)

# Compatible with both Airflow 2 and Airflow 3 operator paths
try:
    from airflow.providers.standard.operators.python import PythonOperator
except ImportError:
    from airflow.operators.python import PythonOperator

logger = logging.getLogger("airflow.task")

from training.runtime import NATIVE  # noqa: E402 - use the training package mounted above

default_args = {
    "owner": "mlops_agent",
    "depends_on_past": False,
    "start_date": datetime(2026, 1, 1),
    "email_on_failure": False,
    "email_on_retry": False,
    "retries": 2,
    "retry_delay": timedelta(seconds=10),
}


def validate_data(**kwargs):
    """Stage 1: Validate dataset schema, non-emptiness, and format."""
    data_path = NATIVE.data_path
    logger.info(f"Validating dataset at: {data_path}")
    if not os.path.exists(data_path):
        raise FileNotFoundError(f"Validation failure: Dataset '{data_path}' not found.")

    with open(data_path, newline="", encoding="utf-8-sig") as f:
        records = csv.reader(f)
        header = next(records, [])
        count = sum(1 for row in records if row)
    if not count:
        raise ValueError("Validation failure: Dataset is empty or contains header only.")

    expected_cols = [*NATIVE.columns, NATIVE.target]
    if len(set(header)) != len(header) or not set(expected_cols).issubset(header):
        raise ValueError(f"Validation failure: Schema mismatch. Expected {expected_cols}, got {header}")

    logger.info("Data validation passed: %s records verified.", count)
    return {"status": "validated", "record_count": count}


def preprocess_data(**kwargs):
    """Stage 2: Feature verification and sanitization."""
    logger.info("Executing preprocessing: Checking feature distributions and missing values.")
    from training.contract import read_dataset
    df = read_dataset(NATIVE.data_path, NATIVE)
    logger.info(f"Preprocessing completed. Shape: {df.shape}")
    return {"status": "preprocessed", "shape": list(df.shape)}


def train_model(**kwargs):
    """Stage 3: Execute model training and push MLflow run_id via XCom."""
    from training.train import train_and_log

    logger.info("Executing model training with provenance logging...")
    run_id = train_and_log(
        n_estimators=50,
        max_depth=4,
        data_path=NATIVE.data_path,
        run_name="airflow-automated-run",
        register_model=True,
        airflow_dag_run_id=kwargs.get("run_id", ""),
        save_local_model=False,
    )
    logger.info(f"Training completed successfully. Run ID: {run_id}")
    ti = kwargs.get("ti")
    if ti:
        ti.xcom_push(key="mlflow_run_id", value=run_id)
    return run_id


def evaluate_model(**kwargs):
    """Stage 4: Evaluate run metrics against operational thresholds."""
    ti = kwargs.get("ti")
    run_id = ti.xcom_pull(key="mlflow_run_id", task_ids="model_training") if ti else None
    if not run_id:
        raise ValueError("Model evaluation failure: No MLflow run ID found from upstream model training stage.")

    logger.info(f"Evaluating model metrics for MLflow Run ID: {run_id}")

    from training.lifecycle import evaluate_run
    tracking_uri = os.getenv("MLFLOW_TRACKING_URI", "http://localhost:5000")
    metrics = evaluate_run(run_id, tracking_uri)
    logger.info("Retrieved evaluation metrics: %s", metrics)
    for name, score in metrics.items():
        ti.xcom_push(key="eval_" + name, value=score)
    return metrics


def quality_gate(**kwargs):
    """Block promotion when the configured classification or regression gate fails."""
    ti = kwargs.get("ti")
    if not ti:
        raise ValueError("Quality Gate failure: Task instance context missing.")

    score = ti.xcom_pull(key="eval_" + NATIVE.metric, task_ids="model_evaluation")
    if score is None:
        raise ValueError("Quality Gate failure: No score received from model evaluation.")

    from training.lifecycle import enforce_quality
    enforce_quality(score)
    logger.info("Quality gate passed for %s=%s at %s", NATIVE.metric, score, NATIVE.quality_threshold)
    return {"quality_gate": "passed"}


def promote_model(**kwargs):
    """Stage 6: Model Promotion. Runs ONLY after quality gate passes!"""
    ti = kwargs.get("ti")
    if not ti:
        raise ValueError("Promotion failure: Task instance context missing.")

    run_id = ti.xcom_pull(key="mlflow_run_id", task_ids="model_training")
    if not run_id:
        raise ValueError("Promotion failure: No run_id available from model training stage.")

    logger.info(f"Promoting model from Run ID '{run_id}' in MLflow Model Registry.")

    from training.lifecycle import promote_run
    tracking_uri = os.getenv("MLFLOW_TRACKING_URI", "http://localhost:5000")
    model_name = NATIVE.model_name
    version = promote_run(run_id, tracking_uri, model_name)
    logger.info("Promoted %s version %s from run %s as candidate", model_name, version, run_id)

    return {"candidate_version": version, "run_id": run_id}


# Airflow 2.10 DAG definition.
with DAG(
    dag_id=NATIVE.dag_id,
    default_args=default_args,
    description="Production MLOps training DAG: validation -> preprocessing -> training -> evaluation -> quality_gate",
    schedule=None,
    catchup=False,
    tags=["mlops", "agent", "training"],
) as dag:

    t1_validation = PythonOperator(
        task_id="data_validation",
        python_callable=validate_data,
    )

    t2_preprocessing = PythonOperator(
        task_id="data_preprocessing",
        python_callable=preprocess_data,
    )

    t3_training = PythonOperator(
        task_id="model_training",
        python_callable=train_model,
    )

    t4_evaluation = PythonOperator(
        task_id="model_evaluation",
        python_callable=evaluate_model,
    )

    t5_quality_gate = PythonOperator(
        task_id="quality_gate",
        python_callable=quality_gate,
    )

    t6_promotion = PythonOperator(
        task_id="model_promotion",
        python_callable=promote_model,
    )

    # Pipeline stages dependency graph
    t1_validation >> t2_preprocessing >> t3_training >> t4_evaluation >> t5_quality_gate >> t6_promotion
