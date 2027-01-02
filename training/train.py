import os
import hashlib
import subprocess
import argparse
import urllib.request
import urllib.parse
import joblib
import mlflow
import mlflow.sklearn
from dotenv import load_dotenv
from sklearn.model_selection import train_test_split
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import RandomForestClassifier, RandomForestRegressor
from sklearn.metrics import (accuracy_score, f1_score, precision_score, recall_score,
                             mean_absolute_error, root_mean_squared_error)
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import OneHotEncoder

if __package__:
    from .contract import read_dataset
    from .runtime import NATIVE
else:  # Also support the DVC command `python training/train.py`.
    from contract import read_dataset
    from runtime import NATIVE

load_dotenv()


def get_git_provenance(dvc_file_path: str = NATIVE.data_path + ".dvc") -> dict:
    """Retrieve authentic Git commit and tag provenance associated with the tracked dataset."""
    commit_hash = "unknown_commit"
    tag_name = "v1.0"
    try:
        # Get latest commit that touched the DVC pointer file
        res = subprocess.run(
            ["git", "log", "-1", "--format=%H", "--", dvc_file_path], capture_output=True, text=True, check=False
        )
        if res.returncode == 0 and res.stdout.strip():
            commit_hash = res.stdout.strip()
        else:
            res_head = subprocess.run(["git", "rev-parse", "HEAD"], capture_output=True, text=True, check=False)
            if res_head.returncode == 0:
                commit_hash = res_head.stdout.strip()

        # Get git tag (e.g. data-v1, data-v2)
        res_tag = subprocess.run(["git", "describe", "--tags", "--always"], capture_output=True, text=True, check=False)
        if res_tag.returncode == 0 and res_tag.stdout.strip():
            tag_name = res_tag.stdout.strip()
    except Exception as e:
        print(f"Git inspection warning: {e}")

    return {"git_commit": commit_hash, "git_tag": tag_name}


def get_dvc_file_md5(dvc_file_path: str = NATIVE.data_path + ".dvc") -> str:
    """Extract authentic MD5 checksum recorded inside the .dvc pointer file."""
    if os.path.exists(dvc_file_path):
        try:
            with open(dvc_file_path, "r") as f:
                for line in f:
                    if "md5:" in line:
                        return line.split("md5:")[-1].strip()
        except Exception:
            pass
    return "untracked_in_dvc"


def compute_file_md5(filepath: str) -> str:
    """Calculate actual md5 hash of the data file on disk."""
    if not os.path.exists(filepath):
        return "file_not_found"
    hasher = hashlib.md5()
    with open(filepath, "rb") as f:
        while chunk := f.read(8192):
            hasher.update(chunk)
    return hasher.hexdigest()


def resolve_mlflow_tracking_uri(require_server: bool = False) -> str:
    uri = os.getenv("MLFLOW_TRACKING_URI", "http://localhost:5060")
    if uri.startswith("http://") or uri.startswith("https://"):
        try:
            urllib.request.urlopen(f"{uri}/health", timeout=1)
            return uri
        except Exception as exc:
            if require_server:
                raise RuntimeError(f"MLflow tracking server unavailable at '{uri}': {exc}") from exc
            # Fallback to local mlruns with properly escaped path
            abs_path = os.path.abspath("mlruns")
            quoted = urllib.parse.quote(abs_path)
            fallback_uri = f"file://{quoted}"
            print(f"[MLflow Notice] Tracking server at '{uri}' is offline. Logging run locally to: {fallback_uri}")
            return fallback_uri
    return uri


def train_and_log(
    n_estimators: int = 50,
    max_depth: int = 4,
    data_path: str | None = None,
    run_name: str = "random-forest",
    register_model: bool = True,
    airflow_dag_run_id: str = "",
    save_local_model: bool = True,
    profile=NATIVE,
):
    data_path = data_path or profile.data_path
    experiment_name = profile.experiment
    tracking_uri = resolve_mlflow_tracking_uri(require_server=register_model)
    mlflow.set_tracking_uri(tracking_uri)
    mlflow.set_experiment(experiment_name)

    if not os.path.exists(data_path):
        raise FileNotFoundError(f"Dataset not found at: {data_path}")

    # Authentic Provenance Collection
    dvc_pointer = f"{data_path}.dvc"
    provenance = get_git_provenance(dvc_pointer)
    recorded_dvc_md5 = get_dvc_file_md5(dvc_pointer)
    actual_data_md5 = compute_file_md5(data_path)

    df = read_dataset(data_path, profile)
    row_count = len(df)
    print(f"Loaded dataset from {data_path}: {row_count} rows (MD5: {actual_data_md5})")

    X = df[profile.columns]
    y = df[profile.target]
    classification = profile.task == "classification"

    X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.3, random_state=42)

    with mlflow.start_run(run_name=run_name) as run:
        if classification and set(y_train) != set(y):
            raise ValueError("Training split does not contain every class")
        estimator = RandomForestClassifier if classification else RandomForestRegressor
        clf = estimator(n_estimators=n_estimators, max_depth=max_depth, random_state=42)
        categories = [f.name for f in profile.features if f.kind == "category"]
        if categories:
            transform = ColumnTransformer([("categories", OneHotEncoder(handle_unknown="ignore"), categories)],
                                          remainder="passthrough")
            clf = make_pipeline(transform, clf)
        clf.fit(X_train, y_train)
        clf.pipeline_classes_ = profile.classes

        preds = clf.predict(X_test)
        if classification:
            metrics = {
                "accuracy": accuracy_score(y_test, preds),
                "f1_score": f1_score(y_test, preds, average="weighted", zero_division=0),
                "precision": precision_score(y_test, preds, average="weighted", zero_division=0),
                "recall": recall_score(y_test, preds, average="weighted", zero_division=0),
            }
        else:
            metrics = {"mae": mean_absolute_error(y_test, preds), "rmse": root_mean_squared_error(y_test, preds)}

        # Log parameters
        mlflow.log_param("n_estimators", n_estimators)
        mlflow.log_param("max_depth", max_depth)
        mlflow.log_param("data_path", data_path)
        mlflow.log_param("row_count", row_count)

        # Log evaluation metrics
        mlflow.log_metrics(metrics)
        mlflow.set_tags({"pipeline_id": profile.id, "task": profile.task,
                         "reference_path": "reference/" + os.path.basename(data_path)})

        # Authentic DVC & Git Provenance Tags for AI Agent
        dvc_tag = os.getenv("DVC_DATA_VERSION", provenance["git_tag"])
        mlflow.set_tag("dvc_data_version", dvc_tag)
        mlflow.set_tag("dvc_data_hash", recorded_dvc_md5)
        mlflow.set_tag("actual_data_hash", actual_data_md5)
        mlflow.set_tag("git_commit", provenance["git_commit"])
        mlflow.set_tag("dataset_rows", str(row_count))
        mlflow.log_artifact(data_path, artifact_path="reference")
        mlflow.set_tag("pipeline_trigger", os.getenv("PIPELINE_TRIGGER", "manual_or_airflow"))
        if airflow_dag_run_id:
            mlflow.set_tag("airflow_dag_run_id", airflow_dag_run_id)

        # DVC needs a local output; Airflow serves the registry artifact instead.
        if save_local_model:
            os.makedirs("training", exist_ok=True)
            joblib.dump(clf, "training/model.joblib")

        # Register to MLflow Model Registry when requested and supported
        model_reg_name = profile.model_name if register_model else None
        mlflow.sklearn.log_model(sk_model=clf, artifact_path="model", registered_model_name=model_reg_name)

        print(f"Run completed: ID={run.info.run_id}")
        print("Metrics: " + ", ".join(f"{key}={value:.4f}" for key, value in metrics.items()))
        print(
            f"Provenance: DVC Version={dvc_tag}, Git Commit={provenance['git_commit'][:8]}, DVC MD5={recorded_dvc_md5}"
        )
        return run.info.run_id


def main():
    parser = argparse.ArgumentParser(description="MLOps Training & Provenance Pipeline")
    parser.add_argument("--n-estimators", type=int, default=50, help="Number of trees")
    parser.add_argument("--max-depth", type=int, default=4, help="Max tree depth")
    parser.add_argument("--data-path", type=str, default=NATIVE.data_path, help="Path to CSV dataset")
    parser.add_argument("--run-name", type=str, default="agent-rf-run", help="MLflow run name")
    parser.add_argument("--register", action="store_true", default=True, help="Register model in MLflow Model Registry")
    args = parser.parse_args()

    train_and_log(
        n_estimators=args.n_estimators,
        max_depth=args.max_depth,
        data_path=args.data_path,
        run_name=args.run_name,
        register_model=args.register,
    )


if __name__ == "__main__":
    main()
