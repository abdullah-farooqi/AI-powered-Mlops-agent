"""Create a private, editable deployment profile from a tabular dataset."""

import argparse
import csv
from pathlib import Path

import pandas as pd

from training.contract import NativePipeline, read_dataset


def infer_profile(path: Path, *, pipeline_id: str, target: str, task: str, threshold: float,
                  columns: list[str] | None = None) -> NativePipeline:
    with path.open(encoding="utf-8-sig", newline="") as source:
        header = next(csv.reader(source), [])
    if not header or len(header) != len(set(header)) or any(name != name.strip() or not name for name in header):
        raise ValueError("Use unique, non-empty CSV columns without surrounding spaces")
    if target not in header:
        raise ValueError("Target column is missing")
    names = columns or [name for name in header if name != target]
    df = pd.read_csv(path, usecols=[*names, target])
    if df.empty or df.isna().any().any():
        raise ValueError("Selected features and target require complete rows")
    features, probe = [], []
    for name in names:
        values = df[name]
        numeric = pd.api.types.is_numeric_dtype(values) and not pd.api.types.is_bool_dtype(values)
        features.append({"name": name, "kind": "number" if numeric else "category"})
        probe.append(float(values.iloc[0]) if numeric else str(values.iloc[0]))
    labels = df[target]
    classes = []
    if task == "classification":
        classes = [str(value) for value in sorted(labels.unique())]
    model = pipeline_id.replace("-", "_")
    profile = NativePipeline(
        id=pipeline_id, name=pipeline_id.replace("-", " ").title(), task=task, model_name=model,
        experiment=pipeline_id, dag_id=f"train_{model}", data_path=str(path), target=target, features=features,
        classes=classes, probe=probe, quality_threshold=threshold, namespace="mlops-app",
        deployment="mlops-prediction-deployment", container="inference-service", config_map="mlops-prediction-config",
    )
    read_dataset(path, profile)
    return profile


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--csv", required=True, type=Path)
    parser.add_argument("--id", required=True, help="Unique lower-case pipeline identifier")
    parser.add_argument("--target", required=True)
    parser.add_argument("--task", required=True, choices=["classification", "regression"])
    parser.add_argument("--features", nargs="+", help="Ordered input names. Defaults to all non-target columns.")
    parser.add_argument("--threshold", required=True, type=float, help="Minimum weighted F1 or maximum MAE")
    parser.add_argument("--output", type=Path, default=Path("pipeline.json"))
    args = parser.parse_args()
    try:
        profile = infer_profile(args.csv, pipeline_id=args.id, target=args.target, task=args.task,
                                threshold=args.threshold, columns=args.features)
        with args.output.open("x", encoding="utf-8") as output:
            output.write(profile.model_dump_json(indent=2) + "\n")
    except (OSError, ValueError) as exc:
        parser.error(str(exc))
    print(f"Wrote {args.output}. Review the inferred inputs, deployment targets and probe before starting services.")


if __name__ == "__main__":
    main()
