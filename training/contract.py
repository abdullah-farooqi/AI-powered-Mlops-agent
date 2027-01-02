"""The data contract shared by training, inference, deployment and monitoring."""

import math
import os
import sys
from pathlib import Path
from typing import Annotated, Literal

from pydantic import BaseModel, ConfigDict, Field, FiniteFloat, StringConstraints, model_validator

Name = Annotated[str, StringConstraints(strip_whitespace=True, min_length=1, max_length=128)]
Identifier = Annotated[str, StringConstraints(pattern=r"^[a-zA-Z0-9_][a-zA-Z0-9_.-]{0,127}$")]
Resource = Annotated[str, StringConstraints(pattern=r"^[a-z0-9]([a-z0-9-]{0,61}[a-z0-9])?$")]


class Contract(BaseModel):
    model_config = ConfigDict(extra="forbid", allow_inf_nan=False, frozen=True, protected_namespaces=())


def number(value) -> float:
    if type(value) not in (int, float) or abs(value) > sys.float_info.max or not math.isfinite(value):
        raise ValueError("Expected a finite number")
    return float(value)


class Feature(Contract):
    name: Name
    kind: Literal["number", "category"] = "number"
    gt: FiniteFloat | None = None

    def parse(self, value):
        if self.kind == "category":
            if not isinstance(value, str) or not value.strip() or len(value) > 512:
                raise ValueError(f"{self.name} must be a non-empty category of up to 512 characters")
            return value
        result = number(value)
        if self.gt is not None and result <= self.gt:
            raise ValueError(f"{self.name} must be greater than {self.gt}")
        return result


class Pipeline(Contract):
    id: Resource = Field(max_length=61)
    name: Name
    task: Literal["classification", "regression", "custom"]
    model_name: Identifier | None = None
    features: list[Feature] = Field(default_factory=list, max_length=512)
    classes: list[Name] = Field(default_factory=list, max_length=1000)
    drift_threshold: float = Field(default=0.5, gt=0, le=1)
    min_labels: int = Field(default=20, ge=1)

    @property
    def columns(self):
        return [feature.name for feature in self.features]

    @model_validator(mode="after")
    def check_contract(self):
        if len(set(self.columns)) != len(self.features):
            raise ValueError("Feature names must be unique")
        if any(f.kind == "category" and f.gt is not None for f in self.features):
            raise ValueError("Category features cannot have numeric bounds")
        if self.task == "classification":
            if len(self.classes) < 2 or len(set(self.classes)) != len(self.classes):
                raise ValueError("Classification requires at least two distinct class names")
        elif self.classes:
            raise ValueError("Only classification pipelines have class names")
        return self

    def parse_features(self, values) -> list:
        if isinstance(values, dict):
            if values.keys() != set(self.columns):
                raise ValueError("Feature names do not match the pipeline schema")
            values = [values[name] for name in self.columns]
        if not isinstance(values, list) or len(values) != len(self.features):
            raise ValueError(f"Expected {len(self.features)} features")
        return [feature.parse(value) for feature, value in zip(self.features, values)]

    def outcome(self, value) -> int | float:
        if self.task == "regression":
            return number(value)
        if self.task == "classification":
            if isinstance(value, str) and value in self.classes:
                return self.classes.index(value)
            if type(value) is int and 0 <= value < len(self.classes):
                return value
        raise ValueError("Expected a configured class name or class index")


class NativePipeline(Pipeline):
    task: Literal["classification", "regression"]
    model_name: Identifier
    data_path: Name
    target: Name
    features: list[Feature] = Field(min_length=1, max_length=512)
    probe: list
    quality_threshold: float = Field(ge=0)
    experiment: Name
    dag_id: Identifier
    namespace: Resource
    deployment: Resource
    container: Resource
    config_map: Resource | None = None

    @property
    def metric(self):
        return "f1_score" if self.task == "classification" else "mae"

    @property
    def metric_mode(self):
        return "max" if self.task == "classification" else "min"

    @model_validator(mode="after")
    def check_training(self):
        if self.target in self.columns:
            raise ValueError("The target must not be included in the inputs")
        if self.task == "classification" and self.quality_threshold > 1:
            raise ValueError("The minimum weighted F1 must be between zero and one")
        self.parse_features(self.probe)
        return self


class MetricRule(Contract):
    metric: Identifier
    operator: Literal["lt", "gt"]
    threshold: FiniteFloat

    def breached(self, metrics: dict) -> bool:
        measured = metrics[self.metric]
        return measured < self.threshold if self.operator == "lt" else measured > self.threshold


class ConnectedPipeline(Pipeline):
    """An existing system publishes events. Its configuration cannot grant access to local tools."""

    rule: MetricRule | None = None
    allow_rerun: bool = False


def load_native() -> NativePipeline:
    path = Path(os.getenv("PIPELINE_CONFIG") or "pipeline.json")
    if not path.is_file():
        raise RuntimeError("Configure your pipeline with python -m training.configure or set PIPELINE_CONFIG")
    return NativePipeline.model_validate_json(path.read_text(encoding="utf-8"))


def read_dataset(data_path, profile: NativePipeline):
    """Apply the same ordered input and output contract used by the serving API."""
    import pandas as pd

    categories = {f.name: str for f in profile.features if f.kind == "category"}
    df = pd.read_csv(data_path, usecols=[*profile.columns, profile.target], dtype=categories)
    if df.empty or df.isnull().values.any():
        raise ValueError("Training inputs and targets must be present")
    for feature in profile.features:
        df[feature.name] = df[feature.name].map(feature.parse)
    labels = df[profile.target]
    if profile.task == "classification" and set(labels.astype(str)) == set(profile.classes):
        labels = labels.astype(str)
    df[profile.target] = labels.map(profile.outcome)
    if profile.task == "classification" and set(df[profile.target]) != set(range(len(profile.classes))):
        raise ValueError("Training data must contain every configured class")
    return df
