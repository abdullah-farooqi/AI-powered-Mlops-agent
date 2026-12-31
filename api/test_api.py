import asyncio

import numpy as np
import pytest
from fastapi import HTTPException
from pydantic import ValidationError

from api.main import (app, get_version, lifespan, liveness_probe, predict,
                      PredictionRequest, prometheus_metrics, readiness_probe)


class FakeModel:
    def predict(self, features):
        return [1]

    def predict_proba(self, features):
        return np.array([[0.1, 0.8, 0.1]])


def test_probes_and_prediction(monkeypatch):
    monkeypatch.setenv("MODEL_VERSION", "7")
    monkeypatch.delenv("DATABASE_URL", raising=False)
    monkeypatch.setattr("api.main.mlflow.sklearn.load_model", lambda uri: FakeModel())

    async def exercise():
        async with lifespan(app):
            assert liveness_probe()["status"] == "alive"
            assert readiness_probe()["model_version"] == "7"
            assert get_version()["model_version"] == "7"
            result = predict(PredictionRequest(features=[5.1, 3.5, 1.4, 0.2]))
            assert result.prediction == 1
            assert result.prediction_id
            with pytest.raises(ValidationError):
                PredictionRequest(features=[1, 2, 3])
            assert 'inference_requests_total{result="success"}' in prometheus_metrics().body.decode()

    asyncio.run(exercise())


def test_missing_model_is_unavailable(monkeypatch):
    monkeypatch.setenv("MODEL_VERSION", "9999")
    monkeypatch.setattr("api.main.mlflow.sklearn.load_model", lambda uri: (_ for _ in ()).throw(OSError()))

    async def exercise():
        async with lifespan(app):
            with pytest.raises(HTTPException) as ready:
                readiness_probe()
            assert ready.value.status_code == 503
            with pytest.raises(HTTPException) as inference:
                predict(PredictionRequest(features=[5.1, 3.5, 1.4, 0.2]))
            assert inference.value.status_code == 503

    asyncio.run(exercise())
