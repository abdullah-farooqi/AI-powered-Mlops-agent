import os
import pandas as pd
import mlflow.sklearn
from contextlib import asynccontextmanager
from fastapi import FastAPI, HTTPException, status
from pydantic import BaseModel, Field, confloat, field_validator
from typing import List, Optional

MODEL = None
APP_READY = False
LOADED_VERSION = None


@asynccontextmanager
async def lifespan(app: FastAPI):
    """Modern FastAPI lifespan context manager for startup and shutdown."""
    global MODEL, APP_READY, LOADED_VERSION
    version = os.getenv("MODEL_VERSION", "")
    name = os.getenv("MODEL_NAME", "iris_classifier")
    MODEL, APP_READY, LOADED_VERSION = None, False, None
    try:
        if not version.isdecimal() or not name.replace("_", "").isalnum():
            raise ValueError("MODEL_VERSION must be numeric and MODEL_NAME must be an identifier")
        MODEL = mlflow.sklearn.load_model(f"models:/{name}/{version}")
        LOADED_VERSION = version
        APP_READY = True
        print(f"Loaded registered model {name} version {version}")
    except Exception as exc:
        print(f"Model startup failed: {exc}")
    yield
    MODEL = None
    APP_READY = False
    LOADED_VERSION = None


app = FastAPI(
    title="MLOps Model Inference Service",
    version=os.getenv("APP_VERSION", "1.0.0"),
    description="Containerized prediction API with readiness/liveness health probes",
    lifespan=lifespan,
)


class PredictionRequest(BaseModel):
    features: List[confloat(gt=0, allow_inf_nan=False)] = Field(
        ..., min_length=4, max_length=4, examples=[[5.1, 3.5, 1.4, 0.2]],
        description="Four positive, finite iris measurements in centimetres",
    )

    @field_validator("features", mode="before")
    @classmethod
    def reject_booleans(cls, values):
        if isinstance(values, list) and any(isinstance(value, bool) for value in values):
            raise ValueError("Features must be numeric measurements")
        return values


class PredictionResponse(BaseModel):
    prediction: int
    probabilities: Optional[List[float]] = None
    model_version: str
    app_version: str


@app.get("/health", status_code=status.HTTP_200_OK, tags=["Probes"])
def liveness_probe():
    """Liveness probe: returns 200 if container process is running."""
    return {"status": "alive", "service": "mlops-prediction-api"}


@app.get("/ready", status_code=status.HTTP_200_OK, tags=["Probes"])
def readiness_probe():
    """Readiness probe: returns 200 ONLY if model artifact is actually loaded and ready."""
    if not APP_READY or MODEL is None:
        raise HTTPException(
            status_code=status.HTTP_503_SERVICE_UNAVAILABLE,
            detail="Application initialization in progress or model artifact not loaded",
        )
    return {"status": "ready", "model_loaded": True, "model_version": LOADED_VERSION}


@app.get("/version", tags=["Metadata"])
def get_version():
    """Returns application and model metadata."""
    return {
        "app_version": os.getenv("APP_VERSION", "1.0.0"),
        "model_name": os.getenv("MODEL_NAME", "iris_classifier"),
        "model_version": LOADED_VERSION,
        "environment": os.getenv("ENVIRONMENT", "production"),
    }


@app.post("/predict", response_model=PredictionResponse, tags=["Inference"])
def predict(request: PredictionRequest):
    """Generates inference predictions from feature input."""
    if not APP_READY or MODEL is None:
        raise HTTPException(
            status_code=status.HTTP_503_SERVICE_UNAVAILABLE,
            detail="Registered model version is not loaded.",
        )

    features = pd.DataFrame(
        [request.features], columns=["sepal_length", "sepal_width", "petal_length", "petal_width"]
    )

    try:
        pred = int(MODEL.predict(features)[0])
        probs = MODEL.predict_proba(features)[0].tolist() if hasattr(MODEL, "predict_proba") else None
    except Exception as e:
        raise HTTPException(status_code=status.HTTP_500_INTERNAL_SERVER_ERROR, detail=f"Inference error: {str(e)}")

    return PredictionResponse(
        prediction=pred,
        probabilities=probs,
        model_version=LOADED_VERSION,
        app_version=os.getenv("APP_VERSION", "1.0.0"),
    )
