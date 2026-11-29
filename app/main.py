"""FastAPI app that serves a saved scikit-learn pipeline."""
import json
from contextlib import asynccontextmanager
from pathlib import Path

import joblib
import pandas as pd
from fastapi import FastAPI, HTTPException

from app.schemas import (
    BatchRequest,
    BatchResponse,
    IrisFeatures,
    PredictionResponse,
)

MODEL_DIR = Path(__file__).resolve().parent.parent / "model"
state: dict = {}

# Maps API field names -> the column names the pipeline was trained with.
COLUMN_MAP = {
    "sepal_length": "sepal length (cm)",
    "sepal_width": "sepal width (cm)",
    "petal_length": "petal length (cm)",
    "petal_width": "petal width (cm)",
}


@asynccontextmanager
async def lifespan(app: FastAPI):
    """Load the model ONCE at startup, not on every request."""
    model_path = MODEL_DIR / "iris_pipeline.joblib"
    if not model_path.exists():
        raise RuntimeError("Model file missing. Run `python train.py` first.")
    state["model"] = joblib.load(model_path)
    state["meta"] = json.loads((MODEL_DIR / "metadata.json").read_text())
    yield
    state.clear()


app = FastAPI(
    title="Iris Classifier API",
    description="Serves a saved scikit-learn pipeline over a REST endpoint.",
    version="1.0.0",
    lifespan=lifespan,
)


def _to_frame(items: list[IrisFeatures]) -> pd.DataFrame:
    rows = [i.model_dump() for i in items]
    return pd.DataFrame(rows).rename(columns=COLUMN_MAP)[list(COLUMN_MAP.values())]


def _predict(items: list[IrisFeatures]) -> list[PredictionResponse]:
    model = state["model"]
    classes = state["meta"]["classes"]
    X = _to_frame(items)
    probs = model.predict_proba(X)
    results = []
    for p in probs:
        idx = int(p.argmax())
        results.append(
            PredictionResponse(
                predicted_class=classes[idx],
                class_index=idx,
                probabilities={c: round(float(v), 4) for c, v in zip(classes, p)},
            )
        )
    return results


@app.get("/health")
def health():
    return {"status": "ok", "model_loaded": "model" in state}


@app.get("/model-info")
def model_info():
    return state["meta"]


@app.post("/predict", response_model=PredictionResponse)
def predict(features: IrisFeatures):
    try:
        return _predict([features])[0]
    except Exception as exc:  # unexpected model failure -> 500 with a clean message
        raise HTTPException(status_code=500, detail=f"Prediction failed: {exc}")


@app.post("/predict-batch", response_model=BatchResponse)
def predict_batch(batch: BatchRequest):
    preds = _predict(batch.instances)
    return BatchResponse(count=len(preds), predictions=preds)
