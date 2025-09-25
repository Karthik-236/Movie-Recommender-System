from __future__ import annotations

from pathlib import Path
from typing import Dict, List

import pandas as pd
from fastapi import FastAPI, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel

from ml_project.utils import load_model


class PredictRequest(BaseModel):
    features: Dict[str, float]


class BatchPredictRequest(BaseModel):
    rows: List[Dict[str, float]]


MODEL_PATH = Path("artifacts/rf_default/model.joblib")

app = FastAPI(title="ML Project Inference API", version="1.0.0")

# Allow browser clients (e.g., file:// or http://127.0.0.1) to call the API
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=False,
    allow_methods=["*"],
    allow_headers=["*"],
)


def _ensure_model_loaded():
    if not MODEL_PATH.exists():
        raise HTTPException(status_code=400, detail=f"Model not found at {MODEL_PATH}. Train first.")
    return load_model(MODEL_PATH)


@app.get("/health")
def health():
    return {"status": "ok"}


@app.post("/predict")
def predict_one(req: PredictRequest):
    model = _ensure_model_loaded()
    df = pd.DataFrame([req.features])
    try:
        pred = model.predict(df)[0]
    except Exception as e:
        raise HTTPException(status_code=400, detail=str(e))
    return {"prediction": int(pred)}


@app.post("/predict-batch")
def predict_batch(req: BatchPredictRequest):
    model = _ensure_model_loaded()
    df = pd.DataFrame(req.rows)
    try:
        preds = model.predict(df).tolist()
    except Exception as e:
        raise HTTPException(status_code=400, detail=str(e))
    return {"predictions": [int(p) for p in preds]}


