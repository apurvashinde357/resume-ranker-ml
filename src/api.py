"""FastAPI inference server for the resume ranker."""
import os
import joblib
from fastapi import FastAPI, HTTPException
from pydantic import BaseModel

from .preprocess import make_pairs

MODEL_PATH = os.environ.get("MODEL_PATH", "models/ranker.joblib")

app = FastAPI(title="Resume Ranker")
_model = None


def get_model():
    global _model
    if _model is None:
        if not os.path.exists(MODEL_PATH):
            raise HTTPException(503, f"Model not found at {MODEL_PATH}. Run `python -m src.train` first.")
        _model = joblib.load(MODEL_PATH)
    return _model


class ScoreRequest(BaseModel):
    resume: str
    jd: str


class ScoreResponse(BaseModel):
    score: float
    label: int


@app.get("/health")
def health() -> dict:
    return {"status": "ok", "model_loaded": _model is not None}


@app.post("/score", response_model=ScoreResponse)
def score(req: ScoreRequest) -> ScoreResponse:
    model = get_model()
    pair = make_pairs([req.resume], [req.jd])
    proba = float(model.predict_proba(pair)[0, 1])
    return ScoreResponse(score=proba, label=int(proba >= 0.5))
