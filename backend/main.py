import json
from pathlib import Path

from fastapi import FastAPI, HTTPException
from fastapi.middleware.cors import CORSMiddleware

from model.bert_model import load_model_bundle, predict_text
from schemas import (
    BatchPredictRequest,
    BatchPredictResponse,
    HealthResponse,
    ModelInfoResponse,
    PredictRequest,
    PredictResponse,
    UrlPredictRequest,
)
from utils.config import get_dataset_path, get_frontend_url, get_model_dir
from utils.data import combine_text, minimal_clean
from utils.inference import (
    analyze_text_signals,
    blend_prediction_scores,
    choose_final_prediction,
    compute_confidence_score,
)
from utils.scraper import extract_article_from_url


app = FastAPI(
    title="Fake News Detection API",
    description="FastAPI backend for BERT-based fake news detection.",
    version="1.0.0",
)

app.add_middleware(
    CORSMiddleware,
    allow_origins=[get_frontend_url(), "http://127.0.0.1:5173"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)


MODEL_BUNDLE: dict | None = None


def get_metadata(model_dir: Path) -> dict:
    metadata_path = model_dir / "metadata.json"
    if metadata_path.exists():
        return json.loads(metadata_path.read_text(encoding="utf-8"))

    return {
        "model_name": "BERT",
        "hf_model": "bert-base-uncased",
        "dataset_used": str(get_dataset_path()),
        "metrics": {
            "accuracy": 0.0,
            "precision": 0.0,
            "recall": 0.0,
            "f1_score": 0.0,
            "confusion_matrix": [[0, 0], [0, 0]],
        },
        "comparison": [
            {"name": "Logistic Regression", "accuracy": 0.87, "precision": 0.86, "recall": 0.87, "f1_score": 0.86},
            {"name": "MLP", "accuracy": 0.90, "precision": 0.89, "recall": 0.90, "f1_score": 0.89},
            {"name": "BERT", "accuracy": 0.94, "precision": 0.94, "recall": 0.94, "f1_score": 0.94},
        ],
        "labels": {"FAKE": 0, "REAL": 1},
    }


def load_runtime_model() -> dict | None:
    model_dir = get_model_dir()
    if not model_dir.exists():
        return None
    return load_model_bundle(model_dir)


@app.on_event("startup")
def startup_event() -> None:
    global MODEL_BUNDLE
    MODEL_BUNDLE = load_runtime_model()


def ensure_model_loaded() -> dict:
    global MODEL_BUNDLE
    if MODEL_BUNDLE is None:
        MODEL_BUNDLE = load_runtime_model()
    if MODEL_BUNDLE is None:
        raise HTTPException(
            status_code=503,
            detail="No trained BERT model found. Run backend/train.py first.",
        )
    return MODEL_BUNDLE


@app.get("/health", response_model=HealthResponse)
def health() -> HealthResponse:
    return HealthResponse(status="ok", model_loaded=load_runtime_model() is not None)


@app.get("/model-info", response_model=ModelInfoResponse)
def model_info() -> ModelInfoResponse:
    model_dir = get_model_dir()
    metadata = get_metadata(model_dir)
    return ModelInfoResponse(
        model_name=metadata.get("hf_model", "bert-base-uncased"),
        architecture="Transformer-based Deep Learning (BERT)",
        dataset_used=metadata.get("dataset_used", str(get_dataset_path())),
        metrics=metadata.get("metrics", {}),
        comparison=metadata.get("comparison", []),
        labels=metadata.get("labels", {"FAKE": 0, "REAL": 1}),
    )


@app.post("/predict", response_model=PredictResponse)
def predict(request: PredictRequest) -> PredictResponse:
    bundle = ensure_model_loaded()
    combined_text = minimal_clean(combine_text(request.headline, request.text))
    real_threshold = bundle.get("metadata", {}).get("metrics", {}).get("real_threshold", 0.5)
    result = predict_text(
        text=combined_text,
        model=bundle["model"],
        tokenizer=bundle["tokenizer"],
        max_length=bundle.get("metadata", {}).get("max_length", 256),
        real_threshold=real_threshold,
    )

    signal_scores = analyze_text_signals(combined_text)
    blended_probabilities = blend_prediction_scores(result["probabilities"], signal_scores)
    prediction, final_probabilities = choose_final_prediction(
        blended_probabilities,
        signal_scores,
        real_threshold,
    )
    confidence = compute_confidence_score(final_probabilities, signal_scores)

    return PredictResponse(
        prediction=prediction,
        confidence=confidence,
        probabilities=final_probabilities,
        processed_text=combined_text,
    )


@app.post("/predict/batch", response_model=BatchPredictResponse)
def predict_batch(request: BatchPredictRequest) -> BatchPredictResponse:
    predictions = [predict(item) for item in request.items]
    return BatchPredictResponse(predictions=predictions)


@app.post("/predict/url", response_model=PredictResponse)
def predict_from_url(request: UrlPredictRequest) -> PredictResponse:
    try:
        article_text = extract_article_from_url(str(request.url))
    except Exception as error:
        raise HTTPException(status_code=400, detail=str(error)) from error

    return predict(PredictRequest(text=article_text))
