import os
from pathlib import Path


BACKEND_ROOT = Path(__file__).resolve().parents[1]
ARTIFACTS_ROOT = BACKEND_ROOT / "artifacts"
DEFAULT_MODEL_DIR = ARTIFACTS_ROOT / "bert_fake_news"
DEFAULT_DATASET = BACKEND_ROOT / "data" / "news_sample.csv"


def get_model_dir() -> Path:
    model_dir = os.getenv("MODEL_DIR", str(DEFAULT_MODEL_DIR))
    resolved = Path(model_dir)
    if not resolved.is_absolute():
        resolved = BACKEND_ROOT / resolved
    return resolved


def get_dataset_path() -> Path:
    dataset_path = os.getenv("DEFAULT_DATASET", str(DEFAULT_DATASET))
    resolved = Path(dataset_path)
    if not resolved.is_absolute():
        resolved = BACKEND_ROOT / resolved
    return resolved


def get_frontend_url() -> str:
    return os.getenv("FRONTEND_URL", "http://localhost:5173")


def get_huggingface_model_name() -> str:
    return os.getenv("MODEL_NAME", "bert-base-uncased")

