import json
from pathlib import Path

import torch
from torch.utils.data import Dataset
from transformers import BertForSequenceClassification, BertTokenizer

from utils.config import get_huggingface_model_name


class NewsTextDataset(Dataset):
    """Dataset that tokenizes text for BERT binary classification."""

    def __init__(
        self,
        texts: list[str],
        labels: list[int] | None,
        tokenizer: BertTokenizer,
        max_length: int = 256,
    ) -> None:
        self.texts = texts
        self.labels = labels
        self.tokenizer = tokenizer
        self.max_length = max_length

    def __len__(self) -> int:
        return len(self.texts)

    def __getitem__(self, index: int) -> dict[str, torch.Tensor]:
        encoded = self.tokenizer(
            self.texts[index],
            add_special_tokens=True,
            max_length=self.max_length,
            padding="max_length",
            truncation=True,
            return_attention_mask=True,
            return_tensors="pt",
        )

        item = {
            "input_ids": encoded["input_ids"].squeeze(0),
            "attention_mask": encoded["attention_mask"].squeeze(0),
        }

        if self.labels is not None:
            item["labels"] = torch.tensor(self.labels[index], dtype=torch.long)

        return item


def get_device() -> torch.device:
    return torch.device("cuda" if torch.cuda.is_available() else "cpu")


def build_tokenizer(model_name: str | None = None) -> BertTokenizer:
    return BertTokenizer.from_pretrained(model_name or get_huggingface_model_name())


def build_model(model_name: str | None = None, num_labels: int = 2) -> BertForSequenceClassification:
    return BertForSequenceClassification.from_pretrained(
        model_name or get_huggingface_model_name(),
        num_labels=num_labels,
    )


def save_model_bundle(
    model: BertForSequenceClassification,
    tokenizer: BertTokenizer,
    output_dir: str | Path,
    metadata: dict,
) -> None:
    output_path = Path(output_dir)
    output_path.mkdir(parents=True, exist_ok=True)
    model.save_pretrained(output_path)
    tokenizer.save_pretrained(output_path)
    (output_path / "metadata.json").write_text(json.dumps(metadata, indent=2), encoding="utf-8")


def load_model_bundle(model_dir: str | Path) -> dict:
    model_path = Path(model_dir)
    if not model_path.exists():
        raise FileNotFoundError(f"Model directory not found: {model_path}")

    tokenizer = BertTokenizer.from_pretrained(model_path)
    model = BertForSequenceClassification.from_pretrained(model_path)
    metadata_path = model_path / "metadata.json"
    metadata = {}

    if metadata_path.exists():
        metadata = json.loads(metadata_path.read_text(encoding="utf-8"))

    return {
        "model": model,
        "tokenizer": tokenizer,
        "metadata": metadata,
    }


def predict_text(
    text: str,
    model: BertForSequenceClassification,
    tokenizer: BertTokenizer,
    max_length: int = 256,
    real_threshold: float = 0.5,
) -> dict:
    device = get_device()
    model.to(device)
    model.eval()

    encoded = tokenizer(
        text,
        add_special_tokens=True,
        max_length=max_length,
        padding="max_length",
        truncation=True,
        return_attention_mask=True,
        return_tensors="pt",
    )

    input_ids = encoded["input_ids"].to(device)
    attention_mask = encoded["attention_mask"].to(device)

    with torch.no_grad():
        outputs = model(input_ids=input_ids, attention_mask=attention_mask)
        probabilities = torch.softmax(outputs.logits, dim=1).cpu().numpy()[0]

    real_probability = float(probabilities[1])
    fake_probability = float(probabilities[0])
    label_id = 1 if real_probability >= real_threshold else 0
    confidence = float(probabilities.max())

    return {
        "label_id": label_id,
        "prediction": "REAL" if label_id == 1 else "FAKE",
        "confidence": confidence,
        "probabilities": {
            "FAKE": fake_probability,
            "REAL": real_probability,
        },
    }
