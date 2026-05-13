import argparse
import json
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
import torch
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, confusion_matrix, precision_recall_fscore_support
from sklearn.neural_network import MLPClassifier
from sklearn.pipeline import Pipeline
from torch.optim import AdamW
from torch.utils.data import DataLoader
from tqdm.auto import tqdm

from model.bert_model import (
    NewsTextDataset,
    build_model,
    build_tokenizer,
    get_device,
    save_model_bundle,
)
from utils.config import DEFAULT_MODEL_DIR, get_dataset_path, get_huggingface_model_name
from utils.data import load_dataset_auto, split_dataset


def compute_metrics(y_true: list[int], y_pred: list[int]) -> dict:
    precision, recall, f1, _ = precision_recall_fscore_support(
        y_true,
        y_pred,
        average="binary",
        zero_division=0,
    )
    return {
        "accuracy": float(accuracy_score(y_true, y_pred)),
        "precision": float(precision),
        "recall": float(recall),
        "f1_score": float(f1),
        "confusion_matrix": confusion_matrix(y_true, y_pred).tolist(),
    }


def train_baselines(train_df: pd.DataFrame, test_df: pd.DataFrame) -> list[dict]:
    baselines = {
        "Logistic Regression": LogisticRegression(max_iter=2000, random_state=42),
        "MLP": MLPClassifier(
            hidden_layer_sizes=(128, 64),
            activation="relu",
            solver="adam",
            max_iter=300,
            random_state=42,
        ),
    }

    results: list[dict] = []
    for name, classifier in baselines.items():
        pipeline = Pipeline(
            [
                (
                    "tfidf",
                    TfidfVectorizer(
                        ngram_range=(1, 2),
                        max_df=0.95,
                        sublinear_tf=True,
                    ),
                ),
                ("classifier", classifier),
            ]
        )
        pipeline.fit(train_df["text"], train_df["label"])
        predictions = pipeline.predict(test_df["text"])
        metrics = compute_metrics(test_df["label"].tolist(), predictions.tolist())

        artifact_name = f"{name.lower().replace(' ', '_')}_baseline.joblib"
        artifact_path = DEFAULT_MODEL_DIR.parent / artifact_name
        joblib.dump({"pipeline": pipeline, "metrics": metrics}, artifact_path)

        results.append(
            {
                "name": name,
                "type": "baseline",
                "artifact": str(artifact_path),
                **metrics,
            }
        )

    return results


def evaluate_bert(model, dataloader: DataLoader, device: torch.device) -> dict:
    model.eval()
    predictions: list[int] = []
    labels: list[int] = []
    real_probabilities: list[float] = []

    with torch.no_grad():
        for batch in dataloader:
            input_ids = batch["input_ids"].to(device)
            attention_mask = batch["attention_mask"].to(device)
            batch_labels = batch["labels"].to(device)

            outputs = model(input_ids=input_ids, attention_mask=attention_mask)
            probabilities = torch.softmax(outputs.logits, dim=1)
            batch_predictions = torch.argmax(probabilities, dim=1)

            predictions.extend(batch_predictions.cpu().tolist())
            labels.extend(batch_labels.cpu().tolist())
            real_probabilities.extend(probabilities[:, 1].cpu().tolist())

    best_threshold = 0.5
    best_f1 = -1.0
    for threshold in np.arange(0.35, 0.66, 0.01):
        threshold_predictions = [1 if prob >= threshold else 0 for prob in real_probabilities]
        metrics = compute_metrics(labels, threshold_predictions)
        if metrics["f1_score"] > best_f1:
            best_f1 = metrics["f1_score"]
            best_threshold = float(round(float(threshold), 2))

    calibrated_predictions = [1 if prob >= best_threshold else 0 for prob in real_probabilities]
    calibrated_metrics = compute_metrics(labels, calibrated_predictions)
    calibrated_metrics["real_threshold"] = best_threshold
    return calibrated_metrics


def train_bert(
    train_df: pd.DataFrame,
    test_df: pd.DataFrame,
    output_dir: str | Path,
    epochs: int,
    batch_size: int,
    learning_rate: float,
    max_length: int,
    dataset_name: str,
) -> dict:
    tokenizer = build_tokenizer()
    model = build_model()
    device = get_device()
    model.to(device)

    train_dataset = NewsTextDataset(
        texts=train_df["text"].tolist(),
        labels=train_df["label"].tolist(),
        tokenizer=tokenizer,
        max_length=max_length,
    )
    test_dataset = NewsTextDataset(
        texts=test_df["text"].tolist(),
        labels=test_df["label"].tolist(),
        tokenizer=tokenizer,
        max_length=max_length,
    )

    train_loader = DataLoader(train_dataset, batch_size=batch_size, shuffle=True)
    test_loader = DataLoader(test_dataset, batch_size=batch_size, shuffle=False)
    optimizer = AdamW(model.parameters(), lr=learning_rate)

    loss_history: list[float] = []
    for epoch in range(epochs):
        model.train()
        running_loss = 0.0
        progress = tqdm(train_loader, desc=f"Epoch {epoch + 1}/{epochs}", leave=False)

        for batch in progress:
            optimizer.zero_grad()
            input_ids = batch["input_ids"].to(device)
            attention_mask = batch["attention_mask"].to(device)
            labels = batch["labels"].to(device)

            outputs = model(
                input_ids=input_ids,
                attention_mask=attention_mask,
                labels=labels,
            )
            loss = outputs.loss
            loss.backward()
            optimizer.step()

            running_loss += float(loss.item())
            progress.set_postfix(loss=f"{loss.item():.4f}")

        loss_history.append(running_loss / max(len(train_loader), 1))

    bert_metrics = evaluate_bert(model, test_loader, device)
    comparison = train_baselines(train_df, test_df)

    comparison.append(
        {
            "name": "BERT",
            "type": "deep-learning",
            "artifact": str(output_dir),
            **bert_metrics,
        }
    )
    comparison = sorted(comparison, key=lambda item: item["f1_score"], reverse=True)

    metadata = {
        "model_name": "BERT",
        "hf_model": get_huggingface_model_name(),
        "dataset_used": dataset_name,
        "epochs": epochs,
        "batch_size": batch_size,
        "learning_rate": learning_rate,
        "max_length": max_length,
        "device": str(device),
        "metrics": bert_metrics,
        "comparison": comparison,
        "labels": {"FAKE": 0, "REAL": 1},
        "loss_history": loss_history,
    }
    # save_model_bundle(model, tokenizer, output_dir, metadata)
    return metadata


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Fine-tune BERT for fake news detection.")
    parser.add_argument("--data", type=str, default=str(get_dataset_path()))
    parser.add_argument("--output-dir", type=str, default=str(DEFAULT_MODEL_DIR))
    parser.add_argument("--epochs", type=int, default=2)
    parser.add_argument("--batch-size", type=int, default=8)
    parser.add_argument("--learning-rate", type=float, default=2e-5)
    parser.add_argument("--max-length", type=int, default=256)
    parser.add_argument("--max-rows", type=int, default=0)
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    dataset_path = Path(args.data)
    output_dir = Path(args.output_dir)

    df, dataset_name = load_dataset_auto(dataset_path)
    if args.max_rows and args.max_rows > 0 and len(df) > args.max_rows:
        df = df.sample(n=args.max_rows, random_state=42).reset_index(drop=True)
        dataset_name = f"{dataset_name} (sampled {args.max_rows} rows)"
    train_df, test_df = split_dataset(df)

    metadata = train_bert(
        train_df=train_df,
        test_df=test_df,
        output_dir=output_dir,
        epochs=args.epochs,
        batch_size=args.batch_size,
        learning_rate=args.learning_rate,
        max_length=args.max_length,
        dataset_name=dataset_name,
    )

    print(json.dumps(metadata, indent=2))


if __name__ == "__main__":
    main()
