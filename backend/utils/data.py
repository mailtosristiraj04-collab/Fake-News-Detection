from pathlib import Path

import pandas as pd
from sklearn.model_selection import train_test_split


LABEL_MAP = {
    "fake": 0,
    "false": 0,
    "misleading": 0,
    "0": 0,
    "real": 1,
    "true": 1,
    "genuine": 1,
    "authentic": 1,
    "1": 1,
}


def normalize_label(value) -> int:
    key = str(value).strip().lower()
    if key not in LABEL_MAP:
        raise ValueError(f"Unsupported label value: {value}")
    return LABEL_MAP[key]


def combine_text(headline: str | None, text: str | None) -> str:
    headline = "" if headline is None else str(headline).strip()
    text = "" if text is None else str(text).strip()
    return f"{headline} {text}".strip()


def minimal_clean(text: str) -> str:
    return " ".join(str(text).replace("\n", " ").split())


def _find_column(df: pd.DataFrame, candidates: list[str]) -> str | None:
    normalized = {column.strip().lower(): column for column in df.columns}
    for candidate in candidates:
        if candidate in normalized:
            return normalized[candidate]
    return None


def load_dataset(data_path: str | Path) -> pd.DataFrame:
    csv_path = Path(data_path)
    if not csv_path.exists():
        raise FileNotFoundError(f"Dataset not found: {csv_path}")

    df = pd.read_csv(csv_path)

    title_col = _find_column(df, ["title", "headline", "subject"])
    text_col = _find_column(df, ["text", "article", "content", "body"])
    label_col = _find_column(df, ["label", "target", "class"])

    if text_col is None:
        raise ValueError("Dataset must include a text column.")
    if label_col is None:
        raise ValueError("Dataset must include a label column.")

    combined_text = (
        df[text_col].fillna("").astype(str)
        if title_col is None
        else df.apply(
            lambda row: combine_text(row.get(title_col, ""), row.get(text_col, "")),
            axis=1,
        )
    )

    prepared = pd.DataFrame(
        {
            "text": combined_text.map(minimal_clean),
            "label": df[label_col].map(normalize_label),
        }
    )
    prepared = prepared[prepared["text"].str.len() > 0].reset_index(drop=True)
    return prepared


def load_dataset_auto(data_path: str | Path) -> tuple[pd.DataFrame, str]:
    path = Path(data_path)

    if path.is_dir():
        fake_path = path / "Fake.csv"
        true_path = path / "True.csv"
        if fake_path.exists() and true_path.exists():
            return load_fake_true_dataset(fake_path, true_path), f"{fake_path.name} + {true_path.name}"
        raise FileNotFoundError(
            f"Directory {path} does not contain both Fake.csv and True.csv."
        )

    if path.name.lower() == "fake.csv":
        sibling_true = path.with_name("True.csv")
        if sibling_true.exists():
            return load_fake_true_dataset(path, sibling_true), f"{path.name} + {sibling_true.name}"

    if path.name.lower() == "true.csv":
        sibling_fake = path.with_name("Fake.csv")
        if sibling_fake.exists():
            return load_fake_true_dataset(sibling_fake, path), f"{sibling_fake.name} + {path.name}"

    return load_dataset(path), str(path.name)


def load_fake_true_dataset(fake_path: str | Path, true_path: str | Path) -> pd.DataFrame:
    fake_df = pd.read_csv(fake_path)
    true_df = pd.read_csv(true_path)
    fake_df["label"] = 0
    true_df["label"] = 1
    merged = pd.concat([fake_df, true_df], ignore_index=True)

    title_col = _find_column(merged, ["title", "headline", "subject"])
    text_col = _find_column(merged, ["text", "article", "content", "body"])

    if text_col is None:
        raise ValueError("Fake/True dataset files must contain a text column.")

    combined_text = (
        merged[text_col].fillna("").astype(str)
        if title_col is None
        else merged.apply(
            lambda row: combine_text(row.get(title_col, ""), row.get(text_col, "")),
            axis=1,
        )
    )

    prepared = pd.DataFrame(
        {
            "text": combined_text.map(minimal_clean),
            "label": merged["label"].astype(int),
        }
    )
    prepared = prepared[prepared["text"].str.len() > 0].reset_index(drop=True)
    return prepared


def split_dataset(
    df: pd.DataFrame,
    test_size: float = 0.2,
    random_state: int = 42,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    train_df, test_df = train_test_split(
        df,
        test_size=test_size,
        random_state=random_state,
        stratify=df["label"],
    )
    return train_df.reset_index(drop=True), test_df.reset_index(drop=True)
