
from pathlib import Path
import json
import re

import pandas as pd


# Project paths
MODULE_DIR = Path(__file__).resolve().parent
PROJECT_ROOT = MODULE_DIR.parents[3]

DATASET_PATH = PROJECT_ROOT / "datasets" / "message" / "dataset.csv"
ARTIFACT_DIR = MODULE_DIR / "artifacts"

PROCESSED_DIR = ARTIFACT_DIR / "processed"

LABEL_MAPPING = {
    "ham": 0,
    "spam": 1,
    "smishing": 1,
}

LABEL_NAMES = {
    0: "legitimate",
    1: "suspicious",
}


def normalize_text(text: str) -> str:
    """
    Normalize whitespace for duplicate detection.
    Preserve original message content and meaningful punctuation.
    """
    return re.sub(r"\s+", " ", str(text)).strip()


def load_dataset(dataset_path=DATASET_PATH) -> pd.DataFrame:
    """Load the original dataset without modifying it."""

    dataset_path = Path(dataset_path)

    if not dataset_path.exists():
        raise FileNotFoundError(
            f"Dataset not found: {dataset_path}"
        )

    df = pd.read_csv(dataset_path)

    required_columns = {"LABEL", "TEXT"}

    missing_columns = required_columns - set(df.columns)

    if missing_columns:
        raise ValueError(
            f"Missing required columns: {missing_columns}"
        )

    if df.empty:
        raise ValueError("Dataset is empty.")

    return df


def prepare_dataset(df: pd.DataFrame):
    """
    Convert original labels into binary labels.

    ham      -> 0 (legitimate)
    spam     -> 1 (suspicious)
    smishing -> 1 (suspicious)

    Duplicate messages with conflicting binary labels
    are excluded and saved for manual review.
    """

    data = df.copy()

    original_count = len(data)

    # Normalize labels
    data["source_label"] = (
        data["LABEL"]
        .astype(str)
        .str.strip()
        .str.lower()
    )

    # Validate labels
    unknown_labels = sorted(
        set(data["source_label"]) - set(LABEL_MAPPING)
    )

    if unknown_labels:
        raise ValueError(
            f"Unknown labels found: {unknown_labels}"
        )

    # Remove missing or empty messages
    data["TEXT"] = data["TEXT"].fillna("").astype(str)

    data["text_key"] = data["TEXT"].apply(normalize_text)

    empty_mask = data["text_key"].eq("")

    empty_count = int(empty_mask.sum())

    data = data.loc[~empty_mask].copy()

    # Binary label conversion
    data["label"] = data["source_label"].map(LABEL_MAPPING)

    data["label_name"] = data["label"].map(LABEL_NAMES)

    # Case-insensitive duplicate key
    data["text_key"] = data["text_key"].str.casefold()

    # Identify duplicate groups with conflicting binary labels
    label_counts = data.groupby("text_key")["label"].nunique()

    conflicting_keys = label_counts[
        label_counts > 1
    ].index

    conflict_records = data[
        data["text_key"].isin(conflicting_keys)
    ].copy()

    # Exclude genuinely conflicting binary labels
    data = data[
        ~data["text_key"].isin(conflicting_keys)
    ].copy()

    # Audit repeated messages before removing duplicates
    duplicate_records = data[
        data.duplicated("text_key", keep=False)
    ].copy()

    duplicate_groups = (
        duplicate_records.groupby("text_key")
        .agg(
            occurrences=("TEXT", "size"),
            labels=("label_name", lambda x: ", ".join(sorted(set(x)))),
        )
        .reset_index()
    )

    duplicate_rows_removed = len(data) - data["text_key"].nunique()

    # Keep one representative of each identical message
    data = data.drop_duplicates(
        subset=["text_key"],
        keep="first"
    ).copy()

    # Keep only useful model and audit columns
    processed = data[
        ["TEXT", "label", "label_name", "source_label"]
    ].reset_index(drop=True)

    summary = {
        "original_records": int(original_count),
        "empty_messages_removed": empty_count,
        "binary_conflicting_groups": int(len(conflicting_keys)),
        "binary_conflicting_records": int(len(conflict_records)),
        "duplicate_groups": int(len(duplicate_groups)),
        "duplicate_rows_removed": int(duplicate_rows_removed),
        "final_records": int(len(processed)),
        "class_distribution": {
            LABEL_NAMES[int(label)]: int(count)
            for label, count in processed["label"].value_counts().items()
        },
    }

    return processed, conflict_records, duplicate_groups, summary


def save_outputs(
    processed,
    conflict_records,
    duplicate_groups,
    summary
):
    """Save processed data and audit reports separately."""

    PROCESSED_DIR.mkdir(parents=True, exist_ok=True)

    processed.to_csv(
        PROCESSED_DIR / "processed_messages.csv",
        index=False
    )

    conflict_records.to_csv(
        PROCESSED_DIR / "conflicting_messages.csv",
        index=False
    )

    duplicate_groups.to_csv(
        PROCESSED_DIR / "duplicate_audit.csv",
        index=False
    )

    with open(
        PROCESSED_DIR / "preprocessing_summary.json",
        "w",
        encoding="utf-8"
    ) as file:
        json.dump(summary, file, indent=4)

    print("\nOUTPUT FILES")

    print(PROCESSED_DIR / "processed_messages.csv")
    print(PROCESSED_DIR / "conflicting_messages.csv")
    print(PROCESSED_DIR / "duplicate_audit.csv")
    print(PROCESSED_DIR / "preprocessing_summary.json")


def main():

    print("=" * 55)
    print("TRUSTSHIELD AI - MESSAGE PREPROCESSING")
    print("=" * 55)

    df = load_dataset()

    print("\nOriginal dataset loaded:", len(df))

    processed, conflicts, duplicates, summary = (
        prepare_dataset(df)
    )

    print("\nPREPROCESSING SUMMARY")

    for key, value in summary.items():
        print(f"{key}: {value}")

    print("\nFINAL CLASS DISTRIBUTION")

    print(processed["label_name"].value_counts())

    save_outputs(
        processed,
        conflicts,
        duplicates,
        summary
    )

    print("\nPreprocessing completed successfully.")


if __name__ == "__main__":
    main()
