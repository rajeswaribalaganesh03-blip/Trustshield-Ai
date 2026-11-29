
from pathlib import Path
import json
from urllib.parse import urlsplit

import pandas as pd


# --------------------------------------------------
# PATHS
# --------------------------------------------------

MODULE_DIR = Path(__file__).resolve().parent
PROJECT_ROOT = MODULE_DIR.parents[3]

DATASET_PATH = (
    PROJECT_ROOT / "datasets" / "url" / "url_dataset.csv"
)

ARTIFACT_DIR = MODULE_DIR / "artifacts"
PROCESSED_DIR = ARTIFACT_DIR / "processed"

LABEL_NAMES = {
    0: "phishing",
    1: "legitimate",
}


# --------------------------------------------------
# LOAD DATASET
# --------------------------------------------------

def load_dataset(dataset_path=DATASET_PATH):

    dataset_path = Path(dataset_path)

    if not dataset_path.exists():
        raise FileNotFoundError(
            f"URL dataset not found: {dataset_path}"
        )

    df = pd.read_csv(dataset_path)

    required_columns = {"URL", "label"}

    missing = required_columns - set(df.columns)

    if missing:
        raise ValueError(
            f"Missing required columns: {missing}"
        )

    if df.empty:
        raise ValueError("Dataset is empty.")

    return df


# --------------------------------------------------
# DOMAIN NORMALIZATION
# --------------------------------------------------

def extract_domain(url):

    try:
        value = str(url).strip()

        if "://" not in value:
            value = "//" + value

        parsed = urlsplit(value)

        hostname = parsed.hostname

        if hostname:
            return hostname.lower().rstrip(".")

    except (ValueError, TypeError):
        pass

    return ""


# --------------------------------------------------
# PREPROCESS DATASET
# --------------------------------------------------

def prepare_dataset(df):

    data = df.copy()

    original_count = len(data)

    # Remove missing URLs
    data["URL"] = data["URL"].fillna("").astype(str).str.strip()

    empty_mask = data["URL"].eq("")

    empty_urls_removed = int(empty_mask.sum())

    data = data.loc[~empty_mask].copy()

    # Validate labels
    data["label"] = pd.to_numeric(
        data["label"],
        errors="coerce"
    )

    invalid_labels = data["label"].isna() | (
        ~data["label"].isin([0, 1])
    )

    invalid_label_count = int(invalid_labels.sum())

    data = data.loc[~invalid_labels].copy()

    data["label"] = data["label"].astype(int)

    # Confirm original label meaning
    data["label_name"] = data["label"].map(LABEL_NAMES)

    # Normalize URLs for exact duplicate detection
    data["url_key"] = data["URL"].str.strip()

    # Identify conflicting URL labels
    label_counts = data.groupby("url_key")["label"].nunique()

    conflicting_keys = label_counts[
        label_counts > 1
    ].index

    conflict_records = data[
        data["url_key"].isin(conflicting_keys)
    ].copy()

    # Exclude conflicting URL records
    data = data[
        ~data["url_key"].isin(conflicting_keys)
    ].copy()

    # Audit duplicate URLs
    duplicate_records = data[
        data.duplicated("url_key", keep=False)
    ].copy()

    duplicate_groups = (
        duplicate_records.groupby("url_key")
        .agg(
            occurrences=("URL", "size"),
            label=("label_name", "first")
        )
        .reset_index()
    )

    duplicate_rows_removed = (
        len(data) - data["url_key"].nunique()
    )

    # Remove duplicate URL records
    data = data.drop_duplicates(
        subset=["url_key"],
        keep="first"
    ).copy()

    # Use dataset Domain column where available.
    # Otherwise derive the hostname from URL.
    if "Domain" in data.columns:

        data["domain_group"] = (
            data["Domain"]
            .fillna("")
            .astype(str)
            .str.strip()
            .str.lower()
            .str.rstrip(".")
        )

        missing_domain = data["domain_group"].eq("")

        data.loc[missing_domain, "domain_group"] = (
            data.loc[missing_domain, "URL"]
            .apply(extract_domain)
        )

    else:

        data["domain_group"] = data["URL"].apply(
            extract_domain
        )

    # Do not train records without a usable domain.
    invalid_domain_mask = data["domain_group"].eq("")

    invalid_domain_count = int(invalid_domain_mask.sum())

    data = data.loc[~invalid_domain_mask].copy()

    processed = data[
        ["URL", "domain_group", "label", "label_name"]
    ].reset_index(drop=True)

    summary = {
        "original_records": int(original_count),
        "empty_urls_removed": empty_urls_removed,
        "invalid_labels_removed": invalid_label_count,
        "conflicting_url_groups": int(len(conflicting_keys)),
        "conflicting_records_removed": int(len(conflict_records)),
        "duplicate_url_groups": int(len(duplicate_groups)),
        "duplicate_rows_removed": int(duplicate_rows_removed),
        "invalid_domains_removed": invalid_domain_count,
        "final_records": int(len(processed)),
        "class_distribution": {
            LABEL_NAMES[int(label)]: int(count)
            for label, count in (
                processed["label"].value_counts().items()
            )
        }
    }

    return processed, conflict_records, duplicate_groups, summary


# --------------------------------------------------
# SAVE OUTPUTS
# --------------------------------------------------

def save_outputs(
    processed,
    conflict_records,
    duplicate_groups,
    summary
):

    PROCESSED_DIR.mkdir(
        parents=True,
        exist_ok=True
    )

    processed.to_csv(
        PROCESSED_DIR / "processed_urls.csv",
        index=False
    )

    conflict_records.to_csv(
        PROCESSED_DIR / "conflicting_urls.csv",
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

    for file in PROCESSED_DIR.iterdir():
        print(file)


# --------------------------------------------------
# MAIN
# --------------------------------------------------

def main():

    print("=" * 55)
    print("TRUSTSHIELD AI - URL PREPROCESSING")
    print("=" * 55)

    df = load_dataset()

    print("\nOriginal records:", len(df))

    (
        processed,
        conflicts,
        duplicates,
        summary
    ) = prepare_dataset(df)

    print("\nPREPROCESSING SUMMARY")

    for key, value in summary.items():
        print(f"{key}: {value}")

    print("\nFINAL CLASS DISTRIBUTION")

    print(
        processed["label_name"].value_counts()
    )

    save_outputs(
        processed,
        conflicts,
        duplicates,
        summary
    )

    print("\nURL PREPROCESSING COMPLETED SUCCESSFULLY.")


if __name__ == "__main__":
    main()
