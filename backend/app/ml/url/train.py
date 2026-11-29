
from pathlib import Path
import json

import joblib
import pandas as pd

from sklearn.model_selection import GroupShuffleSplit
from sklearn.preprocessing import StandardScaler
from sklearn.pipeline import make_pipeline
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
)

from app.ml.url.feature_extraction import (
    extract_url_features,
    FEATURE_COLUMNS,
)


# --------------------------------------------------
# PATHS
# --------------------------------------------------

MODULE_DIR = Path(__file__).resolve().parent

ARTIFACT_DIR = MODULE_DIR / "artifacts"

DATA_PATH = (
    ARTIFACT_DIR
    / "processed"
    / "processed_urls.csv"
)

SPLIT_DIR = ARTIFACT_DIR / "splits"
MODEL_DIR = ARTIFACT_DIR / "model"

RANDOM_STATE = 42


# --------------------------------------------------
# LOAD DATA
# --------------------------------------------------

def load_data():

    if not DATA_PATH.exists():
        raise FileNotFoundError(
            f"Processed dataset not found: {DATA_PATH}"
        )

    df = pd.read_csv(DATA_PATH)

    required = {
        "URL",
        "domain_group",
        "label",
    }

    if not required.issubset(df.columns):
        raise ValueError(
            f"Missing required columns: {required - set(df.columns)}"
        )

    df = df.dropna(
        subset=["URL", "domain_group", "label"]
    ).copy()

    df["URL"] = df["URL"].astype(str)
    df["domain_group"] = df["domain_group"].astype(str)
    df["label"] = df["label"].astype(int)

    if set(df["label"].unique()) != {0, 1}:
        raise ValueError(
            "Both phishing (0) and legitimate (1) classes are required."
        )

    print("\nDATASET SUMMARY")
    print("Total records:", len(df))
    print("Unique domains:", df["domain_group"].nunique())

    print("\nClass distribution:")
    print(df["label"].value_counts().sort_index())

    return df


# --------------------------------------------------
# FEATURE EXTRACTION
# --------------------------------------------------

def build_features(df):

    print("\nExtracting URL features...")
    print("Total URLs:", len(df))

    feature_records = []
    valid_indices = []
    invalid_urls = []

    for index, url in enumerate(df["URL"]):

        try:
            features = extract_url_features(url)

            feature_records.append(features)
            valid_indices.append(index)

        except (ValueError, TypeError) as error:

            invalid_urls.append({
                "url": url,
                "error": str(error),
            })

        if (index + 1) % 25000 == 0:
            print(
                f"Processed {index + 1}/{len(df)} URLs"
            )

    if invalid_urls:
        print("\nInvalid URLs excluded:", len(invalid_urls))

    if not feature_records:
        raise ValueError("No valid URL features were extracted.")

    valid_df = df.iloc[valid_indices].reset_index(drop=True)

    X = pd.DataFrame(
        feature_records,
        columns=FEATURE_COLUMNS
    )

    y = valid_df["label"].reset_index(drop=True)

    groups = valid_df["domain_group"].reset_index(drop=True)

    print("\nFEATURE EXTRACTION COMPLETED")
    print("Valid records:", len(X))
    print("Feature count:", len(FEATURE_COLUMNS))

    return X, y, groups, valid_df


# --------------------------------------------------
# DOMAIN-GROUPED SPLITTING
# --------------------------------------------------

def create_splits(X, y, groups, source_df):

    print("\nCreating domain-grouped splits...")

    # First split: 70% train, 30% temporary
    splitter_1 = GroupShuffleSplit(
        n_splits=1,
        test_size=0.30,
        random_state=RANDOM_STATE,
    )

    train_idx, temp_idx = next(
        splitter_1.split(X, y, groups)
    )

    # Second split: 15% validation, 15% test
    X_temp = X.iloc[temp_idx]
    y_temp = y.iloc[temp_idx]
    groups_temp = groups.iloc[temp_idx]

    splitter_2 = GroupShuffleSplit(
        n_splits=1,
        test_size=0.50,
        random_state=RANDOM_STATE,
    )

    val_relative, test_relative = next(
        splitter_2.split(
            X_temp,
            y_temp,
            groups_temp,
        )
    )

    val_idx = temp_idx[val_relative]
    test_idx = temp_idx[test_relative]

    # Verify no domain leakage
    train_domains = set(groups.iloc[train_idx])
    val_domains = set(groups.iloc[val_idx])
    test_domains = set(groups.iloc[test_idx])

    assert train_domains.isdisjoint(val_domains)
    assert train_domains.isdisjoint(test_domains)
    assert val_domains.isdisjoint(test_domains)

    splits = {
        "train": train_idx,
        "validation": val_idx,
        "test": test_idx,
    }

    SPLIT_DIR.mkdir(parents=True, exist_ok=True)

    for name, indices in splits.items():

        split_df = source_df.iloc[indices][
            ["URL", "domain_group", "label"]
        ].copy()

        split_df.to_csv(
            SPLIT_DIR / f"{name}.csv",
            index=False,
        )

        print(
            f"\n{name.upper()}: {len(indices)} records"
        )

        print(
            "Phishing:",
            int((y.iloc[indices] == 0).sum())
        )

        print(
            "Legitimate:",
            int((y.iloc[indices] == 1).sum())
        )

        print(
            "Unique domains:",
            groups.iloc[indices].nunique()
        )

    print("\nDOMAIN LEAKAGE CHECK: PASSED")

    return splits


# --------------------------------------------------
# METRICS
# --------------------------------------------------

def calculate_metrics(y_true, predictions):

    return {
        "accuracy": float(
            accuracy_score(y_true, predictions)
        ),

        "phishing_precision": float(
            precision_score(
                y_true,
                predictions,
                pos_label=0,
                zero_division=0,
            )
        ),

        "phishing_recall": float(
            recall_score(
                y_true,
                predictions,
                pos_label=0,
                zero_division=0,
            )
        ),

        "phishing_f1": float(
            f1_score(
                y_true,
                predictions,
                pos_label=0,
                zero_division=0,
            )
        ),

        "macro_f1": float(
            f1_score(
                y_true,
                predictions,
                average="macro",
                zero_division=0,
            )
        ),
    }


# --------------------------------------------------
# MODEL TRAINING
# --------------------------------------------------

def train_models(X, y, splits):

    train_idx = splits["train"]
    val_idx = splits["validation"]

    X_train = X.iloc[train_idx]
    y_train = y.iloc[train_idx]

    X_val = X.iloc[val_idx]
    y_val = y.iloc[val_idx]

    models = {
        "logistic_regression": make_pipeline(
            StandardScaler(),
            LogisticRegression(
                class_weight="balanced",
                max_iter=2000,
                random_state=RANDOM_STATE,
            ),
        ),

        "random_forest": RandomForestClassifier(
            n_estimators=200,
            max_features="sqrt",
            min_samples_leaf=2,
            class_weight="balanced_subsample",
            n_jobs=-1,
            random_state=RANDOM_STATE,
        ),
    }

    results = {}

    best_model = None
    best_name = None
    best_score = (-1, -1)

    for name, model in models.items():

        print("\n" + "=" * 50)
        print("TRAINING:", name)
        print("=" * 50)

        model.fit(X_train, y_train)

        predictions = model.predict(X_val)

        metrics = calculate_metrics(
            y_val,
            predictions,
        )

        results[name] = metrics

        for metric, value in metrics.items():
            print(f"{metric}: {value:.4f}")

        score = (
            metrics["phishing_f1"],
            metrics["macro_f1"],
        )

        if score > best_score:
            best_score = score
            best_model = model
            best_name = name

    return best_model, best_name, results


# --------------------------------------------------
# SAVE MODEL
# --------------------------------------------------

def save_model(model, model_name, results):

    MODEL_DIR.mkdir(
        parents=True,
        exist_ok=True,
    )

    joblib.dump(
        model,
        MODEL_DIR / "url_classifier.joblib",
    )

    metadata = {
        "module": "url_detection",
        "model_name": model_name,
        "features": FEATURE_COLUMNS,
        "feature_count": len(FEATURE_COLUMNS),
        "labels": {
            "0": "phishing",
            "1": "legitimate",
        },
        "selection_metric": "validation phishing F1",
        "random_state": RANDOM_STATE,
        "validation_results": results,
    }

    with open(
        MODEL_DIR / "model_metadata.json",
        "w",
        encoding="utf-8",
    ) as file:

        json.dump(metadata, file, indent=4)

    print("\nSELECTED MODEL:", model_name)

    print("\nMODEL ARTIFACTS SAVED:")
    print(MODEL_DIR / "url_classifier.joblib")
    print(MODEL_DIR / "model_metadata.json")


# --------------------------------------------------
# MAIN
# --------------------------------------------------

def main():

    print("=" * 55)
    print("TRUSTSHIELD AI - URL MODEL TRAINING")
    print("=" * 55)

    df = load_data()

    X, y, groups, valid_df = build_features(df)

    splits = create_splits(
        X,
        y,
        groups,
        valid_df,
    )

    best_model, best_name, results = train_models(
        X,
        y,
        splits,
    )

    save_model(
        best_model,
        best_name,
        results,
    )

    print("\nTRAINING COMPLETED SUCCESSFULLY.")

    print("Test data has NOT been used for model selection.")

    print("Run evaluation.py for independent test evaluation.")


if __name__ == "__main__":
    main()
