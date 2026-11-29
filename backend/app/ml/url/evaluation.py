
from pathlib import Path
import json

import joblib
import pandas as pd

from sklearn.metrics import (
    accuracy_score,
    balanced_accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    classification_report,
    confusion_matrix,
    roc_auc_score,
    matthews_corrcoef,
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

MODEL_DIR = ARTIFACT_DIR / "model"

SPLIT_DIR = ARTIFACT_DIR / "splits"

OUTPUT_DIR = ARTIFACT_DIR / "evaluation"

MODEL_PATH = MODEL_DIR / "url_classifier.joblib"

TEST_PATH = SPLIT_DIR / "test.csv"

LABEL_NAMES = ["phishing", "legitimate"]


# --------------------------------------------------
# FEATURE EXTRACTION
# --------------------------------------------------

def build_test_features(test_df):

    features = []
    valid_indices = []

    for index, url in enumerate(test_df["URL"]):

        try:
            features.append(
                extract_url_features(url)
            )

            valid_indices.append(index)

        except (ValueError, TypeError) as error:
            print(f"Skipping invalid test URL: {error}")

    if not features:
        raise ValueError("No valid test URLs available.")

    X_test = pd.DataFrame(
        features,
        columns=FEATURE_COLUMNS,
    )

    valid_df = test_df.iloc[
        valid_indices
    ].reset_index(drop=True)

    y_test = valid_df["label"].astype(int)

    return X_test, y_test


# --------------------------------------------------
# EVALUATION
# --------------------------------------------------

def evaluate():

    print("=" * 55)
    print("TRUSTSHIELD AI - URL MODEL EVALUATION")
    print("=" * 55)

    if not MODEL_PATH.exists():
        raise FileNotFoundError(MODEL_PATH)

    if not TEST_PATH.exists():
        raise FileNotFoundError(TEST_PATH)

    # Load trained model
    model = joblib.load(MODEL_PATH)

    # Load untouched test data
    test_df = pd.read_csv(TEST_PATH)

    print("\nTEST RECORDS:", len(test_df))

    # Extract features using the same extractor
    X_test, y_test = build_test_features(test_df)

    print("VALID TEST RECORDS:", len(X_test))

    print("\nTEST CLASS DISTRIBUTION:")
    print(
        y_test.map({
            0: "phishing",
            1: "legitimate",
        }).value_counts()
    )

    # Predict
    predictions = model.predict(X_test)

    # Calculate metrics
    metrics = {
        "model": "random_forest",
        "evaluation_type": "independent_test",
        "total_test_records": int(len(y_test)),

        "accuracy": float(
            accuracy_score(y_test, predictions)
        ),

        "balanced_accuracy": float(
            balanced_accuracy_score(y_test, predictions)
        ),

        "phishing_precision": float(
            precision_score(
                y_test,
                predictions,
                pos_label=0,
                zero_division=0,
            )
        ),

        "phishing_recall": float(
            recall_score(
                y_test,
                predictions,
                pos_label=0,
                zero_division=0,
            )
        ),

        "phishing_f1": float(
            f1_score(
                y_test,
                predictions,
                pos_label=0,
                zero_division=0,
            )
        ),

        "macro_f1": float(
            f1_score(
                y_test,
                predictions,
                average="macro",
                zero_division=0,
            )
        ),

        "weighted_f1": float(
            f1_score(
                y_test,
                predictions,
                average="weighted",
                zero_division=0,
            )
        ),

        "matthews_correlation": float(
            matthews_corrcoef(y_test, predictions)
        ),
    }

    # ROC-AUC
    if hasattr(model, "predict_proba"):

        probabilities = model.predict_proba(X_test)

        phishing_index = list(model.classes_).index(0)

        metrics["phishing_roc_auc"] = float(
            roc_auc_score(
                (y_test == 0).astype(int),
                probabilities[:, phishing_index],
            )
        )

    # Classification report
    report = classification_report(
        y_test,
        predictions,
        labels=[0, 1],
        target_names=LABEL_NAMES,
        output_dict=True,
        zero_division=0,
    )

    # Confusion matrix
    matrix = confusion_matrix(
        y_test,
        predictions,
        labels=[0, 1],
    )

    matrix_df = pd.DataFrame(
        matrix,
        index=[
            "actual_phishing",
            "actual_legitimate",
        ],
        columns=[
            "predicted_phishing",
            "predicted_legitimate",
        ],
    )

    # Save evaluation results
    OUTPUT_DIR.mkdir(
        parents=True,
        exist_ok=True,
    )

    with open(
        OUTPUT_DIR / "test_metrics.json",
        "w",
        encoding="utf-8",
    ) as file:

        json.dump(metrics, file, indent=4)

    with open(
        OUTPUT_DIR / "classification_report.json",
        "w",
        encoding="utf-8",
    ) as file:

        json.dump(report, file, indent=4)

    matrix_df.to_csv(
        OUTPUT_DIR / "confusion_matrix.csv"
    )

    # Display results
    print("\nINDEPENDENT TEST RESULTS")

    for key, value in metrics.items():

        if isinstance(value, float):
            print(f"{key}: {value:.4f}")
        else:
            print(f"{key}: {value}")

    print("\nCLASSIFICATION REPORT")

    print(
        classification_report(
            y_test,
            predictions,
            labels=[0, 1],
            target_names=LABEL_NAMES,
            zero_division=0,
        )
    )

    print("\nCONFUSION MATRIX")
    print(matrix_df)

    print("\nEVALUATION FILES SAVED:")
    print(OUTPUT_DIR)

    print("\nURL INDEPENDENT TEST EVALUATION COMPLETED.")


if __name__ == "__main__":
    evaluate()
