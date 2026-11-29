
from pathlib import Path
import json

import joblib
import pandas as pd

from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    classification_report,
    confusion_matrix,
    roc_auc_score,
    balanced_accuracy_score,
    matthews_corrcoef,
)

MODULE_DIR = Path(__file__).resolve().parent

ARTIFACT_DIR = MODULE_DIR / "artifacts"
MODEL_DIR = ARTIFACT_DIR / "model"
SPLIT_DIR = ARTIFACT_DIR / "splits"

VECTOR_PATH = MODEL_DIR / "tfidf_vectorizer.joblib"
MODEL_PATH = MODEL_DIR / "message_classifier.joblib"
TEST_PATH = SPLIT_DIR / "test.csv"

OUTPUT_DIR = ARTIFACT_DIR / "evaluation"

LABEL_NAMES = ["legitimate", "suspicious"]


def evaluate():

    print("=" * 55)
    print("TRUSTSHIELD AI - MESSAGE MODEL EVALUATION")
    print("=" * 55)

    # Validate required files
    for path in [VECTOR_PATH, MODEL_PATH, TEST_PATH]:

        if not path.exists():
            raise FileNotFoundError(
                f"Required artifact not found: {path}"
            )

    # Load saved artifacts
    vectorizer = joblib.load(VECTOR_PATH)
    model = joblib.load(MODEL_PATH)

    # Load untouched test data
    test_df = pd.read_csv(TEST_PATH)

    X_test = test_df["TEXT"].astype(str)
    y_test = test_df["label"].astype(int)

    if set(y_test.unique()) != {0, 1}:
        raise ValueError(
            "Test dataset must contain both classes."
        )

    print("\nTEST DATA")
    print("Total records:", len(test_df))
    print("\nClass distribution:")
    print(y_test.value_counts().sort_index())

    # Transform using training-fitted vectorizer
    X_test_features = vectorizer.transform(X_test)

    # Predictions
    predictions = model.predict(X_test_features)

    # Metrics
    metrics = {
        "model": "linear_svm",
        "evaluation": "independent_test",
        "total_test_records": int(len(y_test)),
        "accuracy": float(
            accuracy_score(y_test, predictions)
        ),
        "balanced_accuracy": float(
            balanced_accuracy_score(y_test, predictions)
        ),
        "suspicious_precision": float(
            precision_score(
                y_test,
                predictions,
                pos_label=1,
                zero_division=0,
            )
        ),
        "suspicious_recall": float(
            recall_score(
                y_test,
                predictions,
                pos_label=1,
                zero_division=0,
            )
        ),
        "suspicious_f1": float(
            f1_score(
                y_test,
                predictions,
                pos_label=1,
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

    # ROC-AUC using decision scores
    if hasattr(model, "decision_function"):

        decision_scores = model.decision_function(
            X_test_features
        )

        metrics["roc_auc"] = float(
            roc_auc_score(y_test, decision_scores)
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

    matrix = confusion_matrix(
        y_test,
        predictions,
        labels=[0, 1],
    )

    # Save evaluation artifacts
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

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

    matrix_df = pd.DataFrame(
        matrix,
        index=LABEL_NAMES,
        columns=LABEL_NAMES,
    )

    matrix_df.to_csv(
        OUTPUT_DIR / "confusion_matrix.csv"
    )

    # Display results
    print("\nINDEPENDENT TEST RESULTS")

    for name, value in metrics.items():

        if isinstance(value, float):
            print(f"{name}: {value:.4f}")
        else:
            print(f"{name}: {value}")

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

    print("\nEvaluation artifacts saved to:")
    print(OUTPUT_DIR)

    print("\nINDEPENDENT TEST EVALUATION COMPLETED.")


if __name__ == "__main__":
    evaluate()
