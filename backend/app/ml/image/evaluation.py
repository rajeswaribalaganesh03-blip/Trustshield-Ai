
"""
TrustShield AI - Independent Image Classifier Evaluation

Evaluates the saved classifier on the untouched test embeddings.

Labels:
    0 = Real human
    1 = AI-generated
"""

import json
import logging

from pathlib import Path

import joblib
import numpy as np
import pandas as pd

from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    roc_auc_score,
    confusion_matrix,
    classification_report
)


# --------------------------------------------------
# CONFIGURATION
# --------------------------------------------------

PROJECT_ROOT = Path(__file__).resolve().parents[4]

IMAGE_MODULE_DIR = (
    PROJECT_ROOT / "backend" / "app" / "ml" / "image"
)

EMBEDDING_DIR = (
    IMAGE_MODULE_DIR / "artifacts" / "embeddings"
)

MODEL_DIR = (
    IMAGE_MODULE_DIR / "artifacts" / "model"
)

TEST_FILE = EMBEDDING_DIR / "test_embeddings.npz"

MODEL_FILE = MODEL_DIR / "image_classifier.joblib"

METADATA_FILE = MODEL_DIR / "classifier_metadata.json"

EVALUATION_JSON = MODEL_DIR / "evaluation_results.json"

EVALUATION_REPORT = MODEL_DIR / "classification_report.txt"

CONFUSION_MATRIX_CSV = MODEL_DIR / "confusion_matrix.csv"

CLASS_NAMES = [
    "real_human",
    "ai_generated"
]

EXPECTED_FEATURE_DIM = 960

logging.basicConfig(
    level=logging.INFO,
    format="%(levelname)s: %(message)s"
)

logger = logging.getLogger(__name__)


# --------------------------------------------------
# LOAD TEST DATA
# --------------------------------------------------

def load_test_data():

    if not TEST_FILE.exists():

        raise FileNotFoundError(
            f"Test embeddings not found: {TEST_FILE}"
        )

    with np.load(TEST_FILE) as data:

        X_test = data["features"].astype(np.float32)

        y_test = data["labels"].astype(np.int64)

    if X_test.ndim != 2:

        raise ValueError(
            "Test features must be a 2D array."
        )

    if X_test.shape[1] != EXPECTED_FEATURE_DIM:

        raise ValueError(
            f"Expected {EXPECTED_FEATURE_DIM} features, "
            f"received {X_test.shape[1]}"
        )

    if len(X_test) != len(y_test):

        raise ValueError(
            "Test feature and label counts do not match."
        )

    if not np.isfinite(X_test).all():

        raise ValueError(
            "Non-finite test feature values detected."
        )

    if set(np.unique(y_test)) != {0, 1}:

        raise ValueError(
            "Test data must contain both classes."
        )

    return X_test, y_test


# --------------------------------------------------
# LOAD SAVED CLASSIFIER
# --------------------------------------------------

def load_saved_model():

    if not MODEL_FILE.exists():

        raise FileNotFoundError(
            f"Trained model not found: {MODEL_FILE}"
        )

    model = joblib.load(MODEL_FILE)

    if not hasattr(model, "predict"):

        raise TypeError(
            "Loaded artifact is not a valid classifier."
        )

    logger.info(
        "Loaded classifier: %s",
        MODEL_FILE.name
    )

    return model


# --------------------------------------------------
# EVALUATE MODEL
# --------------------------------------------------

def evaluate_model(model, X_test, y_test):

    logger.info("Running independent test evaluation...")

    predictions = model.predict(X_test)

    metrics = {

        "accuracy": float(
            accuracy_score(y_test, predictions)
        ),

        "precision": float(
            precision_score(
                y_test,
                predictions,
                zero_division=0
            )
        ),

        "recall": float(
            recall_score(
                y_test,
                predictions,
                zero_division=0
            )
        ),

        "f1_score": float(
            f1_score(
                y_test,
                predictions,
                zero_division=0
            )
        )

    }

    # ROC-AUC

    if hasattr(model, "predict_proba"):

        scores = model.predict_proba(X_test)[:, 1]

        metrics["roc_auc"] = float(
            roc_auc_score(y_test, scores)
        )

    elif hasattr(model, "decision_function"):

        scores = model.decision_function(X_test)

        metrics["roc_auc"] = float(
            roc_auc_score(y_test, scores)
        )

    else:

        metrics["roc_auc"] = None

    matrix = confusion_matrix(
        y_test,
        predictions,
        labels=[0, 1]
    )

    report = classification_report(
        y_test,
        predictions,
        labels=[0, 1],
        target_names=CLASS_NAMES,
        zero_division=0,
        output_dict=True
    )

    report_text = classification_report(
        y_test,
        predictions,
        labels=[0, 1],
        target_names=CLASS_NAMES,
        zero_division=0
    )

    return metrics, matrix, report, report_text


# --------------------------------------------------
# SAVE EVALUATION RESULTS
# --------------------------------------------------

def save_results(
    metrics,
    matrix,
    report,
    report_text,
    total_samples
):

    MODEL_DIR.mkdir(
        parents=True,
        exist_ok=True
    )

    # Confusion matrix CSV

    matrix_df = pd.DataFrame(
        matrix,
        index=CLASS_NAMES,
        columns=CLASS_NAMES
    )

    matrix_df.index.name = "Actual"

    matrix_df.to_csv(
        CONFUSION_MATRIX_CSV
    )

    # Classification report TXT

    with EVALUATION_REPORT.open(
        "w",
        encoding="utf-8"
    ) as file:

        file.write(
            "TRUSTSHIELD AI - CLASSIFICATION REPORT\n\n"
        )

        file.write(report_text)

    # Evaluation JSON

    results = {

        "project": "TrustShield AI",

        "module": "profile_image_detection",

        "evaluation_type": "independent_test_evaluation",

        "test_samples": total_samples,

        "feature_dimension": EXPECTED_FEATURE_DIM,

        "class_mapping": {
            "0": "real_human",
            "1": "ai_generated"
        },

        "metrics": metrics,

        "confusion_matrix": {

            "labels": CLASS_NAMES,

            "values": matrix.tolist()

        },

        "classification_report": report,

        "test_data_used_for_training": False,

        "limitations": [
            "Evaluation uses the selected dataset's test split.",
            "Performance on external datasets is not established.",
            "Dataset-specific visual shortcuts may affect results.",
            "AI-generated image detection does not establish fraud."
        ]

    }

    with EVALUATION_JSON.open(
        "w",
        encoding="utf-8"
    ) as file:

        json.dump(
            results,
            file,
            indent=4
        )

    logger.info("Saved evaluation JSON: %s", EVALUATION_JSON)

    logger.info(
        "Saved classification report: %s",
        EVALUATION_REPORT
    )

    logger.info(
        "Saved confusion matrix: %s",
        CONFUSION_MATRIX_CSV
    )


# --------------------------------------------------
# MAIN
# --------------------------------------------------

def run_evaluation():

    logger.info("=" * 60)

    logger.info(
        "TRUSTSHIELD AI - INDEPENDENT MODEL EVALUATION"
    )

    logger.info("=" * 60)

    # Test data is loaded only here.
    # It is never used to train or select the classifier.

    X_test, y_test = load_test_data()

    model = load_saved_model()

    metrics, matrix, report, report_text = evaluate_model(
        model,
        X_test,
        y_test
    )

    logger.info("")
    logger.info("TEST RESULTS")
    logger.info("-" * 40)

    for metric_name, metric_value in metrics.items():

        logger.info(
            "%s: %s",
            metric_name.upper(),
            (
                f"{metric_value:.4f}"
                if metric_value is not None
                else "Not available"
            )
        )

    logger.info("")
    logger.info("CONFUSION MATRIX")
    logger.info("\n%s", matrix)

    logger.info("")
    logger.info("CLASSIFICATION REPORT")
    logger.info("\n%s", report_text)

    save_results(
        metrics=metrics,
        matrix=matrix,
        report=report,
        report_text=report_text,
        total_samples=len(y_test)
    )

    logger.info("")
    logger.info("=" * 60)

    logger.info(
        "INDEPENDENT EVALUATION COMPLETED"
    )

    logger.info("=" * 60)


if __name__ == "__main__":

    run_evaluation()
