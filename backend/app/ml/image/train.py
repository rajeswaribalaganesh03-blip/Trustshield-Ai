
"""
TrustShield AI - Image Classifier Training

Input:
    MobileNetV3 image embeddings

Algorithms:
    1. Logistic Regression
    2. Random Forest
    3. Linear SVM

Model selection:
    Validation F1-score

Final training:
    Training + Validation data

Test data:
    Never accessed during training or model selection.
"""

import json
import logging

from pathlib import Path

import joblib
import numpy as np

from sklearn.base import clone
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier
from sklearn.svm import LinearSVC

from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    roc_auc_score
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

TRAIN_FILE = EMBEDDING_DIR / "train_embeddings.npz"

VALIDATION_FILE = EMBEDDING_DIR / "validation_embeddings.npz"

TEST_FILE = EMBEDDING_DIR / "test_embeddings.npz"

MODEL_FILE = MODEL_DIR / "image_classifier.joblib"

METADATA_FILE = MODEL_DIR / "classifier_metadata.json"

RANDOM_STATE = 42

EXPECTED_FEATURE_DIM = 960

CLASS_MAPPING = {
    0: "real_human",
    1: "ai_generated"
}

logging.basicConfig(
    level=logging.INFO,
    format="%(levelname)s: %(message)s"
)

logger = logging.getLogger(__name__)


# --------------------------------------------------
# LOAD EMBEDDINGS
# --------------------------------------------------

def load_embeddings(file_path):

    if not file_path.exists():

        raise FileNotFoundError(
            f"Embedding file not found: {file_path}"
        )

    with np.load(file_path) as data:

        features = data["features"].astype(np.float32)

        labels = data["labels"].astype(np.int64)

    if features.ndim != 2:

        raise ValueError(
            f"Expected 2D features, received {features.shape}"
        )

    if features.shape[1] != EXPECTED_FEATURE_DIM:

        raise ValueError(
            f"Expected {EXPECTED_FEATURE_DIM} features, "
            f"received {features.shape[1]}"
        )

    if len(features) != len(labels):

        raise ValueError(
            "Feature and label counts do not match."
        )

    if not np.isfinite(features).all():

        raise ValueError(
            f"Non-finite feature values found in {file_path.name}"
        )

    if not set(np.unique(labels)).issubset({0, 1}):

        raise ValueError(
            "Unexpected labels found."
        )

    if set(np.unique(labels)) != {0, 1}:

        raise ValueError(
            f"Both classes must exist in {file_path.name}"
        )

    return features, labels


# --------------------------------------------------
# MODEL CANDIDATES
# --------------------------------------------------

def build_model_candidates():

    candidates = {

        "logistic_regression_c0.1": Pipeline([
            ("scaler", StandardScaler()),
            (
                "classifier",
                LogisticRegression(
                    C=0.1,
                    max_iter=3000,
                    class_weight="balanced",
                    random_state=RANDOM_STATE
                )
            )
        ]),

        "logistic_regression_c1.0": Pipeline([
            ("scaler", StandardScaler()),
            (
                "classifier",
                LogisticRegression(
                    C=1.0,
                    max_iter=3000,
                    class_weight="balanced",
                    random_state=RANDOM_STATE
                )
            )
        ]),

        "random_forest": RandomForestClassifier(
            n_estimators=300,
            max_depth=None,
            min_samples_leaf=2,
            class_weight="balanced",
            random_state=RANDOM_STATE,
            n_jobs=-1
        ),

        "linear_svm_c0.1": Pipeline([
            ("scaler", StandardScaler()),
            (
                "classifier",
                LinearSVC(
                    C=0.1,
                    class_weight="balanced",
                    max_iter=10000,
                    random_state=RANDOM_STATE
                )
            )
        ]),

        "linear_svm_c1.0": Pipeline([
            ("scaler", StandardScaler()),
            (
                "classifier",
                LinearSVC(
                    C=1.0,
                    class_weight="balanced",
                    max_iter=10000,
                    random_state=RANDOM_STATE
                )
            )
        ])

    }

    return candidates


# --------------------------------------------------
# MODEL METRICS
# --------------------------------------------------

def calculate_metrics(model, features, labels):

    predictions = model.predict(features)

    metrics = {

        "accuracy": float(
            accuracy_score(labels, predictions)
        ),

        "precision": float(
            precision_score(
                labels,
                predictions,
                zero_division=0
            )
        ),

        "recall": float(
            recall_score(
                labels,
                predictions,
                zero_division=0
            )
        ),

        "f1_score": float(
            f1_score(
                labels,
                predictions,
                zero_division=0
            )
        )

    }

    # Calculate ROC-AUC using probabilities
    # or decision scores, depending on the model.

    try:

        if hasattr(model, "predict_proba"):

            scores = model.predict_proba(features)[:, 1]

        elif hasattr(model, "decision_function"):

            scores = model.decision_function(features)

        else:

            scores = None

        if scores is not None:

            metrics["roc_auc"] = float(
                roc_auc_score(labels, scores)
            )

    except (ValueError, AttributeError):

        metrics["roc_auc"] = None

    return metrics


# --------------------------------------------------
# MODEL COMPARISON
# --------------------------------------------------

def compare_models(
    candidates,
    X_train,
    y_train,
    X_validation,
    y_validation
):

    results = {}

    best_name = None
    best_model = None
    best_score = -1.0
    best_accuracy = -1.0

    for model_name, model in candidates.items():

        logger.info("")
        logger.info("Training: %s", model_name)

        candidate = clone(model)

        candidate.fit(
            X_train,
            y_train
        )

        metrics = calculate_metrics(
            candidate,
            X_validation,
            y_validation
        )

        results[model_name] = metrics

        logger.info(
            "Validation accuracy: %.4f",
            metrics["accuracy"]
        )

        logger.info(
            "Validation precision: %.4f",
            metrics["precision"]
        )

        logger.info(
            "Validation recall: %.4f",
            metrics["recall"]
        )

        logger.info(
            "Validation F1: %.4f",
            metrics["f1_score"]
        )

        logger.info(
            "Validation ROC-AUC: %s",
            metrics.get("roc_auc")
        )

        # Select by validation F1.
        # Use accuracy as tie-breaker.

        score = metrics["f1_score"]
        accuracy = metrics["accuracy"]

        if (
            score > best_score
            or (
                score == best_score
                and accuracy > best_accuracy
            )
        ):

            best_score = score
            best_accuracy = accuracy

            best_name = model_name
            best_model = candidate

    return best_name, best_model, results


# --------------------------------------------------
# FINAL TRAINING
# --------------------------------------------------

def train_final_model(
    selected_model,
    X_train,
    y_train,
    X_validation,
    y_validation
):

    logger.info(
        "Training final model using train + validation data..."
    )

    X_combined = np.concatenate(
        [X_train, X_validation],
        axis=0
    )

    y_combined = np.concatenate(
        [y_train, y_validation],
        axis=0
    )

    final_model = clone(selected_model)

    final_model.fit(
        X_combined,
        y_combined
    )

    return final_model, len(y_combined)


# --------------------------------------------------
# SAVE MODEL AND METADATA
# --------------------------------------------------

def save_model(
    model,
    best_name,
    validation_results,
    training_samples
):

    MODEL_DIR.mkdir(
        parents=True,
        exist_ok=True
    )

    joblib.dump(
        model,
        MODEL_FILE
    )

    metadata = {

        "project": "TrustShield AI",

        "module": "profile_image_detection",

        "model_name": best_name,

        "feature_extractor": "MobileNetV3 Large",

        "feature_dimension": EXPECTED_FEATURE_DIM,

        "class_mapping": {
            str(key): value
            for key, value in CLASS_MAPPING.items()
        },

        "selection_metric": "validation_f1_score",

        "selected_validation_metrics": validation_results[best_name],

        "training_samples_after_final_fit": training_samples,

        "test_data_used_during_training": False,

        "candidate_validation_results": validation_results,

        "model_file": MODEL_FILE.name

    }

    with METADATA_FILE.open(
        "w",
        encoding="utf-8"
    ) as file:

        json.dump(
            metadata,
            file,
            indent=4
        )

    logger.info("Saved model: %s", MODEL_FILE)

    logger.info("Saved metadata: %s", METADATA_FILE)


# --------------------------------------------------
# MAIN
# --------------------------------------------------

def run_training():

    logger.info("=" * 60)
    logger.info("TRUSTSHIELD AI - CLASSIFIER TRAINING")
    logger.info("=" * 60)

    # Load training and validation only.
    # The test file is deliberately not loaded.

    X_train, y_train = load_embeddings(
        TRAIN_FILE
    )

    X_validation, y_validation = load_embeddings(
        VALIDATION_FILE
    )

    logger.info(
        "Training samples: %d",
        len(y_train)
    )

    logger.info(
        "Validation samples: %d",
        len(y_validation)
    )

    candidates = build_model_candidates()

    best_name, best_model, results = compare_models(
        candidates,
        X_train,
        y_train,
        X_validation,
        y_validation
    )

    logger.info("")
    logger.info("=" * 60)

    logger.info(
        "SELECTED MODEL: %s",
        best_name
    )

    logger.info(
        "Validation F1-score: %.4f",
        results[best_name]["f1_score"]
    )

    logger.info("=" * 60)

    final_model, training_samples = train_final_model(
        selected_model=best_model,
        X_train=X_train,
        y_train=y_train,
        X_validation=X_validation,
        y_validation=y_validation
    )

    save_model(
        model=final_model,
        best_name=best_name,
        validation_results=results,
        training_samples=training_samples
    )

    logger.info("")
    logger.info("CLASSIFIER TRAINING COMPLETED SUCCESSFULLY.")

    logger.info(
        "Final training samples: %d",
        training_samples
    )

    logger.info(
        "Selected classifier: %s",
        best_name
    )


if __name__ == "__main__":

    run_training()
