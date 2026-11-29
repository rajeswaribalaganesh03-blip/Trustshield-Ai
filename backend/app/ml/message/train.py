
from pathlib import Path
import json

import joblib
import pandas as pd

from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.pipeline import FeatureUnion
from sklearn.model_selection import train_test_split
from sklearn.linear_model import LogisticRegression
from sklearn.svm import LinearSVC
from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    classification_report,
)

# --------------------------------------------------
# PATHS
# --------------------------------------------------

MODULE_DIR = Path(__file__).resolve().parent
PROJECT_ROOT = MODULE_DIR.parents[3]

DATA_PATH = (
    MODULE_DIR
    / "artifacts"
    / "processed"
    / "processed_messages.csv"
)

ARTIFACT_DIR = MODULE_DIR / "artifacts"
MODEL_DIR = ARTIFACT_DIR / "model"
SPLIT_DIR = ARTIFACT_DIR / "splits"

RANDOM_STATE = 42

LABEL_NAMES = ["legitimate", "suspicious"]


# --------------------------------------------------
# LOAD DATA
# --------------------------------------------------

def load_data():

    if not DATA_PATH.exists():
        raise FileNotFoundError(
            f"Processed dataset not found: {DATA_PATH}. "
            "Run preprocessing.py first."
        )

    df = pd.read_csv(DATA_PATH)

    required = {"TEXT", "label"}

    if not required.issubset(df.columns):
        raise ValueError(
            f"Dataset must contain columns: {required}"
        )

    df = df.dropna(subset=["TEXT", "label"]).copy()

    df["TEXT"] = df["TEXT"].astype(str)

    df["label"] = df["label"].astype(int)

    if set(df["label"].unique()) != {0, 1}:
        raise ValueError(
            "Training requires both binary classes: 0 and 1."
        )

    print("\nDATASET LOADED")
    print("Total records:", len(df))
    print("\nClass distribution:")
    print(df["label"].value_counts().sort_index())

    return df


# --------------------------------------------------
# SPLIT DATA
# --------------------------------------------------

def create_splits(df):

    X = df["TEXT"]
    y = df["label"]

    # 70% training, 30% temporary
    X_train, X_temp, y_train, y_temp = train_test_split(
        X,
        y,
        test_size=0.30,
        stratify=y,
        random_state=RANDOM_STATE,
    )

    # Split temporary equally:
    # 15% validation, 15% testing
    X_val, X_test, y_val, y_test = train_test_split(
        X_temp,
        y_temp,
        test_size=0.50,
        stratify=y_temp,
        random_state=RANDOM_STATE,
    )

    SPLIT_DIR.mkdir(parents=True, exist_ok=True)

    for name, features, labels in [
        ("train", X_train, y_train),
        ("validation", X_val, y_val),
        ("test", X_test, y_test),
    ]:

        split_df = pd.DataFrame({
            "TEXT": features,
            "label": labels,
        })

        split_df.to_csv(
            SPLIT_DIR / f"{name}.csv",
            index=False,
        )

        print(
            f"{name}: {len(split_df)} records | "
            f"Legitimate: {(labels == 0).sum()} | "
            f"Suspicious: {(labels == 1).sum()}"
        )

    return (
        X_train,
        X_val,
        X_test,
        y_train,
        y_val,
        y_test,
    )


# --------------------------------------------------
# TF-IDF FEATURE EXTRACTION
# --------------------------------------------------

def create_vectorizer():

    return FeatureUnion([
        (
            "word_tfidf",
            TfidfVectorizer(
                analyzer="word",
                ngram_range=(1, 2),
                min_df=2,
                max_features=50000,
                sublinear_tf=True,
                strip_accents="unicode",
            ),
        ),
        (
            "char_tfidf",
            TfidfVectorizer(
                analyzer="char",
                ngram_range=(3, 5),
                min_df=2,
                max_features=50000,
                sublinear_tf=True,
            ),
        ),
    ])


# --------------------------------------------------
# MODEL TRAINING AND VALIDATION
# --------------------------------------------------

def train_models(X_train, X_val, y_train, y_val):

    vectorizer = create_vectorizer()

    print("\nFitting TF-IDF on training data only...")

    X_train_features = vectorizer.fit_transform(X_train)

    X_val_features = vectorizer.transform(X_val)

    print("Training feature shape:", X_train_features.shape)
    print("Validation feature shape:", X_val_features.shape)

    models = {
        "logistic_regression": LogisticRegression(
            class_weight="balanced",
            max_iter=2000,
            random_state=RANDOM_STATE,
        ),

        "linear_svm": LinearSVC(
            class_weight="balanced",
            random_state=RANDOM_STATE,
            max_iter=5000,
        ),
    }

    results = {}
    best_model = None
    best_name = None
    best_score = -1

    for name, model in models.items():

        print(f"\nTraining {name}...")

        model.fit(X_train_features, y_train)

        predictions = model.predict(X_val_features)

        suspicious_precision = precision_score(
            y_val,
            predictions,
            pos_label=1,
            zero_division=0,
        )

        suspicious_recall = recall_score(
            y_val,
            predictions,
            pos_label=1,
            zero_division=0,
        )

        suspicious_f1 = f1_score(
            y_val,
            predictions,
            pos_label=1,
            zero_division=0,
        )

        macro_f1 = f1_score(
            y_val,
            predictions,
            average="macro",
            zero_division=0,
        )

        accuracy = accuracy_score(
            y_val,
            predictions,
        )

        results[name] = {
            "accuracy": float(accuracy),
            "suspicious_precision": float(suspicious_precision),
            "suspicious_recall": float(suspicious_recall),
            "suspicious_f1": float(suspicious_f1),
            "macro_f1": float(macro_f1),
        }

        print(f"Accuracy: {accuracy:.4f}")
        print(f"Suspicious Precision: {suspicious_precision:.4f}")
        print(f"Suspicious Recall: {suspicious_recall:.4f}")
        print(f"Suspicious F1: {suspicious_f1:.4f}")
        print(f"Macro F1: {macro_f1:.4f}")

        # Select using suspicious F1.
        # Macro F1 breaks ties.
        score = (suspicious_f1, macro_f1)

        #if score > best_score_tuple if False else False:
            #pass

        if (
            suspicious_f1 > best_score
            or (
                suspicious_f1 == best_score
                and (
                    best_name is None
                    or macro_f1 > results[best_name]["macro_f1"]
                )
            )
        ):
            best_score = suspicious_f1
            best_model = model
            best_name = name

    return vectorizer, best_model, best_name, results


# --------------------------------------------------
# SAVE ARTIFACTS
# --------------------------------------------------

def save_artifacts(vectorizer, model, model_name, results):

    MODEL_DIR.mkdir(parents=True, exist_ok=True)

    joblib.dump(
        vectorizer,
        MODEL_DIR / "tfidf_vectorizer.joblib",
    )

    joblib.dump(
        model,
        MODEL_DIR / "message_classifier.joblib",
    )

    metadata = {
        "module": "message",
        "model_name": model_name,
        "classes": LABEL_NAMES,
        "positive_label": "suspicious",
        "random_state": RANDOM_STATE,
        "selection_metric": "validation suspicious F1",
        "validation_results": results,
    }

    with open(
        MODEL_DIR / "model_metadata.json",
        "w",
        encoding="utf-8",
    ) as file:

        json.dump(metadata, file, indent=4)

    print("\nBEST MODEL:", model_name)

    print("\nArtifacts saved:")
    print(MODEL_DIR / "tfidf_vectorizer.joblib")
    print(MODEL_DIR / "message_classifier.joblib")
    print(MODEL_DIR / "model_metadata.json")


# --------------------------------------------------
# MAIN
# --------------------------------------------------

def main():

    print("=" * 55)
    print("TRUSTSHIELD AI - MESSAGE MODEL TRAINING")
    print("=" * 55)

    df = load_data()

    (
        X_train,
        X_val,
        X_test,
        y_train,
        y_val,
        y_test,
    ) = create_splits(df)

    vectorizer, model, model_name, results = train_models(
        X_train,
        X_val,
        y_train,
        y_val,
    )

    save_artifacts(
        vectorizer,
        model,
        model_name,
        results,
    )

    print("\nTRAINING COMPLETED SUCCESSFULLY.")
    print("Test data has NOT been used for model selection.")
    print("Run evaluation.py for independent test evaluation.")


if __name__ == "__main__":
    main()
