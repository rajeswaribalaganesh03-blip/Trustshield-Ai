
from pathlib import Path
from functools import lru_cache
import json

import joblib


# --------------------------------------------------
# PATH CONFIGURATION
# --------------------------------------------------

MODULE_DIR = Path(__file__).resolve().parent

MODEL_DIR = MODULE_DIR / "artifacts" / "model"

VECTOR_PATH = MODEL_DIR / "tfidf_vectorizer.joblib"
MODEL_PATH = MODEL_DIR / "message_classifier.joblib"
METADATA_PATH = MODEL_DIR / "model_metadata.json"


# --------------------------------------------------
# MODEL LOADING
# --------------------------------------------------

@lru_cache(maxsize=1)
def load_model_artifacts():
    """
    Load the vectorizer and classifier once.
    Cached for reuse across predictions.
    """

    required_files = [
        VECTOR_PATH,
        MODEL_PATH,
        METADATA_PATH,
    ]

    for path in required_files:
        if not path.exists():
            raise FileNotFoundError(
                f"Required model artifact missing: {path}"
            )

    vectorizer = joblib.load(VECTOR_PATH)
    classifier = joblib.load(MODEL_PATH)

    with open(
        METADATA_PATH,
        "r",
        encoding="utf-8",
    ) as file:
        metadata = json.load(file)

    if metadata.get("model_name") != "linear_svm":
        raise ValueError(
            "Unexpected classifier. Expected trained Linear SVM."
        )

    if set(classifier.classes_) != {0, 1}:
        raise ValueError(
            "Unexpected model classes. Expected 0 and 1."
        )

    return vectorizer, classifier, metadata


# --------------------------------------------------
# MESSAGE PREDICTION
# --------------------------------------------------

def predict_message(message: str) -> dict:
    """
    Classify a message as legitimate or suspicious.

    Label mapping:
        0 = Legitimate
        1 = Suspicious

    LinearSVC does not provide predict_proba().
    Therefore, decision_score is returned instead
    of a misleading probability or confidence value.
    """

    if not isinstance(message, str):
        raise TypeError(
            "Message must be a string."
        )

    if not message.strip():
        raise ValueError(
            "Message cannot be empty."
        )

    vectorizer, classifier, metadata = load_model_artifacts()

    # Transform input using training-fitted TF-IDF
    features = vectorizer.transform([message])

    # Predict class
    predicted_label = int(
        classifier.predict(features)[0]
    )

    # Raw signed decision score
    decision_score = float(
        classifier.decision_function(features)[0]
    )

    prediction = (
        "suspicious"
        if predicted_label == 1
        else "legitimate"
    )

    return {
        "module": "message",
        "prediction": prediction,
        "label": predicted_label,
        "model": metadata["model_name"],
        "decision_score": round(decision_score, 6),
        "score_interpretation": (
            "Positive scores indicate the suspicious class; "
            "negative scores indicate the legitimate class. "
            "This is not a probability."
        ),
    }


# --------------------------------------------------
# MANUAL TESTING
# --------------------------------------------------

def main():

    print("=" * 55)
    print("TRUSTSHIELD AI - MESSAGE PREDICTION")
    print("=" * 55)

    test_messages = [
        "Hey, how are you doing today?",

        "Congratulations! You have won a free prize. "
        "Click here to claim your reward.",

        "Your bank account will be blocked. "
        "Send your OTP immediately.",

        "Your appointment is confirmed for tomorrow.",

        "You have received a promotional offer. "
        "Reply STOP to unsubscribe.",
    ]

    for message in test_messages:

        result = predict_message(message)

        print("\nMessage:", message)
        print("Prediction:", result["prediction"])
        print("Label:", result["label"])
        print("Decision score:", result["decision_score"])


if __name__ == "__main__":
    main()
