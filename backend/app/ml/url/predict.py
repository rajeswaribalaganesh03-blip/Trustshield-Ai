
from pathlib import Path
from functools import lru_cache
import json

import joblib
import pandas as pd

from app.ml.url.feature_extraction import (
    extract_url_features,
    FEATURE_COLUMNS,
)


# --------------------------------------------------
# PATHS
# --------------------------------------------------

MODULE_DIR = Path(__file__).resolve().parent

MODEL_DIR = MODULE_DIR / "artifacts" / "model"

MODEL_PATH = MODEL_DIR / "url_classifier.joblib"

METADATA_PATH = MODEL_DIR / "model_metadata.json"


# --------------------------------------------------
# LOAD MODEL
# --------------------------------------------------

@lru_cache(maxsize=1)
def load_model_artifacts():

    for path in [MODEL_PATH, METADATA_PATH]:

        if not path.exists():
            raise FileNotFoundError(
                f"Model artifact not found: {path}"
            )

    model = joblib.load(MODEL_PATH)

    with open(
        METADATA_PATH,
        "r",
        encoding="utf-8",
    ) as file:
        metadata = json.load(file)

    if metadata.get("model_name") != "random_forest":
        raise ValueError(
            "Unexpected model. Expected Random Forest."
        )

    if metadata.get("features") != FEATURE_COLUMNS:
        raise ValueError(
            "Feature configuration does not match trained model."
        )

    if set(model.classes_) != {0, 1}:
        raise ValueError(
            "Unexpected model classes."
        )

    return model, metadata


# --------------------------------------------------
# URL PREDICTION
# --------------------------------------------------

def predict_url(url: str) -> dict:
    """
    Predict whether a URL is phishing or legitimate.

    Label mapping:
        0 = Phishing
        1 = Legitimate

    Uses URL-only features.
    Does not visit or connect to the website.

    The phishing score is the Random Forest's
    estimated class probability, not a calibrated
    real-world risk probability.
    """

    if not isinstance(url, str):
        raise TypeError(
            "URL must be a string."
        )

    if not url.strip():
        raise ValueError(
            "URL cannot be empty."
        )

    model, metadata = load_model_artifacts()

    # Extract exactly the same features used during training
    features = extract_url_features(url)

    # Maintain the exact feature order
    input_features = pd.DataFrame(
        [features],
        columns=FEATURE_COLUMNS,
    )

    # Predict class
    predicted_label = int(
        model.predict(input_features)[0]
    )

    # Get model-estimated class probabilities
    probabilities = model.predict_proba(input_features)[0]

    phishing_index = list(model.classes_).index(0)

    phishing_score = float(
        probabilities[phishing_index]
    )

    prediction = (
        "phishing"
        if predicted_label == 0
        else "legitimate"
    )

    return {
        "module": "url",
        "input_url": url,
        "prediction": prediction,
        "label": predicted_label,
        "phishing_score": round(phishing_score, 6),
        "phishing_score_percentage": round(
            phishing_score * 100, 2
        ),
        "model": metadata["model_name"],
        "feature_count": len(FEATURE_COLUMNS),
        "website_accessed": False,
        "score_note": (
            "Random Forest model-estimated probability; "
            "not a calibrated real-world risk probability."
        ),
    }


# --------------------------------------------------
# MANUAL TESTING
# --------------------------------------------------

def main():

    print("=" * 55)
    print("TRUSTSHIELD AI - URL PREDICTION")
    print("=" * 55)

    test_urls = [
        "https://www.google.com",

        "https://www.microsoft.com",

        "http://192.168.1.1/login",

        "http://paypal-security-verification.example/login",

        "https://example.com/account/login?user=test&id=123",

        "http://secure-login-account.example/verify",
    ]

    for url in test_urls:

        print("\n" + "-" * 55)

        print("URL:", url)

        try:

            result = predict_url(url)

            print("Prediction:", result["prediction"])

            print("Label:", result["label"])

            print(
                "Phishing score:",
                result["phishing_score_percentage"],
                "%"
            )

            print("Model:", result["model"])

            print(
                "Website accessed:",
                result["website_accessed"]
            )

        except (ValueError, TypeError) as error:

            print("Prediction error:", error)

    print("\nURL PREDICTION TEST COMPLETED.")


if __name__ == "__main__":
    main()
