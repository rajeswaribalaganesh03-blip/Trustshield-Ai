
"""
TrustShield AI - Profile Image Prediction

Predicts whether an image is:
    0 = Real human
    1 = AI-generated

Architecture:
    MobileNetV3 Large + Scikit-learn classifier

CPU inference.
"""

import argparse
import json
import logging

from pathlib import Path

import joblib
import torch

from PIL import Image, UnidentifiedImageError

from torch import nn

from torchvision.models import (
    mobilenet_v3_large,
    MobileNet_V3_Large_Weights
)


# --------------------------------------------------
# CONFIGURATION
# --------------------------------------------------

PROJECT_ROOT = Path(__file__).resolve().parents[4]

IMAGE_MODULE_DIR = (
    PROJECT_ROOT / "backend" / "app" / "ml" / "image"
)

MODEL_DIR = IMAGE_MODULE_DIR / "artifacts" / "model"

MODEL_FILE = MODEL_DIR / "image_classifier.joblib"

METADATA_FILE = MODEL_DIR / "classifier_metadata.json"

DEVICE = torch.device("cpu")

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
# LOAD CLASSIFIER
# --------------------------------------------------

def load_classifier():

    if not MODEL_FILE.exists():
        raise FileNotFoundError(
            f"Classifier not found: {MODEL_FILE}"
        )

    if not METADATA_FILE.exists():
        raise FileNotFoundError(
            f"Metadata not found: {METADATA_FILE}"
        )

    classifier = joblib.load(MODEL_FILE)

    with METADATA_FILE.open(
        "r",
        encoding="utf-8"
    ) as file:

        metadata = json.load(file)

    if metadata.get("feature_dimension") != 960:
        raise ValueError(
            "Unexpected classifier feature dimension."
        )

    if not hasattr(classifier, "predict_proba"):
        raise TypeError(
            "Classifier does not support probability prediction."
        )

    return classifier, metadata


# --------------------------------------------------
# LOAD FEATURE EXTRACTOR
# --------------------------------------------------

def load_feature_extractor():

    logger.info("Loading MobileNetV3 Large...")

    weights = MobileNet_V3_Large_Weights.DEFAULT

    model = mobilenet_v3_large(
        weights=weights
    )

    # Remove classification head.
    model.classifier = nn.Identity()

    for parameter in model.parameters():
        parameter.requires_grad = False

    model = model.to(DEVICE)

    model.eval()

    transform = weights.transforms()

    logger.info("MobileNetV3 loaded successfully.")

    return model, transform


# --------------------------------------------------
# VALIDATE IMAGE
# --------------------------------------------------

def load_image(image_path):

    image_path = Path(image_path)

    if not image_path.exists():
        raise FileNotFoundError(
            f"Image not found: {image_path}"
        )

    if not image_path.is_file():
        raise ValueError(
            "Provided path is not a file."
        )

    try:

        with Image.open(image_path) as image:

            image.load()

            image = image.convert("RGB")

            return image.copy()

    except (
        OSError,
        ValueError,
        UnidentifiedImageError
    ) as error:

        raise ValueError(
            f"Invalid or unsupported image: {error}"
        ) from error


# --------------------------------------------------
# PREDICTION
# --------------------------------------------------

def predict_image(
    image_path,
    classifier=None,
    feature_extractor=None,
    transform=None
):

    """
    Predict a single image.

    Reusable function for FastAPI integration.
    """

    if classifier is None:
        classifier, _ = load_classifier()

    if feature_extractor is None or transform is None:
        feature_extractor, transform = load_feature_extractor()

    image = load_image(image_path)

    image_tensor = transform(image).unsqueeze(0)

    with torch.inference_mode():

        features = feature_extractor(
            image_tensor.to(DEVICE)
        )

    feature_array = features.cpu().numpy()

    if feature_array.shape != (1, 960):
        raise RuntimeError(
            f"Unexpected feature shape: {feature_array.shape}"
        )

    probabilities = classifier.predict_proba(
        feature_array
    )[0]

    classes = classifier.classes_

    class_probabilities = {}

    for index, class_id in enumerate(classes):

        class_id = int(class_id)

        class_name = CLASS_MAPPING[class_id]

        class_probabilities[class_name] = float(
            probabilities[index]
        )

    predicted_label = int(
        classifier.predict(feature_array)[0]
    )

    prediction = CLASS_MAPPING[predicted_label]

    confidence = class_probabilities[prediction]

    result = {

        "module": "profile_image",

        "prediction": prediction,

        "label": predicted_label,

        "confidence": round(
            float(confidence),
            4
        ),

        "class_probabilities": {

            "real_human": round(
                class_probabilities["real_human"],
                4
            ),

            "ai_generated": round(
                class_probabilities["ai_generated"],
                4
            )

        },

        "model": "mobilenetv3_classifier",

        "warning": (
            "Model confidence is not a calibrated fraud probability. "
            "Predictions require external validation."
        )

    }

    return result


# --------------------------------------------------
# COMMAND LINE INTERFACE
# --------------------------------------------------

def main():

    parser = argparse.ArgumentParser(
        description="TrustShield AI - Image Detection"
    )

    parser.add_argument(
        "--image",
        required=True,
        help="Path to image for prediction"
    )

    args = parser.parse_args()

    classifier, metadata = load_classifier()

    feature_extractor, transform = load_feature_extractor()

    result = predict_image(
        image_path=args.image,
        classifier=classifier,
        feature_extractor=feature_extractor,
        transform=transform
    )

    print("\nTRUSTSHIELD AI - IMAGE PREDICTION")

    print(
        json.dumps(
            result,
            indent=4
        )
    )


if __name__ == "__main__":

    main()
