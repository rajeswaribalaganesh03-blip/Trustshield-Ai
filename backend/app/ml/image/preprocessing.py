
"""
TrustShield AI - Image Preprocessing Pipeline

Labels:
    0 = Real human image
    1 = AI-generated image

Creates reproducible stratified train/validation/test splits
and provides MobileNetV3-compatible preprocessing.
"""

import hashlib
import json
import logging
from pathlib import Path

import pandas as pd
from PIL import Image, UnidentifiedImageError

from sklearn.model_selection import train_test_split

from torchvision import transforms
from torchvision.models import MobileNet_V3_Large_Weights


# --------------------------------------------------
# CONFIGURATION
# --------------------------------------------------

PROJECT_ROOT = Path(__file__).resolve().parents[4]

DATASET_DIR = PROJECT_ROOT / "datasets" / "image"

REAL_DIR = DATASET_DIR / "real"
AI_DIR = DATASET_DIR / "ai_generated"

ARTIFACT_DIR = (
    PROJECT_ROOT
    / "backend"
    / "app"
    / "ml"
    / "image"
    / "artifacts"
)

SPLIT_DIR = ARTIFACT_DIR / "splits"

SPLIT_CSV = SPLIT_DIR / "image_splits.csv"
SUMMARY_JSON = SPLIT_DIR / "preprocessing_summary.json"

IMAGE_SIZE = 224
RANDOM_STATE = 42

REAL_LABEL = 0
AI_LABEL = 1

SUPPORTED_EXTENSIONS = {
    ".jpg", ".jpeg", ".png", ".webp", ".bmp"
}

logging.basicConfig(
    level=logging.INFO,
    format="%(levelname)s: %(message)s"
)

logger = logging.getLogger(__name__)


# --------------------------------------------------
# IMAGE HASHING
# --------------------------------------------------

def calculate_sha256(image_path: Path) -> str:
    """Calculate SHA-256 hash to identify exact duplicates."""

    sha256 = hashlib.sha256()

    with image_path.open("rb") as file:
        for chunk in iter(lambda: file.read(1024 * 1024), b""):
            sha256.update(chunk)

    return sha256.hexdigest()


# --------------------------------------------------
# IMAGE VALIDATION
# --------------------------------------------------

def validate_image(image_path: Path):
    """
    Validate an image and return its dimensions.

    Returns:
        (True, width, height) for valid images.
        (False, None, None) for invalid images.
    """

    try:
        with Image.open(image_path) as image:
            image.verify()

        with Image.open(image_path) as image:
            image.load()
            image = image.convert("RGB")

            width, height = image.size

            if width <= 0 or height <= 0:
                return False, None, None

            return True, width, height

    except (
        UnidentifiedImageError,
        OSError,
        ValueError,
        Image.DecompressionBombError
    ):
        return False, None, None


# --------------------------------------------------
# DATASET COLLECTION
# --------------------------------------------------

def collect_dataset():

    records = []

    invalid_images = []
    duplicate_images = []

    hash_to_label = {}

    class_directories = [
        (REAL_DIR, REAL_LABEL, "real_human"),
        (AI_DIR, AI_LABEL, "ai_generated")
    ]

    for class_dir, label, class_name in class_directories:

        if not class_dir.exists():
            raise FileNotFoundError(
                f"Dataset directory not found: {class_dir}"
            )

        image_paths = sorted(
            path
            for path in class_dir.rglob("*")
            if path.is_file()
            and path.suffix.lower() in SUPPORTED_EXTENSIONS
        )

        logger.info(
            "Scanning %s: %d files",
            class_name,
            len(image_paths)
        )

        for image_path in image_paths:

            valid, width, height = validate_image(image_path)

            if not valid:

                invalid_images.append(str(image_path))
                continue

            image_hash = calculate_sha256(image_path)

            if image_hash in hash_to_label:

                previous = hash_to_label[image_hash]

                if previous["label"] != label:
                    raise ValueError(
                        "Identical image content found with conflicting "
                        f"labels: {image_path} and {previous['path']}"
                    )

                duplicate_images.append(str(image_path))
                continue

            hash_to_label[image_hash] = {
                "label": label,
                "path": str(image_path)
            }

            records.append({
                "filepath": image_path.relative_to(
                    PROJECT_ROOT
                ).as_posix(),

                "label": label,
                "class_name": class_name,
                "sha256": image_hash,
                "width": width,
                "height": height
            })

    if not records:
        raise ValueError("No valid images found in the dataset.")

    dataframe = pd.DataFrame(records)

    class_counts = dataframe["label"].value_counts()

    if set(class_counts.index) != {REAL_LABEL, AI_LABEL}:
        raise ValueError(
            "Both real and AI-generated classes must contain valid images."
        )

    if class_counts.min() < 3:
        raise ValueError(
            "Each class needs at least 3 valid unique images."
        )

    logger.info("Dataset collection completed.")

    logger.info("Valid images: %d", len(dataframe))
    logger.info("Invalid images: %d", len(invalid_images))
    logger.info("Duplicate images removed: %d", len(duplicate_images))

    return dataframe, invalid_images, duplicate_images


# --------------------------------------------------
# STRATIFIED DATA SPLITTING
# --------------------------------------------------

def create_splits(dataframe: pd.DataFrame):

    """
    Split dataset into:
        70% Training
        15% Validation
        15% Testing

    Stratification maintains class balance.
    """

    train_df, temporary_df = train_test_split(
        dataframe,
        test_size=0.30,
        random_state=RANDOM_STATE,
        stratify=dataframe["label"]
    )

    validation_df, test_df = train_test_split(
        temporary_df,
        test_size=0.50,
        random_state=RANDOM_STATE,
        stratify=temporary_df["label"]
    )

    train_df = train_df.copy()
    validation_df = validation_df.copy()
    test_df = test_df.copy()

    train_df["split"] = "train"
    validation_df["split"] = "validation"
    test_df["split"] = "test"

    final_df = pd.concat(
        [train_df, validation_df, test_df],
        ignore_index=True
    )

    final_df = final_df.sample(
        frac=1,
        random_state=RANDOM_STATE
    ).reset_index(drop=True)

    # Confirm that no image hash crosses splits.
    split_counts = final_df.groupby("sha256")["split"].nunique()

    if (split_counts > 1).any():
        raise RuntimeError(
            "Duplicate leakage detected between dataset splits."
        )

    return final_df


# --------------------------------------------------
# MOBILENETV3 PREPROCESSING
# --------------------------------------------------

def build_preprocessing_transform():
    
    
    weights = MobileNet_V3_Large_Weights.DEFAULT
    return weights.transforms()

    """
    Build a consistent transformation for MobileNetV3.

    RGB conversion
    Resize to 224 x 224
    Convert to tensor
    Normalize using pretrained MobileNetV3 statistics
    """
    
# --------------------------------------------------
# SAVE METADATA
# --------------------------------------------------

def save_metadata(
    dataframe,
    invalid_images,
    duplicate_images
):

    SPLIT_DIR.mkdir(
        parents=True,
        exist_ok=True
    )

    dataframe.to_csv(
        SPLIT_CSV,
        index=False
    )

    summary = {

        "project": "TrustShield AI",

        "module": "human_face_ai_image_detection",

        "dataset_path": str(DATASET_DIR),

        "total_valid_unique_images": len(dataframe),

        "invalid_images": len(invalid_images),

        "duplicate_images_removed": len(duplicate_images),

        "image_size": IMAGE_SIZE,

        "color_mode": "RGB",

        "normalization": "MobileNet_V3_Large_Weights.DEFAULT",

        "random_state": RANDOM_STATE,

        "split_ratios": {
            "train": 0.70,
            "validation": 0.15,
            "test": 0.15
        },

        "class_mapping": {
            "0": "real_human",
            "1": "ai_generated"
        },

        "splits": {},

        "invalid_image_paths": invalid_images,

        "duplicate_image_paths": duplicate_images

    }

    for split_name in ["train", "validation", "test"]:

        split_df = dataframe[
            dataframe["split"] == split_name
        ]

        summary["splits"][split_name] = {

            "total": len(split_df),

            "real_human": int(
                (split_df["label"] == REAL_LABEL).sum()
            ),

            "ai_generated": int(
                (split_df["label"] == AI_LABEL).sum()
            )

        }

    with SUMMARY_JSON.open(
        "w",
        encoding="utf-8"
    ) as file:

        json.dump(
            summary,
            file,
            indent=4
        )

    logger.info("Saved split CSV: %s", SPLIT_CSV)
    logger.info("Saved summary: %s", SUMMARY_JSON)

    return summary


# --------------------------------------------------
# MAIN PIPELINE
# --------------------------------------------------

def run_preprocessing():

    logger.info("=" * 55)
    logger.info("TRUSTSHIELD AI - IMAGE PREPROCESSING")
    logger.info("=" * 55)

    dataframe, invalid, duplicates = collect_dataset()

    dataframe = create_splits(dataframe)

    summary = save_metadata(
        dataframe,
        invalid,
        duplicates
    )

    logger.info("")
    logger.info("PREPROCESSING COMPLETED SUCCESSFULLY")
    logger.info("")

    for split_name, details in summary["splits"].items():

        logger.info(
            "%s: %s",
            split_name.upper(),
            details
        )

    logger.info("")
    logger.info("Total images: %d", len(dataframe))

    return dataframe


if __name__ == "__main__":

    run_preprocessing()
