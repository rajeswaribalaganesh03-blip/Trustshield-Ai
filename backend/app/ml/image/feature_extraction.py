
"""
TrustShield AI - MobileNetV3 Feature Extraction

Extracts 960-dimensional image embeddings using
pretrained MobileNetV3 Large.

The backbone remains frozen.
Execution is CPU-compatible.
"""

import json
import logging

from pathlib import Path

import numpy as np
import pandas as pd
import torch

from PIL import Image, UnidentifiedImageError

from torch import nn
from torch.utils.data import Dataset, DataLoader

from torchvision.models import (
    mobilenet_v3_large,
    MobileNet_V3_Large_Weights
)

from app.ml.image.preprocessing import (
    build_preprocessing_transform
)


# --------------------------------------------------
# CONFIGURATION
# --------------------------------------------------

PROJECT_ROOT = Path(__file__).resolve().parents[4]

IMAGE_MODULE_DIR = PROJECT_ROOT / "backend" / "app" / "ml" / "image"

SPLIT_CSV = (
    IMAGE_MODULE_DIR
    / "artifacts"
    / "splits"
    / "image_splits.csv"
)

EMBEDDING_DIR = (
    IMAGE_MODULE_DIR
    / "artifacts"
    / "embeddings"
)

MODEL_NAME = "mobilenet_v3_large"

BATCH_SIZE = 32
NUM_WORKERS = 0

DEVICE = torch.device("cpu")

EXPECTED_FEATURE_DIM = 960

logging.basicConfig(
    level=logging.INFO,
    format="%(levelname)s: %(message)s"
)

logger = logging.getLogger(__name__)


# --------------------------------------------------
# REPRODUCIBILITY
# --------------------------------------------------

def set_seed(seed=42):

    torch.manual_seed(seed)
    np.random.seed(seed)


# --------------------------------------------------
# DATASET
# --------------------------------------------------

class ImageEmbeddingDataset(Dataset):

    def __init__(self, dataframe, transform):

        self.dataframe = dataframe.reset_index(drop=True)
        self.transform = transform

    def __len__(self):

        return len(self.dataframe)

    def __getitem__(self, index):

        row = self.dataframe.iloc[index]

        image_path = PROJECT_ROOT / row["filepath"]

        try:

            with Image.open(image_path) as image:

                image = image.convert("RGB")

                image_tensor = self.transform(image)

        except (
            OSError,
            ValueError,
            UnidentifiedImageError
        ) as error:

            raise RuntimeError(
                f"Failed to process image: {image_path}"
            ) from error

        label = int(row["label"])

        return (
            image_tensor,
            label,
            str(row["filepath"])
        )


# --------------------------------------------------
# LOAD PRETRAINED MOBILENETV3
# --------------------------------------------------

def load_feature_extractor():

    logger.info("Loading pretrained MobileNetV3 Large...")

    weights = MobileNet_V3_Large_Weights.DEFAULT

    model = mobilenet_v3_large(
        weights=weights
    )

    # Remove the final classification head.
    # The remaining network produces 960-dimensional features.
    model.classifier = nn.Identity()

    # Freeze every parameter.
    for parameter in model.parameters():

        parameter.requires_grad = False

    model = model.to(DEVICE)

    model.eval()

    logger.info("Model loaded successfully.")
    logger.info("Device: %s", DEVICE)
    logger.info("Feature dimension: %d", EXPECTED_FEATURE_DIM)
    logger.info("All model parameters frozen.")

    return model, weights


# --------------------------------------------------
# FEATURE EXTRACTION
# --------------------------------------------------

def extract_split_features(
    model,
    dataframe,
    transform,
    split_name
):

    logger.info(
        "Starting feature extraction for %s...",
        split_name.upper()
    )

    dataset = ImageEmbeddingDataset(
        dataframe=dataframe,
        transform=transform
    )

    loader = DataLoader(
        dataset,
        batch_size=BATCH_SIZE,
        shuffle=False,
        num_workers=NUM_WORKERS,
        pin_memory=False
    )

    feature_batches = []
    label_batches = []
    all_paths = []

    total_batches = len(loader)

    with torch.inference_mode():

        for batch_index, (images, labels, paths) in enumerate(loader):

            images = images.to(DEVICE)

            features = model(images)

            if features.ndim != 2:
                raise RuntimeError(
                    f"Unexpected feature shape: {features.shape}"
                )

            if features.shape[1] != EXPECTED_FEATURE_DIM:

                raise RuntimeError(
                    f"Expected {EXPECTED_FEATURE_DIM} features, "
                    f"received {features.shape[1]}"
                )

            feature_batches.append(
                features.cpu().numpy().astype(np.float32)
            )

            label_batches.append(
                labels.numpy().astype(np.int64)
            )

            all_paths.extend(paths)

            if (
                (batch_index + 1) % 20 == 0
                or batch_index + 1 == total_batches
            ):

                logger.info(
                    "%s: Batch %d/%d completed",
                    split_name,
                    batch_index + 1,
                    total_batches
                )

    features_array = np.concatenate(
        feature_batches,
        axis=0
    )

    labels_array = np.concatenate(
        label_batches,
        axis=0
    )

    if len(features_array) != len(dataframe):

        raise RuntimeError(
            f"Feature count mismatch for {split_name}"
        )

    return features_array, labels_array, all_paths


# --------------------------------------------------
# SAVE EMBEDDINGS
# --------------------------------------------------

def save_embeddings(
    features,
    labels,
    paths,
    split_name
):

    output_path = (
        EMBEDDING_DIR
        / f"{split_name}_embeddings.npz"
    )

    np.savez_compressed(
        output_path,
        features=features,
        labels=labels,
        paths=np.asarray(paths)
    )

    logger.info(
        "Saved %s embeddings: %s",
        split_name,
        output_path
    )

    logger.info(
        "Embedding shape: %s",
        features.shape
    )


# --------------------------------------------------
# MAIN PIPELINE
# --------------------------------------------------

def run_feature_extraction():

    set_seed(42)

    logger.info("=" * 60)
    logger.info("TRUSTSHIELD AI - FEATURE EXTRACTION")
    logger.info("=" * 60)

    if not SPLIT_CSV.exists():

        raise FileNotFoundError(
            f"Split CSV not found: {SPLIT_CSV}. "
            "Run preprocessing first."
        )

    EMBEDDING_DIR.mkdir(
        parents=True,
        exist_ok=True
    )

    dataframe = pd.read_csv(SPLIT_CSV)

    required_columns = {
        "filepath",
        "label",
        "split"
    }

    if not required_columns.issubset(dataframe.columns):

        raise ValueError(
            f"Missing required columns: "
            f"{required_columns - set(dataframe.columns)}"
        )

    if dataframe.empty:

        raise ValueError("Split CSV is empty.")

    if not set(dataframe["label"].unique()).issubset({0, 1}):

        raise ValueError("Unexpected class labels.")

    model, weights = load_feature_extractor()

    transform = build_preprocessing_transform()

    metadata = {

        "model": MODEL_NAME,

        "weights": str(weights),

        "device": str(DEVICE),

        "feature_dimension": EXPECTED_FEATURE_DIM,

        "batch_size": BATCH_SIZE,

        "image_size": 224,

        "normalization": "MobileNetV3 pretrained weights",

        "class_mapping": {
            "0": "real_human",
            "1": "ai_generated"
        },

        "splits": {}

    }

    for split_name in [
        "train",
        "validation",
        "test"
    ]:

        split_df = dataframe[
            dataframe["split"] == split_name
        ].copy()

        if split_df.empty:

            raise ValueError(
                f"No images found for split: {split_name}"
            )

        features, labels, paths = extract_split_features(
            model=model,
            dataframe=split_df,
            transform=transform,
            split_name=split_name
        )

        save_embeddings(
            features=features,
            labels=labels,
            paths=paths,
            split_name=split_name
        )

        metadata["splits"][split_name] = {

            "total_images": len(labels),

            "feature_shape": list(features.shape),

            "real_human": int((labels == 0).sum()),

            "ai_generated": int((labels == 1).sum())

        }

        del features, labels, paths

    metadata_path = (
        EMBEDDING_DIR
        / "feature_extraction_metadata.json"
    )

    with metadata_path.open(
        "w",
        encoding="utf-8"
    ) as file:

        json.dump(
            metadata,
            file,
            indent=4
        )

    logger.info("=" * 60)
    logger.info("FEATURE EXTRACTION COMPLETED")
    logger.info("=" * 60)

    for split_name, details in metadata["splits"].items():

        logger.info(
            "%s: %s",
            split_name.upper(),
            details
        )

    logger.info("Metadata saved: %s", metadata_path)


if __name__ == "__main__":

    run_feature_extraction()
