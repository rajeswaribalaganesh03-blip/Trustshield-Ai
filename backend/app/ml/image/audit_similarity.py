
"""
TrustShield AI - Perceptual Similarity Audit

Purpose:
    Detect visually similar images across dataset splits.

Method:
    Perceptual Hashing (pHash) using DCT.

Thresholds:
    <= 8  : Strong similarity candidate
    9-12  : Possible similarity, requires review

This script does not modify the dataset.
"""

import json
import logging

from pathlib import Path
from itertools import combinations

import numpy as np
import pandas as pd

from PIL import Image, ImageOps
from scipy.fftpack import dct


# --------------------------------------------------
# CONFIGURATION
# --------------------------------------------------

PROJECT_ROOT = Path(__file__).resolve().parents[4]

IMAGE_DIR = PROJECT_ROOT / "backend" / "app" / "ml" / "image"

SPLIT_FILE = (
    IMAGE_DIR / "artifacts" / "splits" / "image_splits.csv"
)

OUTPUT_DIR = IMAGE_DIR / "artifacts" / "similarity_audit"

CSV_OUTPUT = OUTPUT_DIR / "similarity_matches.csv"

JSON_OUTPUT = OUTPUT_DIR / "similarity_summary.json"

HASH_SIZE = 8
IMAGE_SIZE = 32

STRONG_THRESHOLD = 8
REVIEW_THRESHOLD = 12

QUERY_BATCH_SIZE = 128

SUPPORTED_SPLITS = [
    "train",
    "validation",
    "test"
]

# Precomputed byte lookup table for Hamming distance.
BIT_COUNT = np.array(
    [bin(i).count("1") for i in range(256)],
    dtype=np.uint8
)

logging.basicConfig(
    level=logging.INFO,
    format="%(levelname)s: %(message)s"
)

logger = logging.getLogger(__name__)


# --------------------------------------------------
# PERCEPTUAL HASH
# --------------------------------------------------

def calculate_phash(image_path):

    try:

        with Image.open(image_path) as image:

            image = ImageOps.exif_transpose(image)

            image = image.convert("L")

            image = image.resize(
                (IMAGE_SIZE, IMAGE_SIZE),
                Image.Resampling.LANCZOS
            )

            pixels = np.asarray(
                image,
                dtype=np.float64
            )

        transformed = dct(
            dct(pixels, axis=0, norm="ortho"),
            axis=1,
            norm="ortho"
        )

        low_frequency = transformed[
            :HASH_SIZE,
            :HASH_SIZE
        ].flatten()

        median = np.median(low_frequency[1:])

        bits = low_frequency > median

        hash_value = 0

        for bit in bits:
            hash_value = (hash_value << 1) | int(bit)

        return np.uint64(hash_value)

    except Exception as error:

        logger.warning(
            "Could not hash %s: %s",
            image_path,
            error
        )

        return None


# --------------------------------------------------
# LOAD DATASET HASHES
# --------------------------------------------------

def load_dataset_hashes():

    if not SPLIT_FILE.exists():

        raise FileNotFoundError(
            f"Split file not found: {SPLIT_FILE}"
        )

    dataframe = pd.read_csv(SPLIT_FILE)

    required_columns = {
        "filepath",
        "label",
        "split"
    }

    if not required_columns.issubset(dataframe.columns):

        raise ValueError(
            "Required columns missing from split CSV."
        )

    records = []

    failed = 0

    logger.info(
        "Calculating perceptual hashes for %d images...",
        len(dataframe)
    )

    for index, row in dataframe.iterrows():

        image_path = PROJECT_ROOT / row["filepath"]

        image_hash = calculate_phash(image_path)

        if image_hash is None:

            failed += 1
            continue

        records.append({

            "filepath": str(row["filepath"]),

            "label": int(row["label"]),

            "class_name": str(row["class_name"]),

            "split": str(row["split"]),

            "phash": image_hash

        })

        if (index + 1) % 1000 == 0:

            logger.info(
                "Processed %d/%d images",
                index + 1,
                len(dataframe)
            )

    logger.info(
        "Hash generation completed. Failed: %d",
        failed
    )

    if not records:

        raise RuntimeError(
            "No perceptual hashes could be generated."
        )

    return records, failed


# --------------------------------------------------
# HAMMING DISTANCE
# --------------------------------------------------

def calculate_hamming_matrix(
    query_hashes,
    reference_hashes
):

    xor_values = np.bitwise_xor(
        query_hashes[:, None],
        reference_hashes[None, :]
    )

    bytes_array = xor_values.view(np.uint8).reshape(
        len(query_hashes),
        len(reference_hashes),
        8
    )

    distances = BIT_COUNT[bytes_array].sum(
        axis=2,
        dtype=np.uint16
    )

    return distances


# --------------------------------------------------
# CROSS-SPLIT COMPARISON
# --------------------------------------------------

def compare_splits(
    query_records,
    reference_records,
    query_split,
    reference_split
):

    query_hashes = np.array(
        [record["phash"] for record in query_records],
        dtype=np.uint64
    )

    reference_hashes = np.array(
        [record["phash"] for record in reference_records],
        dtype=np.uint64
    )

    matches = []

    logger.info(
        "Comparing %s against %s...",
        query_split,
        reference_split
    )

    for start in range(
        0,
        len(query_hashes),
        QUERY_BATCH_SIZE
    ):

        end = min(
            start + QUERY_BATCH_SIZE,
            len(query_hashes)
        )

        distances = calculate_hamming_matrix(
            query_hashes[start:end],
            reference_hashes
        )

        query_indices, reference_indices = np.where(
            distances <= REVIEW_THRESHOLD
        )

        for qi, ri in zip(
            query_indices,
            reference_indices
        ):

            query_record = query_records[start + qi]

            reference_record = reference_records[ri]

            distance = int(
                distances[qi, ri]
            )

            matches.append({

                "query_split": query_split,

                "reference_split": reference_split,

                "query_path": query_record["filepath"],

                "reference_path": reference_record["filepath"],

                "query_label": query_record["label"],

                "reference_label": reference_record["label"],

                "same_class": (
                    query_record["label"]
                    == reference_record["label"]
                ),

                "hamming_distance": distance,

                "similarity_category": (
                    "strong_candidate"
                    if distance <= STRONG_THRESHOLD
                    else "review_candidate"
                )

            })

        logger.info(
            "%s vs %s: %d/%d completed",
            query_split,
            reference_split,
            end,
            len(query_hashes)
        )

    return matches


# --------------------------------------------------
# MAIN AUDIT
# --------------------------------------------------

def run_similarity_audit():

    OUTPUT_DIR.mkdir(
        parents=True,
        exist_ok=True
    )

    logger.info("=" * 60)

    logger.info(
        "TRUSTSHIELD AI - PERCEPTUAL SIMILARITY AUDIT"
    )

    logger.info("=" * 60)

    records, failed = load_dataset_hashes()

    split_records = {

        split: [
            record
            for record in records
            if record["split"] == split
        ]

        for split in SUPPORTED_SPLITS

    }

    for split, items in split_records.items():

        logger.info(
            "%s images: %d",
            split,
            len(items)
        )

    all_matches = []

    # Compare each pair of different splits.

    for split_a, split_b in combinations(
        SUPPORTED_SPLITS,
        2
    ):

        matches = compare_splits(
            query_records=split_records[split_a],
            reference_records=split_records[split_b],
            query_split=split_a,
            reference_split=split_b
        )

        all_matches.extend(matches)

    matches_df = pd.DataFrame(all_matches)

    if matches_df.empty:

        matches_df = pd.DataFrame(columns=[
            "query_split",
            "reference_split",
            "query_path",
            "reference_path",
            "query_label",
            "reference_label",
            "same_class",
            "hamming_distance",
            "similarity_category"
        ])

    matches_df = matches_df.sort_values(
        "hamming_distance"
    )

    matches_df.to_csv(
        CSV_OUTPUT,
        index=False
    )

    strong_matches = matches_df[
        matches_df["hamming_distance"] <= STRONG_THRESHOLD
    ]

    review_matches = matches_df[
        (matches_df["hamming_distance"] > STRONG_THRESHOLD)
        & (matches_df["hamming_distance"] <= REVIEW_THRESHOLD)
    ]

    summary = {

        "project": "TrustShield AI",

        "audit": "cross_split_perceptual_similarity",

        "method": "64-bit perceptual hash using DCT",

        "total_hashed_images": len(records),

        "failed_images": failed,

        "strong_threshold": STRONG_THRESHOLD,

        "review_threshold": REVIEW_THRESHOLD,

        "strong_similarity_candidates": len(strong_matches),

        "review_similarity_candidates": len(review_matches),

        "total_similarity_candidates": len(matches_df),

        "split_comparisons": {},

        "note": (
            "Perceptual similarity candidates require manual verification. "
            "A low Hamming distance does not prove duplicate leakage."
        )

    }

    for (split_a, split_b), group in matches_df.groupby(
        ["query_split", "reference_split"]
    ):

        summary["split_comparisons"][
            f"{split_a}_vs_{split_b}"
        ] = {

            "total_candidates": len(group),

            "strong_candidates": int(
                (group["hamming_distance"] <= STRONG_THRESHOLD).sum()
            ),

            "review_candidates": int(
                (
                    group["hamming_distance"] > STRONG_THRESHOLD
                ).sum()
            )

        }

    with JSON_OUTPUT.open(
        "w",
        encoding="utf-8"
    ) as file:

        json.dump(
            summary,
            file,
            indent=4
        )

    logger.info("")
    logger.info("=" * 60)

    logger.info(
        "SIMILARITY AUDIT COMPLETED"
    )

    logger.info(
        "Strong candidates (distance <= %d): %d",
        STRONG_THRESHOLD,
        len(strong_matches)
    )

    logger.info(
        "Review candidates (distance 9-12): %d",
        len(review_matches)
    )

    logger.info(
        "Total candidates: %d",
        len(matches_df)
    )

    logger.info("CSV: %s", CSV_OUTPUT)

    logger.info("JSON: %s", JSON_OUTPUT)

    logger.info("=" * 60)


if __name__ == "__main__":

    run_similarity_audit()
