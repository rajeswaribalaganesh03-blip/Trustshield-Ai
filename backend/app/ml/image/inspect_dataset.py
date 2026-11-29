
import json
import hashlib
from pathlib import Path
from collections import Counter

from PIL import Image, UnidentifiedImageError


# =====================================================
# PROJECT PATHS
# =====================================================

# File location:
# backend/app/ml/image/inspect_dataset.py

PROJECT_ROOT = Path(__file__).resolve().parents[4]

DATASET_DIR = PROJECT_ROOT / "datasets" / "image"

EXPECTED_CLASSES = ["real", "ai_generated"]

IMAGE_EXTENSIONS = {
    ".jpg",
    ".jpeg",
    ".png",
    ".webp",
    ".bmp"
}


# =====================================================
# DUPLICATE DETECTION
# =====================================================

def calculate_hash(file_path):

    sha256 = hashlib.sha256()

    with open(file_path, "rb") as file:
        for chunk in iter(
            lambda: file.read(1024 * 1024), b""
        ):
            sha256.update(chunk)

    return sha256.hexdigest()


# =====================================================
# IMAGE DATASET INSPECTION
# =====================================================

def inspect_dataset():

    print("=" * 65)
    print("TRUSTSHIELD AI - IMAGE DATASET INSPECTION")
    print("=" * 65)

    print("\nProject directory:", PROJECT_ROOT)
    print("Dataset directory:", DATASET_DIR)

    if not DATASET_DIR.exists():
        raise FileNotFoundError(
            f"Dataset not found: {DATASET_DIR}"
        )

    report = {
        "dataset_path": str(DATASET_DIR),
        "classes": {},
        "total_images": 0,
        "total_valid": 0,
        "total_corrupted": 0,
        "image_formats": {},
        "image_dimensions": {},
        "duplicate_groups": [],
        "cross_class_duplicates": []
    }

    all_hashes = {}
    all_formats = Counter()
    all_dimensions = Counter()

    # =================================================
    # INSPECT EACH CLASS
    # =================================================

    for class_name in EXPECTED_CLASSES:

        class_dir = DATASET_DIR / class_name

        print("\n" + "-" * 65)
        print("INSPECTING CLASS:", class_name)
        print("-" * 65)

        if not class_dir.is_dir():

            print("WARNING: Class folder not found!")

            report["classes"][class_name] = {
                "folder_exists": False,
                "total_images": 0,
                "valid_images": 0,
                "corrupted_images": 0
            }

            continue

        image_files = [
            path for path in class_dir.rglob("*")
            if path.is_file()
            and path.suffix.lower() in IMAGE_EXTENSIONS
        ]

        total_count = len(image_files)
        valid_count = 0
        corrupted_count = 0

        class_dimensions = Counter()

        print("Total image files:", total_count)

        # ---------------------------------------------
        # INSPECT INDIVIDUAL IMAGES
        # ---------------------------------------------

        for image_path in image_files:

            report["total_images"] += 1

            all_formats[image_path.suffix.lower()] += 1

            try:

                # Verify image integrity
                with Image.open(image_path) as img:
                    img.verify()

                # Reopen image to read properties
                with Image.open(image_path) as img:

                    width, height = img.size
                    image_format = img.format

                if width <= 0 or height <= 0:
                    raise ValueError("Invalid dimensions")

                valid_count += 1

                dimension = f"{width}x{height}"

                class_dimensions[dimension] += 1
                all_dimensions[dimension] += 1

                # Calculate exact image hash
                file_hash = calculate_hash(image_path)

                relative_path = str(
                    image_path.relative_to(DATASET_DIR)
                )

                all_hashes.setdefault(
                    file_hash, []
                ).append({
                    "path": relative_path,
                    "class": class_name
                })

            except (
                OSError,
                ValueError,
                UnidentifiedImageError
            ) as error:

                corrupted_count += 1

                print(
                    f"CORRUPTED: {image_path} | {error}"
                )

        report["classes"][class_name] = {
            "folder_exists": True,
            "total_images": total_count,
            "valid_images": valid_count,
            "corrupted_images": corrupted_count,
            "dimensions": dict(class_dimensions)
        }

        report["total_valid"] += valid_count
        report["total_corrupted"] += corrupted_count

        print("Valid images:", valid_count)
        print("Corrupted images:", corrupted_count)

        print(
            "Image dimensions:",
            dict(class_dimensions)
        )

    # =================================================
    # DUPLICATE IMAGE DETECTION
    # =================================================

    duplicate_groups = [
        images
        for images in all_hashes.values()
        if len(images) > 1
    ]

    cross_class_duplicates = [
        group for group in duplicate_groups
        if len({item["class"] for item in group}) > 1
    ]

    report["duplicate_groups"] = duplicate_groups

    report["cross_class_duplicates"] = (
        cross_class_duplicates
    )

    report["duplicate_group_count"] = len(
        duplicate_groups
    )

    report["duplicate_extra_files"] = sum(
        len(group) - 1
        for group in duplicate_groups
    )

    # =================================================
    # FINAL SUMMARY
    # =================================================

    report["image_formats"] = dict(all_formats)

    report["image_dimensions"] = dict(
        all_dimensions
    )

    print("\n" + "=" * 65)
    print("FINAL DATASET INSPECTION SUMMARY")
    print("=" * 65)

    print("Total images:", report["total_images"])

    print("Valid images:", report["total_valid"])

    print("Corrupted images:", report["total_corrupted"])

    print("\nCLASS DISTRIBUTION")

    for class_name, details in report["classes"].items():

        print(
            f"{class_name}: "
            f"{details['valid_images']} valid images"
        )

    print("\nIMAGE FORMATS")
    print(report["image_formats"])

    print("\nIMAGE DIMENSIONS")
    print(report["image_dimensions"])

    print("\nDUPLICATE ANALYSIS")

    print(
        "Duplicate groups:",
        report["duplicate_group_count"]
    )

    print(
        "Extra duplicate files:",
        report["duplicate_extra_files"]
    )

    print(
        "Cross-class duplicate groups:",
        len(cross_class_duplicates)
    )

    # =================================================
    # SAVE JSON REPORT
    # =================================================

    report_path = (
        Path(__file__).resolve().parent
        / "dataset_inspection_report.json"
    )

    with open(
        report_path,
        "w",
        encoding="utf-8"
    ) as file:

        json.dump(
            report,
            file,
            indent=4
        )

    print("\nInspection report saved:")
    print(report_path)

    print("\nDATASET INSPECTION COMPLETED")


if __name__ == "__main__":
    inspect_dataset()
