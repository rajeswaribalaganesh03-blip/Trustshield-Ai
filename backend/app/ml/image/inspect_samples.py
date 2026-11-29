
from pathlib import Path

import pandas as pd
import matplotlib.pyplot as plt
from PIL import Image

# Project paths
PROJECT_ROOT = Path(__file__).resolve().parents[4]

SPLIT_FILE = (
    PROJECT_ROOT
    / "backend/app/ml/image/artifacts/splits/image_splits.csv"
)

OUTPUT_DIR = (
    PROJECT_ROOT
    / "backend/app/ml/image/artifacts/evaluation"
)

OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

# Load dataset metadata
df = pd.read_csv(SPLIT_FILE)

print("TOTAL IMAGES:", len(df))
print("\nCLASS DISTRIBUTION:")
print(df["class_name"].value_counts())

# Sample images from every split and class
samples = []

for split in ["train", "validation", "test"]:
    for label in ["real_human", "ai_generated"]:

        subset = df[
            (df["split"] == split)
            & (df["class_name"] == label)
        ]

        selected = subset.sample(
            n=min(3, len(subset)),
            random_state=42
        )

        for _, row in selected.iterrows():
            image_path = PROJECT_ROOT / row["filepath"]

            if image_path.exists():
                samples.append({
                    "path": image_path,
                    "label": label,
                    "split": split,
                    "filename": image_path.name
                })
            else:
                print("MISSING:", image_path)

# Create visual comparison
fig, axes = plt.subplots(
    6, 3,
    figsize=(13, 22)
)

for ax, item in zip(axes.flat, samples):

    try:
        with Image.open(item["path"]) as img:
            original_size = img.size
            img = img.convert("RGB")

            ax.imshow(img)

        ax.set_title(
            f'{item["label"]} | {item["split"]}\n'
            f'{item["filename"]}\n'
            f'Original: {original_size}',
            fontsize=8
        )

    except Exception as error:
        ax.set_title(f"ERROR: {error}")

    ax.axis("off")

for ax in axes.flat[len(samples):]:
    ax.axis("off")

plt.tight_layout()

output = OUTPUT_DIR / "actual_image_review.jpg"

plt.savefig(
    output,
    dpi=120,
    bbox_inches="tight"
)

plt.close()

print("\nIMAGE REVIEW SAVED:")
print(output)
