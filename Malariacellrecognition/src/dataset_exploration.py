
import os
import json
from collections import Counter
from pathlib import Path

import numpy as np
import matplotlib.pyplot as plt
from PIL import Image, UnidentifiedImageError


# =====================================================
# 1. DEFINE PROJECT AND DATASET PATHS
# =====================================================

PROJECT_ROOT = Path(__file__).resolve().parent.parent

DATASET_PATH = PROJECT_ROOT / "cell_images"

RESULTS_PATH = PROJECT_ROOT / "results" / "dataset"

# Create results directory automatically
RESULTS_PATH.mkdir(parents=True, exist_ok=True)


# =====================================================
# 2. DEFINE DATASET CLASSES
# =====================================================

CLASSES = ["Parasitized", "Uninfected"]

VALID_EXTENSIONS = (".jpg", ".jpeg", ".png", ".bmp", ".tif", ".tiff")


# =====================================================
# 3. VERIFY DATASET DIRECTORY
# =====================================================

if not DATASET_PATH.exists():
    raise FileNotFoundError(
        f"Dataset folder not found: {DATASET_PATH}"
    )

for class_name in CLASSES:

    class_path = DATASET_PATH / class_name

    if not class_path.exists():
        raise FileNotFoundError(
            f"Class folder not found: {class_path}"
        )


# =====================================================
# 4. EXPLORE DATASET
# =====================================================

dataset_summary = {}

all_dimensions = []
all_formats = []
all_modes = []

corrupted_images = []

print("\n========== MALARIA DATASET EXPLORATION ==========\n")


for class_name in CLASSES:

    class_path = DATASET_PATH / class_name

    image_files = [
        file for file in class_path.iterdir()
        if file.is_file()
        and file.suffix.lower() in VALID_EXTENSIONS
    ]

    valid_count = 0

    dimensions = Counter()
    formats = Counter()
    modes = Counter()

    for image_path in image_files:

        try:

            with Image.open(image_path) as image:
                image.verify()

            with Image.open(image_path) as image:

                valid_count += 1

                dimensions[str(image.size)] += 1
                formats[image.format] += 1
                modes[image.mode] += 1

                all_dimensions.append(image.size)
                all_formats.append(image.format)
                all_modes.append(image.mode)

        except (
            OSError,
            ValueError,
            UnidentifiedImageError
        ):

            corrupted_images.append(str(image_path))

    dataset_summary[class_name] = {
        "total_image_files": len(image_files),
        "valid_images": valid_count,
        "corrupted_images": len(image_files) - valid_count,
        "dimensions": dict(dimensions),
        "formats": dict(formats),
        "modes": dict(modes)
    }

    print(f"CLASS: {class_name}")
    print("--------------------------------------")

    print("Total image files:", len(image_files))
    print("Valid images:", valid_count)
    print("Corrupted images:", len(image_files) - valid_count)

    print("Image dimensions:", dict(dimensions))
    print("Image formats:", dict(formats))
    print("Image modes:", dict(modes))

    print()


# =====================================================
# 5. CALCULATE TOTAL DATASET STATISTICS
# =====================================================

total_images = sum(
    dataset_summary[class_name]["valid_images"]
    for class_name in CLASSES
)

total_corrupted = len(corrupted_images)

print("========== DATASET SUMMARY ==========")

print("Total valid images:", total_images)

print("Total corrupted images:", total_corrupted)


for class_name in CLASSES:

    count = dataset_summary[class_name]["valid_images"]

    percentage = (
        count / total_images * 100
        if total_images > 0 else 0
    )

    print(
        f"{class_name}: {count} images ({percentage:.2f}%)"
    )


# =====================================================
# 6. IMAGE DIMENSION ANALYSIS
# =====================================================

if all_dimensions:

    widths = [width for width, height in all_dimensions]
    heights = [height for width, height in all_dimensions]

    print("\n========== IMAGE DIMENSION ANALYSIS ==========")

    print("Minimum width:", min(widths))
    print("Maximum width:", max(widths))

    print("Average width:", np.mean(widths))

    print("Minimum height:", min(heights))
    print("Maximum height:", max(heights))

    print("Average height:", np.mean(heights))


# =====================================================
# 7. SAVE DATASET REPORT
# =====================================================

report = {
    "total_valid_images": total_images,
    "total_corrupted_images": total_corrupted,
    "class_distribution": dataset_summary,
    "image_formats": dict(Counter(all_formats)),
    "image_modes": dict(Counter(all_modes)),
    "corrupted_image_paths": corrupted_images
}

report_file = RESULTS_PATH / "dataset_summary.json"

with open(report_file, "w", encoding="utf-8") as file:

    json.dump(report, file, indent=4)

print("\nDataset report saved:", report_file)


# =====================================================
# 8. VISUALIZE CLASS DISTRIBUTION
# =====================================================

class_counts = [
    dataset_summary[class_name]["valid_images"]
    for class_name in CLASSES
]

plt.figure(figsize=(8, 5))

plt.bar(CLASSES, class_counts)

plt.title("Malaria Cell Dataset Distribution")

plt.xlabel("Cell Classes")

plt.ylabel("Number of Images")

plt.tight_layout()

chart_file = RESULTS_PATH / "class_distribution.png"

plt.savefig(chart_file, dpi=150)

plt.show()

print("Distribution chart saved:", chart_file)


# =====================================================
# 9. DISPLAY SAMPLE IMAGES
# =====================================================

fig, axes = plt.subplots(2, 5, figsize=(15, 6))

for row, class_name in enumerate(CLASSES):

    class_path = DATASET_PATH / class_name

    image_files = [
        file for file in class_path.iterdir()
        if file.is_file()
        and file.suffix.lower() in VALID_EXTENSIONS
    ]

    valid_files = []

    for image_path in image_files:

        try:

            with Image.open(image_path) as image:
                image.verify()

            valid_files.append(image_path)

        except (OSError, ValueError, UnidentifiedImageError):
            continue

    selected_files = valid_files[:5]

    for column in range(5):

        axes[row, column].axis("off")

        if column < len(selected_files):

            with Image.open(selected_files[column]) as image:

                axes[row, column].imshow(image.convert("RGB"))

            axes[row, column].set_title(
                class_name if column == 0 else ""
            )

plt.suptitle("Sample Malaria Cell Images")

plt.tight_layout()

sample_file = RESULTS_PATH / "sample_images.png"

plt.savefig(sample_file, dpi=150)

plt.show()

print("Sample images saved:", sample_file)


print("\n========== DATASET EXPLORATION COMPLETED ==========")
