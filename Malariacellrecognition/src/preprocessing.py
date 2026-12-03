
import os
import json
import hashlib
from pathlib import Path
from collections import defaultdict, Counter

from PIL import Image
from sklearn.model_selection import train_test_split


# --------------------------------------------------
# 1. PROJECT PATHS AND CONFIGURATION
# --------------------------------------------------

PROJECT_ROOT = Path(__file__).resolve().parent.parent

DATASET_DIR = PROJECT_ROOT / "cell_images"
OUTPUT_DIR = PROJECT_ROOT / "results" / "preprocessing"

CLASS_NAMES = ["Parasitized", "Uninfected"]

IMAGE_EXTENSIONS = {".png", ".jpg", ".jpeg", ".bmp"}

RANDOM_STATE = 42

IMAGE_SIZES = {
    "ann": [64, 64],
    "cnn": [128, 128],
    "resnet18": [160, 160]
}


# --------------------------------------------------
# 2. GENERATE SHA-256 HASH FOR EACH IMAGE
# --------------------------------------------------

def calculate_hash(image_path):

    sha256 = hashlib.sha256()

    with open(image_path, "rb") as file:

        for chunk in iter(lambda: file.read(1024 * 1024), b""):
            sha256.update(chunk)

    return sha256.hexdigest()


# --------------------------------------------------
# 3. COLLECT IMAGES AND IDENTIFY DUPLICATES
# --------------------------------------------------

def collect_images():

    hash_groups = defaultdict(list)

    corrupted_images = []

    print("\nChecking dataset images and identifying duplicates...")

    for class_name in CLASS_NAMES:

        class_dir = DATASET_DIR / class_name

        if not class_dir.exists():
            raise FileNotFoundError(
                f"Class folder not found: {class_dir}"
            )

        for image_path in class_dir.iterdir():

            if image_path.suffix.lower() not in IMAGE_EXTENSIONS:
                continue

            try:
                # Verify image integrity
                with Image.open(image_path) as image:
                    image.verify()

                image_hash = calculate_hash(image_path)

                hash_groups[image_hash].append({
                    "path": str(image_path.relative_to(PROJECT_ROOT)),
                    "label": class_name
                })

            except Exception:
                corrupted_images.append(
                    str(image_path.relative_to(PROJECT_ROOT))
                )

    unique_images = []
    duplicate_images = []
    conflicting_duplicates = []

    for image_hash, group in hash_groups.items():

        labels = {item["label"] for item in group}

        # Same image found under different class labels
        if len(labels) > 1:

            conflicting_duplicates.append({
                "hash": image_hash,
                "files": group
            })

            continue

        # Keep one copy and record remaining duplicates
        unique_images.append(group[0])

        if len(group) > 1:

            duplicate_images.extend(group[1:])

    print("\nImage checking completed.")

    print("Unique images:", len(unique_images))
    print("Exact duplicate images:", len(duplicate_images))
    print("Conflicting-label duplicate groups:",
          len(conflicting_duplicates))
    print("Corrupted images:", len(corrupted_images))

    return (
        unique_images,
        duplicate_images,
        conflicting_duplicates,
        corrupted_images
    )


# --------------------------------------------------
# 4. CREATE STRATIFIED TRAIN / VALIDATION / TEST SPLITS
# --------------------------------------------------

def create_splits(images):

    if len(images) == 0:
        raise ValueError("No valid images found.")

    paths = [item["path"] for item in images]
    labels = [item["label"] for item in images]

    # First split: 70% training and 30% temporary
    train_paths, temp_paths, train_labels, temp_labels = (
        train_test_split(
            paths,
            labels,
            test_size=0.30,
            random_state=RANDOM_STATE,
            stratify=labels
        )
    )

    # Second split: divide temporary data equally
    val_paths, test_paths, val_labels, test_labels = (
        train_test_split(
            temp_paths,
            temp_labels,
            test_size=0.50,
            random_state=RANDOM_STATE,
            stratify=temp_labels
        )
    )

    def create_records(paths, labels):

        return [
            {
                "path": path,
                "label": label
            }
            for path, label in zip(paths, labels)
        ]

    splits = {
        "train": create_records(train_paths, train_labels),
        "validation": create_records(val_paths, val_labels),
        "test": create_records(test_paths, test_labels)
    }

    return splits


# --------------------------------------------------
# 5. GENERATE SPLIT STATISTICS
# --------------------------------------------------

def get_split_statistics(splits):

    statistics = {}

    for split_name, records in splits.items():

        counts = Counter(
            record["label"] for record in records
        )

        statistics[split_name] = {
            "total_images": len(records),
            "Parasitized": counts.get("Parasitized", 0),
            "Uninfected": counts.get("Uninfected", 0)
        }

    return statistics


# --------------------------------------------------
# 6. SAVE PREPROCESSING RESULTS
# --------------------------------------------------

def save_results(
    splits,
    statistics,
    duplicate_images,
    conflicting_duplicates,
    corrupted_images
):

    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

    # Save dataset split manifest
    split_file = OUTPUT_DIR / "dataset_split.json"

    with open(split_file, "w", encoding="utf-8") as file:

        json.dump(splits, file, indent=4)

    # Save preprocessing summary
    summary = {
        "dataset_path": str(DATASET_DIR),
        "random_state": RANDOM_STATE,
        "split_ratio": {
            "train": 0.70,
            "validation": 0.15,
            "test": 0.15
        },
        "image_sizes": IMAGE_SIZES,
        "data_augmentation": False,
        "split_statistics": statistics,
        "duplicate_images_removed": len(duplicate_images),
        "conflicting_duplicate_groups": len(
            conflicting_duplicates
        ),
        "corrupted_images": len(corrupted_images),
        "duplicates": duplicate_images,
        "conflicting_duplicates": conflicting_duplicates,
        "corrupted_image_paths": corrupted_images
    }

    summary_file = OUTPUT_DIR / "preprocessing_summary.json"

    with open(summary_file, "w", encoding="utf-8") as file:

        json.dump(summary, file, indent=4)

    print("\nFiles saved successfully:")
    print(split_file)
    print(summary_file)


# --------------------------------------------------
# 7. MAIN EXECUTION
# --------------------------------------------------

def main():

    print("=" * 55)
    print("       MALARIA DATASET PREPROCESSING")
    print("=" * 55)

    if not DATASET_DIR.exists():
        raise FileNotFoundError(
            f"Dataset directory not found: {DATASET_DIR}"
        )

    # Step 1: Check images and duplicates
    (
        images,
        duplicate_images,
        conflicting_duplicates,
        corrupted_images
    ) = collect_images()

    if conflicting_duplicates:
        print("\nWARNING: Identical images were found under")
        print("different class labels.")
        print("These conflicting groups will be excluded.")

    # Step 2: Create dataset splits
    splits = create_splits(images)

    # Step 3: Calculate statistics
    statistics = get_split_statistics(splits)

    # Step 4: Display split information
    print("\n" + "=" * 55)
    print("             DATASET SPLIT RESULTS")
    print("=" * 55)

    for split_name, values in statistics.items():

        print(f"\n{split_name.upper()} SET")

        print("Total images:", values["total_images"])
        print("Parasitized:", values["Parasitized"])
        print("Uninfected:", values["Uninfected"])

    # Step 5: Save results
    save_results(
        splits,
        statistics,
        duplicate_images,
        conflicting_duplicates,
        corrupted_images
    )

    print("\nPreprocessing completed successfully!")


if __name__ == "__main__":
    main()
