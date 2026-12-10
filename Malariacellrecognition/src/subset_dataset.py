
import json
import random

from pathlib import Path
from collections import Counter


# ==========================================================
# 1. PROJECT CONFIGURATION
# ==========================================================

PROJECT_ROOT = Path(__file__).resolve().parent.parent

PREPROCESSING_DIR = (
    PROJECT_ROOT / "results" / "preprocessing"
)

ORIGINAL_SPLIT_FILE = (
    PREPROCESSING_DIR / "dataset_split.json"
)

NEW_SPLIT_FILE = (
    PREPROCESSING_DIR / "modern_models_dataset_split.json"
)

SUMMARY_FILE = (
    PREPROCESSING_DIR / "modern_models_dataset_summary.json"
)

CLASS_TO_INDEX = {
    "Parasitized": 0,
    "Uninfected": 1
}

PARTITION_PERCENTAGES = {
    "train": 10,
    "validation": 5,
    "test": 5
}

RANDOM_SEED = 42


# ==========================================================
# 2. LOAD EXISTING DATASET SPLIT
# ==========================================================

def load_dataset_split():

    if not ORIGINAL_SPLIT_FILE.is_file():

        raise FileNotFoundError(
            f"Dataset split not found: {ORIGINAL_SPLIT_FILE}"
        )

    with ORIGINAL_SPLIT_FILE.open(
        "r", encoding="utf-8"
    ) as file:

        dataset = json.load(file)

    for partition in PARTITION_PERCENTAGES:

        if partition not in dataset:

            raise ValueError(
                f"Missing partition: {partition}"
            )

        if not isinstance(dataset[partition], list):

            raise ValueError(
                f"Invalid partition: {partition}"
            )

        for record in dataset[partition]:

            if "path" not in record or "label" not in record:

                raise ValueError(
                    f"Invalid dataset record: {record}"
                )

            if record["label"] not in CLASS_TO_INDEX:

                raise ValueError(
                    f"Unknown class: {record['label']}"
                )

    return dataset


# ==========================================================
# 3. CALCULATE DATASET STATISTICS
# ==========================================================

def get_statistics(records):

    counts = Counter(
        record["label"] for record in records
    )

    return {
        "total_images": len(records),
        "parasitized": counts.get("Parasitized", 0),
        "uninfected": counts.get("Uninfected", 0)
    }


# ==========================================================
# 4. CREATE BALANCED RANDOM SUBSET
# ==========================================================

def create_subset(records, samples_per_class, rng):

    selected_records = []

    for class_name in CLASS_TO_INDEX:

        class_records = [
            record
            for record in records
            if record["label"] == class_name
        ]

        if len(class_records) < samples_per_class:

            raise ValueError(
                f"Insufficient {class_name} images. "
                f"Required: {samples_per_class}, "
                f"Available: {len(class_records)}"
            )

        selected = rng.sample(
            class_records,
            samples_per_class
        )

        selected_records.extend(selected)

    rng.shuffle(selected_records)

    return selected_records


# ==========================================================
# 5. VERIFY IMAGE PATHS
# ==========================================================

def verify_image_files(dataset):

    missing_files = []

    for partition, records in dataset.items():

        print(f"Verifying {partition} image files...")

        for record in records:

            image_path = (
                PROJECT_ROOT / record["path"]
            )

            if not image_path.is_file():

                missing_files.append(str(image_path))

    if missing_files:

        print("\nMissing image files:")

        for path in missing_files[:10]:

            print(path)

        raise FileNotFoundError(
            f"Total missing files: {len(missing_files)}"
        )

    return len(missing_files)


# ==========================================================
# 6. CHECK DUPLICATE AND OVERLAPPING PATHS
# ==========================================================

def verify_partition_overlap(dataset):

    partition_paths = {}

    for partition, records in dataset.items():

        paths = [
            (PROJECT_ROOT / record["path"]).resolve()
            for record in records
        ]

        unique_paths = set(paths)

        if len(paths) != len(unique_paths):

            raise ValueError(
                f"Duplicate paths found in {partition}"
            )

        partition_paths[partition] = unique_paths

    train_paths = partition_paths["train"]

    validation_paths = partition_paths["validation"]

    test_paths = partition_paths["test"]

    overlap = {

        "train_validation_overlap": len(
            train_paths & validation_paths
        ),

        "train_test_overlap": len(
            train_paths & test_paths
        ),

        "validation_test_overlap": len(
            validation_paths & test_paths
        )
    }

    overlap["total_overlap"] = sum(overlap.values())

    if overlap["total_overlap"] > 0:

        raise RuntimeError(
            f"Overlapping image paths detected: {overlap}"
        )

    return overlap


# ==========================================================
# 7. SAVE JSON FILE
# ==========================================================

def save_json(data, file_path):

    file_path.parent.mkdir(
        parents=True,
        exist_ok=True
    )

    with file_path.open(
        "w", encoding="utf-8"
    ) as file:

        json.dump(
            data,
            file,
            indent=4
        )


# ==========================================================
# 8. DISPLAY DATASET SUMMARY
# ==========================================================

def display_summary(summary):

    print("\n" + "=" * 70)

    print("EFFICIENTNET AND CONVNEXT DATASET PREPARATION")

    print("=" * 70)

    print(
        "Original dataset:",
        summary["original_total_images"]
    )

    print(
        "Selected images :",
        summary["total_selected_images"]
    )

    print(
        "Unused images   :",
        summary["unused_images"]
    )

    print(
        "Random seed     :",
        summary["random_seed"]
    )

    print("\n" + "-" * 70)

    print(
        f"{'Partition':<15}"
        f"{'Parasitized':<15}"
        f"{'Uninfected':<15}"
        f"{'Total':<10}"
        f"{'Percent':<10}"
    )

    print("-" * 70)

    for partition in PARTITION_PERCENTAGES:

        stats = summary[partition]

        percentage = stats["actual_percentage"]

        print(
            f"{partition:<15}"
            f"{stats['parasitized']:<15}"
            f"{stats['uninfected']:<15}"
            f"{stats['total_images']:<10}"
            f"{percentage:.2f}%"
        )

    print("-" * 70)

    print(
        "\nMissing images:",
        summary["missing_images"]
    )

    print(
        "Overlapping image paths:",
        summary["data_leakage"]["total_overlap"]
    )

    print("\nGenerated files:")

    print(NEW_SPLIT_FILE)

    print(SUMMARY_FILE)

    print("\nDataset preparation completed successfully!")

    print("=" * 70)


# ==========================================================
# 9. MAIN PROGRAM
# ==========================================================

def main():

    print("=" * 70)

    print("STARTING DATASET SUBSET PREPARATION")

    print("=" * 70)

    rng = random.Random(RANDOM_SEED)

    # Load existing dataset partitions

    print("\nLoading original dataset split...")

    original_dataset = load_dataset_split()

    # Verify original partition independence

    print("Checking original dataset overlap...")

    verify_partition_overlap({
        partition: original_dataset[partition]
        for partition in PARTITION_PERCENTAGES
    })

    # Combine records for statistics only

    all_records = (
        original_dataset["train"]
        + original_dataset["validation"]
        + original_dataset["test"]
    )

    original_stats = get_statistics(all_records)

    total_images = original_stats["total_images"]

    print("\nOriginal dataset statistics:")

    print("Total images:", total_images)

    print(
        "Parasitized:",
        original_stats["parasitized"]
    )

    print(
        "Uninfected:",
        original_stats["uninfected"]
    )

    # Determine balanced class sample counts

    minimum_class_count = min(
        original_stats["parasitized"],
        original_stats["uninfected"]
    )

    if minimum_class_count == 0:

        raise ValueError(
            "Both dataset classes must contain images"
        )

    # Create new dataset partitions

    new_dataset = {}

    for partition, percentage in (
        PARTITION_PERCENTAGES.items()
    ):

        samples_per_class = (
            minimum_class_count * percentage // 100
        )

        if samples_per_class == 0:

            raise ValueError(
                f"Empty subset requested for {partition}"
            )

        print(
            f"\nCreating {percentage}% "
            f"{partition} subset..."
        )

        new_dataset[partition] = create_subset(
            original_dataset[partition],
            samples_per_class,
            rng
        )

        print(
            "Selected images:",
            len(new_dataset[partition])
        )

    # Verify selected image files

    print("\nChecking selected image files...")

    missing_images = verify_image_files(
        new_dataset
    )

    # Verify dataset independence

    print("\nChecking subset overlap...")

    overlap_results = verify_partition_overlap(
        new_dataset
    )

    # Calculate total selected images

    total_selected = sum(
        len(records)
        for records in new_dataset.values()
    )

    # Prepare summary information

    summary = {

        "dataset": "Malaria Cell Images",

        "models": [
            "EfficientNet-B0",
            "ConvNeXt-Tiny"
        ],

        "original_total_images": total_images,

        "original_class_distribution": {
            "Parasitized": original_stats["parasitized"],
            "Uninfected": original_stats["uninfected"]
        },

        "random_seed": RANDOM_SEED,

        "class_to_index": CLASS_TO_INDEX,

        "requested_percentages": PARTITION_PERCENTAGES,

        "total_selected_images": total_selected,

        "unused_images": total_images - total_selected,

        "missing_images": missing_images,

        "data_leakage": overlap_results
    }

    # Add individual partition statistics

    for partition, records in new_dataset.items():

        stats = get_statistics(records)

        stats["actual_percentage"] = round(
            len(records) / total_images * 100,
            4
        )

        summary[partition] = stats

    # Save generated files

    print("\nSaving dataset subset files...")

    save_json(
        new_dataset,
        NEW_SPLIT_FILE
    )

    save_json(
        summary,
        SUMMARY_FILE
    )

    # Display final results

    display_summary(summary)


# ==========================================================
# 10. PROGRAM ENTRY POINT
# ==========================================================

if __name__ == "__main__":

    main()
