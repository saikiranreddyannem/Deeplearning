
import json
import csv
import time
import gc

from pathlib import Path
from datetime import datetime

import numpy as np

import torch
import torch.nn as nn

from torch.utils.data import DataLoader
from torchvision import transforms

import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt

from ann_model import MalariaANN
from cnn_model import MalariaCNN
from resnet_model import MalariaResNet18

from efficientnet_model import build_efficientnet_model
from convnext_model import build_convnext_model

from modern_models_dataset import (
    ModernMalariaDataset,
    load_dataset_split,
    CLASS_TO_INDEX,
    IMAGENET_MEAN,
    IMAGENET_STD
)


# ==========================================================
# 1. PROJECT CONFIGURATION
# ==========================================================

PROJECT_ROOT = Path(__file__).resolve().parent.parent

MODELS_DIR = PROJECT_ROOT / "models"

RESULTS_DIR = PROJECT_ROOT / "results"

PREPROCESSING_DIR = RESULTS_DIR / "preprocessing"

TRAINING_DIR = RESULTS_DIR / "training"

EVALUATION_DIR = RESULTS_DIR / "evaluation"

COMMON_EVALUATION_DIR = (
    EVALUATION_DIR / "common_test"
)

COMPARISON_DIR = (
    RESULTS_DIR / "comparison" / "five_models"
)

NORMALIZATION_FILE = (
    PREPROCESSING_DIR / "normalization_stats.json"
)

ORIGINAL_SPLIT_FILE = (
    PREPROCESSING_DIR / "dataset_split.json"
)

COMPARISON_SUMMARY_FILE = (
    COMPARISON_DIR / "model_comparison_summary.json"
)

COMPARISON_CSV_FILE = (
    COMPARISON_DIR / "model_comparison.csv"
)


# ==========================================================
# 2. EXECUTION CONFIGURATION
# ==========================================================

DEVICE = torch.device("cpu")

CPU_THREADS = 4

NUM_WORKERS = 0

BATCH_SIZE = 16

RANDOM_SEED = 42

TARGET_ACCURACY = 90.0

CLASS_NAMES = [
    "Parasitized",
    "Uninfected"
]

TOTAL_DATASET_IMAGES = 27558

MODEL_CONFIGS = {

    "ann": {
        "name": "ANN",
        "image_size": 64,
        "normalization": "dataset",
        "training_images": 19290,
        "validation_images": 4134,
        "original_test_images": 4134
    },

    "cnn": {
        "name": "CNN",
        "image_size": 128,
        "normalization": "dataset",
        "training_images": 19290,
        "validation_images": 4134,
        "original_test_images": 4134
    },

    "resnet18": {
        "name": "ResNet18",
        "image_size": 160,
        "normalization": "imagenet",
        "training_images": 19290,
        "validation_images": 4134,
        "original_test_images": 4134
    },

    "efficientnet": {
        "name": "EfficientNet-B0",
        "image_size": 128,
        "normalization": "imagenet",
        "training_images": 2754,
        "validation_images": 1376,
        "original_test_images": 1376
    },

    "convnext": {
        "name": "ConvNeXt-Tiny",
        "image_size": 128,
        "normalization": "imagenet",
        "training_images": 2754,
        "validation_images": 1376,
        "original_test_images": 1376
    }
}

MODEL_COLORS = [

    "#64748b",

    "#2563eb",

    "#16a34a",

    "#9333ea",

    "#ea580c"
]


# ==========================================================
# 3. INITIALIZE ENVIRONMENT
# ==========================================================

def initialize_environment():

    torch.manual_seed(RANDOM_SEED)

    np.random.seed(RANDOM_SEED)

    torch.set_num_threads(CPU_THREADS)

    torch.set_num_interop_threads(1)

    COMMON_EVALUATION_DIR.mkdir(
        parents=True,
        exist_ok=True
    )

    COMPARISON_DIR.mkdir(
        parents=True,
        exist_ok=True
    )

    for model_key in MODEL_CONFIGS:

        checkpoint_file = (
            MODELS_DIR
            / model_key
            / "best_model.pth"
        )

        if not checkpoint_file.is_file():

            raise FileNotFoundError(
                f"Missing checkpoint: {checkpoint_file}"
            )


# ==========================================================
# 4. JSON UTILITIES
# ==========================================================

def load_json(file_path):

    with file_path.open(
        "r",
        encoding="utf-8"
    ) as file:

        return json.load(file)


def save_json(data, file_path):

    temporary_file = file_path.with_suffix(".tmp")

    with temporary_file.open(
        "w",
        encoding="utf-8"
    ) as file:

        json.dump(
            data,
            file,
            indent=4,
            allow_nan=False
        )

    temporary_file.replace(file_path)


# ==========================================================
# 5. LOAD DATASET NORMALIZATION STATISTICS
# ==========================================================

def load_normalization_statistics():

    statistics = load_json(
        NORMALIZATION_FILE
    )

    mean = statistics["mean"]

    std = statistics["std"]

    if len(mean) != 3 or len(std) != 3:

        raise ValueError(
            "Normalization must contain three RGB channels."
        )

    if not np.isfinite(mean).all():

        raise ValueError(
            "Invalid normalization mean."
        )

    if not np.isfinite(std).all():

        raise ValueError(
            "Invalid normalization standard deviation."
        )

    if any(value <= 0 for value in std):

        raise ValueError(
            "Standard deviation must be positive."
        )

    return mean, std


# ==========================================================
# 6. LOAD AND VERIFY COMMON TEST DATASET
# ==========================================================

def load_common_test_records():

    original_split = load_json(
        ORIGINAL_SPLIT_FILE
    )

    modern_split = load_dataset_split()

    test_records = modern_split["test"]

    def record_paths(records):

        return {

            (PROJECT_ROOT / record["path"]).resolve()

            for record in records
        }

    original_train_paths = record_paths(
        original_split["train"]
    )

    original_validation_paths = record_paths(
        original_split["validation"]
    )

    original_test_paths = record_paths(
        original_split["test"]
    )

    modern_train_paths = record_paths(
        modern_split["train"]
    )

    modern_validation_paths = record_paths(
        modern_split["validation"]
    )

    common_test_paths = record_paths(
        test_records
    )

    if len(common_test_paths) != len(test_records):

        raise RuntimeError(
            "Duplicate paths detected in common test set."
        )

    if not common_test_paths.issubset(
        original_test_paths
    ):

        raise RuntimeError(
            "Common test images must belong to "
            "the original test partition."
        )

    prohibited_paths = (

        original_train_paths

        | original_validation_paths

        | modern_train_paths

        | modern_validation_paths
    )

    overlap = (
        common_test_paths & prohibited_paths
    )

    if overlap:

        raise RuntimeError(
            f"Data leakage detected: {len(overlap)} paths."
        )

    distribution = {

        name: sum(

            record["label"] == name

            for record in test_records
        )

        for name in CLASS_NAMES
    }

    if distribution != {
        "Parasitized": 688,
        "Uninfected": 688
    }:

        raise RuntimeError(
            f"Unexpected test distribution: {distribution}"
        )

    for path in common_test_paths:

        if not path.is_file():

            raise FileNotFoundError(path)

    print("\nCOMMON TEST DATASET")

    print("-" * 65)

    print("Testing images:", len(test_records))

    print(
        "Parasitized:",
        distribution["Parasitized"]
    )

    print(
        "Uninfected:",
        distribution["Uninfected"]
    )

    print("Training/validation path overlap: 0")

    print("Common test dataset verified.")

    return test_records, distribution


# ==========================================================
# 7. CREATE MODEL-SPECIFIC TEST DATA LOADER
# ==========================================================

def create_test_dataloader(
    model_key,
    test_records
):

    configuration = MODEL_CONFIGS[model_key]

    image_size = configuration["image_size"]

    if configuration["normalization"] == "dataset":

        mean, std = load_normalization_statistics()

    else:

        mean = IMAGENET_MEAN

        std = IMAGENET_STD

    transform = transforms.Compose([

        transforms.Resize(
            (image_size, image_size)
        ),

        transforms.ToTensor(),

        transforms.Normalize(
            mean=mean,
            std=std
        )
    ])

    dataset = ModernMalariaDataset(
        records=test_records,
        transform=transform
    )

    dataloader = DataLoader(
        dataset,
        batch_size=BATCH_SIZE,
        shuffle=False,
        num_workers=NUM_WORKERS,
        pin_memory=False,
        drop_last=False
    )

    return dataloader


# ==========================================================
# 8. BUILD MODEL ARCHITECTURE
# ==========================================================

def build_model(model_key):

    if model_key == "ann":

        model = MalariaANN()

    elif model_key == "cnn":

        model = MalariaCNN()

    elif model_key == "resnet18":

        model = MalariaResNet18(
            num_classes=2,
            pretrained=False,
            freeze_backbone=False
        )

    elif model_key == "efficientnet":

        model = build_efficientnet_model(
            pretrained=False,
            freeze_backbone=True,
            device=DEVICE
        )

    elif model_key == "convnext":

        model = build_convnext_model(
            pretrained=False,
            freeze_backbone=True,
            device=DEVICE
        )

    else:

        raise ValueError(
            f"Unknown model: {model_key}"
        )

    return model.to(DEVICE)


# ==========================================================
# 9. LOAD TRAINED MODEL CHECKPOINT
# ==========================================================

def load_trained_model(model_key):

    model = build_model(model_key)

    checkpoint_file = (

        MODELS_DIR

        / model_key

        / "best_model.pth"
    )

    checkpoint = torch.load(
        checkpoint_file,
        map_location=DEVICE,
        weights_only=True
    )

    metadata = {}

    # Support both dictionary checkpoints
    # and plain model state dictionaries.

    if "model_state_dict" in checkpoint:

        state_dict = checkpoint["model_state_dict"]

        metadata = {

            "best_epoch": checkpoint.get("epoch"),

            "best_validation_accuracy": (
                checkpoint.get(
                    "validation_accuracy",
                    checkpoint.get(
                        "best_validation_accuracy",
                        checkpoint.get(
                            "best_val_accuracy"
                        )
                    )
                )
            )
        }

        if "class_to_index" in checkpoint:

            if checkpoint["class_to_index"] != CLASS_TO_INDEX:

                raise ValueError(
                    f"Class mapping mismatch: {model_key}"
                )

        if "image_size" in checkpoint:

            if (
                checkpoint["image_size"]
                != MODEL_CONFIGS[model_key]["image_size"]
            ):

                raise ValueError(
                    f"Image size mismatch: {model_key}"
                )

        if "normalization_mean" in checkpoint:

            if not np.allclose(
                checkpoint["normalization_mean"],
                IMAGENET_MEAN
            ):

                raise ValueError(
                    f"Normalization mismatch: {model_key}"
                )

        if "normalization_std" in checkpoint:

            if not np.allclose(
                checkpoint["normalization_std"],
                IMAGENET_STD
            ):

                raise ValueError(
                    f"Normalization mismatch: {model_key}"
                )

    else:

        state_dict = checkpoint

    model.load_state_dict(
        state_dict,
        strict=True
    )

    model.eval()

    total_parameters = sum(

        parameter.numel()

        for parameter in model.parameters()
    )

    metadata["total_parameters"] = total_parameters

    metadata["model_size_mb"] = (

        checkpoint_file.stat().st_size

        / (1024 ** 2)
    )

    del checkpoint

    del state_dict

    return model, metadata


# ==========================================================
# 10. SAFE DIVISION
# ==========================================================

def safe_divide(numerator, denominator):

    if denominator == 0:

        return 0.0

    return float(
        numerator / denominator
    )


# ==========================================================
# 11. CALCULATE CLASSIFICATION METRICS
# ==========================================================

def calculate_metrics(labels, predictions):

    matrix = np.zeros(
        (2, 2),
        dtype=np.int64
    )

    np.add.at(
        matrix,
        (labels, predictions),
        1
    )

    total = int(matrix.sum())

    class_metrics = {}

    for index, name in enumerate(CLASS_NAMES):

        tp = int(matrix[index, index])

        fp = int(
            matrix[:, index].sum() - tp
        )

        fn = int(
            matrix[index, :].sum() - tp
        )

        tn = total - tp - fp - fn

        precision = safe_divide(
            tp,
            tp + fp
        )

        recall = safe_divide(
            tp,
            tp + fn
        )

        f1 = safe_divide(
            2 * precision * recall,
            precision + recall
        )

        specificity = safe_divide(
            tn,
            tn + fp
        )

        class_metrics[name] = {

            "precision": precision * 100,

            "recall": recall * 100,

            "f1_score": f1 * 100,

            "specificity": specificity * 100,

            "support": tp + fn
        }

    weighted = {}

    macro = {}

    for metric in [

        "precision",

        "recall",

        "f1_score"
    ]:

        weighted[metric] = sum(

            class_metrics[name][metric]

            * class_metrics[name]["support"]

            for name in CLASS_NAMES

        ) / total

        macro[metric] = sum(

            class_metrics[name][metric]

            for name in CLASS_NAMES

        ) / 2

    return {

        "accuracy": float(
            np.trace(matrix) / total * 100
        ),

        "precision": weighted["precision"],

        "recall": weighted["recall"],

        "f1_score": weighted["f1_score"],

        "sensitivity": (
            class_metrics["Parasitized"]["recall"]
        ),

        "specificity": (
            class_metrics["Parasitized"]["specificity"]
        ),

        "confusion_matrix": matrix.tolist(),

        "true_positive": int(matrix[0, 0]),

        "false_negative": int(matrix[0, 1]),

        "false_positive": int(matrix[1, 0]),

        "true_negative": int(matrix[1, 1]),

        "correct_predictions": int(
            np.trace(matrix)
        ),

        "incorrect_predictions": int(
            total - np.trace(matrix)
        ),

        "classification_report": class_metrics,

        "weighted_average": weighted,

        "macro_average": macro
    }


# ==========================================================
# 12. CALCULATE ROC AND PRECISION-RECALL CURVES
# ==========================================================

def calculate_curves(labels, probabilities):

    binary_labels = (
        labels == CLASS_TO_INDEX["Parasitized"]
    ).astype(np.int64)

    positive_count = int(
        binary_labels.sum()
    )

    negative_count = (
        len(binary_labels) - positive_count
    )

    if positive_count == 0 or negative_count == 0:

        raise ValueError(
            "Both classes are required."
        )

    indices = np.argsort(
        -probabilities,
        kind="stable"
    )

    scores = probabilities[indices]

    sorted_labels = binary_labels[indices]

    # Group tied probability scores.

    distinct_indices = np.where(
        np.diff(scores) != 0
    )[0]

    threshold_indices = np.concatenate(

        (
            distinct_indices,
            [len(scores) - 1]
        )
    )

    tp = np.cumsum(
        sorted_labels
    )[threshold_indices]

    fp = threshold_indices + 1 - tp

    tpr = np.concatenate(
        ([0.0], tp / positive_count)
    )

    fpr = np.concatenate(
        ([0.0], fp / negative_count)
    )

    roc_auc = np.sum(

        np.diff(fpr)

        * (tpr[:-1] + tpr[1:])

        / 2
    )

    precision = np.concatenate(

        ([1.0], tp / (tp + fp))
    )

    recall = np.concatenate(

        ([0.0], tp / positive_count)
    )

    average_precision = np.sum(

        np.diff(recall)

        * precision[1:]
    )

    return {

        "fpr": fpr.tolist(),

        "tpr": tpr.tolist(),

        "precision": precision.tolist(),

        "recall": recall.tolist(),

        "roc_auc": float(roc_auc * 100),

        "average_precision": float(
            average_precision * 100
        )
    }


# ==========================================================
# 13. READ TRAINING INFORMATION
# ==========================================================

def read_training_information(model_key):

    history_file = (

        TRAINING_DIR

        / model_key

        / "training_history.json"
    )

    summary_file = (

        TRAINING_DIR

        / model_key

        / "training_summary.json"
    )

    history = (

        load_json(history_file)

        if history_file.is_file()

        else {}
    )

    summary = (

        load_json(summary_file)

        if summary_file.is_file()

        else {}
    )

    val_accuracy = history.get(
        "val_accuracy",
        history.get("validation_accuracy", [])
    )

    train_accuracy = history.get(
        "train_accuracy",
        []
    )

    completed_epochs = history.get(
        "epochs_completed"
    )

    if completed_epochs is None:

        completed_epochs = summary.get(
            "epochs_completed"
        )

    if completed_epochs is None:

        if isinstance(train_accuracy, list):

            completed_epochs = len(train_accuracy)

    if not completed_epochs:

        epochs = history.get("epochs")

        if isinstance(epochs, int):

            completed_epochs = epochs

    best_validation_accuracy = summary.get(
        "best_validation_accuracy"
    )

    if best_validation_accuracy is None:

        best_validation_accuracy = history.get(
            "best_val_accuracy",
            history.get("best_validation_accuracy")
        )

    if best_validation_accuracy is None:

        if isinstance(val_accuracy, list) and val_accuracy:

            best_validation_accuracy = max(
                val_accuracy
            )

    total_time = summary.get(
        "total_training_time_seconds"
    )

    if total_time is None:

        total_time = history.get(
            "total_training_time_seconds"
        )

    if total_time is None:

        minutes = summary.get(
            "total_training_time_minutes",
            history.get(
                "total_training_time_minutes"
            )
        )

        if isinstance(minutes, (int, float)):

            total_time = minutes * 60

    time_source = "recorded_total"

    if total_time is None:

        epoch_times = history.get(
            "epoch_time_seconds",
            history.get("epoch_times", [])
        )

        if isinstance(epoch_times, list) and epoch_times:

            total_time = sum(epoch_times)

            total_time += history.get(
                "feature_extraction_time_seconds",
                0
            )

            time_source = "sum_of_recorded_times"

    if total_time is None:

        time_source = "not_recorded"

    return {

        "epochs_completed": completed_epochs,

        "best_validation_accuracy": (
            best_validation_accuracy
        ),

        "training_time_seconds": total_time,

        "training_time_minutes": (

            total_time / 60

            if total_time is not None

            else None
        ),

        "training_time_source": time_source
    }


# ==========================================================
# 14. READ ORIGINAL EVALUATION RESULTS
# ==========================================================

def read_original_evaluation(model_key):

    directory = EVALUATION_DIR / model_key

    candidates = [

        directory / "metrics.json",

        directory / "evaluation_metrics.json",

        directory / "test_metrics.json",

        directory / "evaluation_summary.json"
    ]

    candidates.extend(
        sorted(directory.glob("*.json"))
    )

    for file_path in candidates:

        if not file_path.is_file():

            continue

        data = load_json(file_path)

        if not isinstance(data, dict):

            continue

        accuracy = data.get(
            "accuracy",
            data.get("test_accuracy")
        )

        if isinstance(accuracy, (int, float)):

            return {

                "accuracy": accuracy,

                "precision": data.get("precision"),

                "recall": data.get("recall"),

                "f1_score": data.get("f1_score"),

                "roc_auc": data.get("roc_auc"),

                "metric_unit": data.get(
                    "metric_unit",
                    "verify_original_file"
                ),

                "source_file": str(
                    file_path.relative_to(PROJECT_ROOT)
                )
            }

    return None


# ==========================================================
# 15. EVALUATE ONE MODEL
# ==========================================================

def evaluate_model(
    model_key,
    test_records,
    distribution
):

    configuration = MODEL_CONFIGS[model_key]

    model_name = configuration["name"]

    print("\n" + "=" * 75)

    print(f"EVALUATING {model_name.upper()}")

    print("=" * 75)

    model, metadata = load_trained_model(
        model_key
    )

    dataloader = create_test_dataloader(
        model_key,
        test_records
    )

    criterion = nn.CrossEntropyLoss()

    all_labels = []

    all_predictions = []

    all_probabilities = []

    total_loss = 0.0

    total_samples = 0

    inference_time = 0.0

    print(
        "Parameters:",
        f"{metadata['total_parameters']:,}"
    )

    print(
        "Image size:",
        configuration["image_size"]
    )

    print("Test images:", len(dataloader.dataset))

    # Warm-up is excluded from inference timing.

    image_size = configuration["image_size"]

    dummy_input = torch.zeros(
        1, 3, image_size, image_size,
        device=DEVICE
    )

    with torch.inference_mode():

        model(dummy_input)

    evaluation_start = time.perf_counter()

    with torch.inference_mode():

        for batch_index, (images, labels) in enumerate(

            dataloader,

            start=1
        ):

            images = images.to(DEVICE)

            labels = labels.to(DEVICE)

            start_time = time.perf_counter()

            outputs = model(images)

            inference_time += (

                time.perf_counter() - start_time
            )

            if not torch.isfinite(outputs).all().item():

                raise RuntimeError(
                    f"Invalid outputs: {model_name}"
                )

            loss = criterion(
                outputs,
                labels
            )

            probabilities = torch.softmax(
                outputs,
                dim=1
            )

            predictions = torch.argmax(
                outputs,
                dim=1
            )

            total_loss += (
                loss.item() * labels.size(0)
            )

            total_samples += labels.size(0)

            all_labels.extend(
                labels.cpu().tolist()
            )

            all_predictions.extend(
                predictions.cpu().tolist()
            )

            all_probabilities.extend(
                probabilities[:, 0].cpu().tolist()
            )

            if (

                batch_index == 1

                or batch_index % 10 == 0

                or batch_index == len(dataloader)
            ):

                print(

                    f"{model_name} | "

                    f"Batch {batch_index}/{len(dataloader)} "

                    f"| Images: {total_samples}"

                    f"/{len(test_records)}",

                    flush=True
                )

    evaluation_time = (

        time.perf_counter() - evaluation_start
    )

    if total_samples != len(test_records):

        raise RuntimeError(
            "Incomplete test evaluation."
        )

    labels = np.asarray(
        all_labels,
        dtype=np.int64
    )

    predictions = np.asarray(
        all_predictions,
        dtype=np.int64
    )

    probabilities = np.asarray(
        all_probabilities,
        dtype=np.float64
    )

    expected_labels = np.asarray([

        CLASS_TO_INDEX[record["label"]]

        for record in test_records
    ])

    if not np.array_equal(labels, expected_labels):

        raise RuntimeError(
            "Test sample order mismatch."
        )

    metrics = calculate_metrics(
        labels,
        predictions
    )

    curves = calculate_curves(
        labels,
        probabilities
    )

    training_information = read_training_information(
        model_key
    )

    if training_information["best_validation_accuracy"] is None:

        training_information["best_validation_accuracy"] = (

            metadata.get("best_validation_accuracy")
        )

    metrics.update({

        "model_key": model_key,

        "model": model_name,

        "device": str(DEVICE),

        "image_size": image_size,

        "batch_size": BATCH_SIZE,

        "total_parameters": metadata["total_parameters"],

        "model_size_mb": metadata["model_size_mb"],

        "training_images": configuration["training_images"],

        "validation_images": configuration["validation_images"],

        "original_test_images": configuration["original_test_images"],

        "test_images": total_samples,

        "class_distribution": distribution,

        "training_percentage": (

            configuration["training_images"]

            / TOTAL_DATASET_IMAGES

            * 100
        ),

        "test_loss": total_loss / total_samples,

        "roc_auc": curves["roc_auc"],

        "average_precision": curves["average_precision"],

        "inference_time_seconds": inference_time,

        "average_inference_time_ms": (

            inference_time / total_samples * 1000
        ),

        "images_per_second": safe_divide(

            total_samples,

            inference_time
        ),

        "evaluation_time_seconds": evaluation_time,

        "target_accuracy": TARGET_ACCURACY,

        "target_achieved": (

            metrics["accuracy"] >= TARGET_ACCURACY
        ),

        "metric_unit": "percentage",

        "positive_class": "Parasitized",

        "averaging_method": "weighted",

        "evaluation_dataset": "common_test_subset",

        "evaluated_at": datetime.now().isoformat()
    })

    metrics.update(training_information)

    metrics["best_epoch"] = metadata.get(
        "best_epoch"
    )

    metrics["original_evaluation"] = (

        read_original_evaluation(model_key)
    )

    # ------------------------------------------------------
    # Save common evaluation results
    # ------------------------------------------------------

    output_directory = (

        COMMON_EVALUATION_DIR / model_key
    )

    output_directory.mkdir(
        parents=True,
        exist_ok=True
    )

    save_json(

        metrics,

        output_directory / "metrics.json"
    )

    save_json(

        curves,

        output_directory / "curves.json"
    )

    with (

        output_directory / "predictions.csv"

    ).open(

        "w",

        newline="",

        encoding="utf-8"

    ) as file:

        writer = csv.writer(file)

        writer.writerow([

            "image_path",

            "actual_class",

            "predicted_class",

            "parasitized_probability",

            "correct"
        ])

        for index, record in enumerate(test_records):

            writer.writerow([

                record["path"],

                CLASS_NAMES[labels[index]],

                CLASS_NAMES[predictions[index]],

                float(probabilities[index]),

                bool(labels[index] == predictions[index])
            ])

    print("\nEVALUATION RESULTS")

    print("-" * 65)

    print(
        f"Accuracy    : {metrics['accuracy']:.2f}%"
    )

    print(
        f"Precision   : {metrics['precision']:.2f}%"
    )

    print(
        f"Recall      : {metrics['recall']:.2f}%"
    )

    print(
        f"F1-score    : {metrics['f1_score']:.2f}%"
    )

    print(
        f"ROC-AUC     : {metrics['roc_auc']:.2f}%"
    )

    print(
        f"Inference   : "
        f"{metrics['average_inference_time_ms']:.2f} ms/image"
    )

    # Release the model before loading the next model.

    del model

    del dataloader

    gc.collect()

    return metrics, curves


# ==========================================================
# 16. SAVE COMPARISON CSV
# ==========================================================

def save_comparison_csv(results):

    fields = [

        "model",

        "accuracy",

        "precision",

        "recall",

        "f1_score",

        "sensitivity",

        "specificity",

        "roc_auc",

        "average_precision",

        "test_loss",

        "total_parameters",

        "model_size_mb",

        "training_images",

        "validation_images",

        "test_images",

        "training_percentage",

        "epochs_completed",

        "best_validation_accuracy",

        "training_time_minutes",

        "training_time_source",

        "average_inference_time_ms",

        "images_per_second",

        "correct_predictions",

        "incorrect_predictions",

        "target_achieved"
    ]

    with COMPARISON_CSV_FILE.open(

        "w",

        newline="",

        encoding="utf-8"

    ) as file:

        writer = csv.DictWriter(

            file,

            fieldnames=fields,

            extrasaction="ignore"
        )

        writer.writeheader()

        writer.writerows(results)


# ==========================================================
# 17. GENERIC COMPARISON BAR GRAPH
# ==========================================================

def generate_bar_graph(
    results,
    metric,
    title,
    ylabel,
    filename,
    percentage=False,
    divisor=1,
    target_line=None
):

    names = []

    values = []

    colors = []

    for index, result in enumerate(results):

        value = result.get(metric)

        if value is None:

            continue

        names.append(result["model"])

        values.append(value / divisor)

        colors.append(MODEL_COLORS[index])

    fig, ax = plt.subplots(
        figsize=(11, 6)
    )

    if not values:

        ax.text(

            0.5, 0.5,

            "No recorded data available",

            ha="center",

            va="center",

            transform=ax.transAxes
        )

        ax.axis("off")

    else:

        bars = ax.bar(

            names,

            values,

            color=colors,

            width=0.6
        )

        for bar, value in zip(bars, values):

            suffix = "%" if percentage else ""

            ax.annotate(

                f"{value:.2f}{suffix}",

                xy=(

                    bar.get_x() + bar.get_width() / 2,

                    bar.get_height()
                ),

                xytext=(0, 5),

                textcoords="offset points",

                ha="center",

                fontsize=10,

                fontweight="bold"
            )

        if percentage:

            ax.set_ylim(0, 110)

        else:

            ax.set_ylim(
                0,
                max(max(values) * 1.18, 1e-6)
            )

        if target_line is not None:

            ax.axhline(

                target_line,

                color="#dc2626",

                linestyle="--",

                label=f"Target ({target_line:.0f}%)"
            )

            ax.legend()

        ax.set_ylabel(ylabel)

        ax.grid(
            axis="y",
            alpha=0.25
        )

        ax.set_axisbelow(True)

        if len(names) != len(results):

            ax.text(

                0.5,

                -0.12,

                "Models without recorded values are omitted.",

                transform=ax.transAxes,

                ha="center",

                fontsize=9
            )

    ax.set_title(
        title,
        fontweight="bold"
    )

    fig.tight_layout()

    fig.savefig(

        COMPARISON_DIR / filename,

        dpi=200,

        bbox_inches="tight"
    )

    plt.close(fig)


# ==========================================================
# 18. GENERATE GROUPED PERFORMANCE COMPARISON
# ==========================================================

def generate_grouped_metrics_graph(results):

    metrics = [

        "accuracy",

        "precision",

        "recall",

        "f1_score",

        "roc_auc"
    ]

    labels = [

        "Accuracy",

        "Precision",

        "Recall",

        "F1-score",

        "ROC-AUC"
    ]

    positions = np.arange(len(metrics))

    width = 0.15

    fig, ax = plt.subplots(
        figsize=(13, 7)
    )

    for index, result in enumerate(results):

        values = [

            result[metric]

            for metric in metrics
        ]

        offset = (

            index - (len(results) - 1) / 2

        ) * width

        ax.bar(

            positions + offset,

            values,

            width=width,

            color=MODEL_COLORS[index],

            label=result["model"]
        )

    ax.set_xticks(
        positions,
        labels
    )

    ax.set_ylabel("Performance (%)")

    ax.set_title(
        "Five-Model Performance Comparison"
    )

    ax.set_ylim(0, 110)

    ax.grid(
        axis="y",
        alpha=0.25
    )

    ax.set_axisbelow(True)

    ax.legend(
        loc="upper center",
        ncol=3
    )

    fig.tight_layout()

    fig.savefig(

        COMPARISON_DIR / "performance_comparison.png",

        dpi=200,

        bbox_inches="tight"
    )

    plt.close(fig)


# ==========================================================
# 19. GENERATE COMBINED ROC CURVES
# ==========================================================

def generate_combined_roc_graph(results, all_curves):

    fig, ax = plt.subplots(
        figsize=(9, 7)
    )

    for index, result in enumerate(results):

        curves = all_curves[
            result["model_key"]
        ]

        ax.plot(

            curves["fpr"],

            curves["tpr"],

            linewidth=2,

            color=MODEL_COLORS[index],

            label=(

                f"{result['model']} "

                f"(AUC={result['roc_auc']:.2f}%)"
            )
        )

    ax.plot(

        [0, 1],

        [0, 1],

        color="gray",

        linestyle="--",

        label="Random classifier"
    )

    ax.set_xlabel("False Positive Rate")

    ax.set_ylabel("True Positive Rate")

    ax.set_title("Five-Model ROC Curve Comparison")

    ax.set_xlim(0, 1)

    ax.set_ylim(0, 1.02)

    ax.grid(alpha=0.25)

    ax.legend(loc="lower right")

    fig.tight_layout()

    fig.savefig(

        COMPARISON_DIR / "roc_curve_comparison.png",

        dpi=200,

        bbox_inches="tight"
    )

    plt.close(fig)


# ==========================================================
# 20. GENERATE COMBINED PRECISION-RECALL CURVES
# ==========================================================

def generate_combined_pr_graph(results, all_curves):

    fig, ax = plt.subplots(
        figsize=(9, 7)
    )

    for index, result in enumerate(results):

        curves = all_curves[
            result["model_key"]
        ]

        ax.step(

            curves["recall"],

            curves["precision"],

            where="pre",

            linewidth=2,

            color=MODEL_COLORS[index],

            label=(

                f"{result['model']} "

                f"(AP={result['average_precision']:.2f}%)"
            )
        )

    ax.axhline(

        0.5,

        linestyle="--",

        color="gray",

        label="Balanced dataset baseline"
    )

    ax.set_xlabel("Recall")

    ax.set_ylabel("Precision")

    ax.set_title(
        "Five-Model Precision-Recall Comparison"
    )

    ax.set_xlim(0, 1)

    ax.set_ylim(0, 1.02)

    ax.grid(alpha=0.25)

    ax.legend(loc="lower left")

    fig.tight_layout()

    fig.savefig(

        COMPARISON_DIR / "pr_curve_comparison.png",

        dpi=200,

        bbox_inches="tight"
    )

    plt.close(fig)


# ==========================================================
# 21. GENERATE CONFUSION MATRIX COMPARISON
# ==========================================================

def generate_confusion_matrix_comparison(results):

    fig, axes = plt.subplots(

        2,

        3,

        figsize=(15, 10)
    )

    axes = axes.flatten()

    for index, result in enumerate(results):

        ax = axes[index]

        matrix = np.asarray(
            result["confusion_matrix"]
        )

        ax.imshow(

            matrix,

            cmap="Blues",

            vmin=0,

            vmax=688
        )

        for row in range(2):

            for column in range(2):

                value = matrix[row, column]

                ax.text(

                    column,

                    row,

                    str(value),

                    ha="center",

                    va="center",

                    fontsize=14,

                    fontweight="bold",

                    color=(

                        "white"

                        if value > 344

                        else "black"
                    )
                )

        ax.set_xticks(
            [0, 1],
            CLASS_NAMES
        )

        ax.set_yticks(
            [0, 1],
            CLASS_NAMES
        )

        ax.set_xlabel("Predicted")

        ax.set_ylabel("Actual")

        ax.set_title(

            f"{result['model']}\n"

            f"Accuracy: {result['accuracy']:.2f}%"
        )

    for index in range(
        len(results),
        len(axes)
    ):

        axes[index].axis("off")

    fig.suptitle(

        "Five-Model Confusion Matrix Comparison",

        fontsize=16,

        fontweight="bold"
    )

    fig.tight_layout()

    fig.savefig(

        COMPARISON_DIR / "confusion_matrix_comparison.png",

        dpi=200,

        bbox_inches="tight"
    )

    plt.close(fig)


# ==========================================================
# 22. GENERATE ACCURACY VS COMPLEXITY GRAPH
# ==========================================================

def generate_accuracy_complexity_graph(results):

    fig, ax = plt.subplots(
        figsize=(10, 7)
    )

    for index, result in enumerate(results):

        parameters = (

            result["total_parameters"] / 1_000_000
        )

        accuracy = result["accuracy"]

        ax.scatter(

            parameters,

            accuracy,

            s=150,

            color=MODEL_COLORS[index]
        )

        ax.annotate(

            result["model"],

            (parameters, accuracy),

            xytext=(7, 7),

            textcoords="offset points",

            fontsize=10
        )

    ax.set_xlabel(
        "Model Parameters (Millions)"
    )

    ax.set_ylabel(
        "Common Test Accuracy (%)"
    )

    ax.set_title(
        "Accuracy vs Model Complexity"
    )

    ax.axhline(

        TARGET_ACCURACY,

        color="#dc2626",

        linestyle="--",

        label="90% accuracy target"
    )

    ax.set_ylim(0, 105)

    ax.margins(x=0.15)

    ax.grid(alpha=0.25)

    ax.legend()

    fig.tight_layout()

    fig.savefig(

        COMPARISON_DIR / "accuracy_vs_parameters.png",

        dpi=200,

        bbox_inches="tight"
    )

    plt.close(fig)


# ==========================================================
# 23. GENERATE ALL COMPARISON GRAPHS
# ==========================================================

def generate_all_graphs(results, all_curves):

    graph_configurations = [

        (
            "accuracy",
            "Test Accuracy Comparison",
            "Accuracy (%)",
            "accuracy_comparison.png",
            True,
            1,
            TARGET_ACCURACY
        ),

        (
            "precision",
            "Weighted Precision Comparison",
            "Precision (%)",
            "precision_comparison.png",
            True,
            1,
            None
        ),

        (
            "recall",
            "Weighted Recall Comparison",
            "Recall (%)",
            "recall_comparison.png",
            True,
            1,
            None
        ),

        (
            "f1_score",
            "F1-Score Comparison",
            "F1-score (%)",
            "f1_score_comparison.png",
            True,
            1,
            None
        ),

        (
            "roc_auc",
            "ROC-AUC Comparison",
            "ROC-AUC (%)",
            "roc_auc_comparison.png",
            True,
            1,
            None
        ),

        (
            "average_precision",
            "Average Precision Comparison",
            "Average Precision (%)",
            "average_precision_comparison.png",
            True,
            1,
            None
        ),

        (
            "sensitivity",
            "Malaria Sensitivity Comparison",
            "Sensitivity (%)",
            "sensitivity_comparison.png",
            True,
            1,
            None
        ),

        (
            "specificity",
            "Specificity Comparison",
            "Specificity (%)",
            "specificity_comparison.png",
            True,
            1,
            None
        ),

        (
            "total_parameters",
            "Model Parameter Comparison",
            "Parameters (Millions)",
            "parameter_comparison.png",
            False,
            1_000_000,
            None
        ),

        (
            "model_size_mb",
            "Model Checkpoint Size Comparison",
            "Checkpoint Size (MiB)",
            "model_size_comparison.png",
            False,
            1,
            None
        ),

        (
            "training_images",
            "Training Dataset Size Comparison",
            "Training Images",
            "training_dataset_comparison.png",
            False,
            1,
            None
        ),

        (
            "training_time_minutes",
            "Recorded Training Duration",
            "Training Time (Minutes)",
            "training_time_comparison.png",
            False,
            1,
            None
        ),

        (
            "average_inference_time_ms",
            "Inference Time Comparison",
            "Milliseconds per Image",
            "inference_time_comparison.png",
            False,
            1,
            None
        ),

        (
            "epochs_completed",
            "Training Epoch Comparison",
            "Completed Epochs",
            "epoch_comparison.png",
            False,
            1,
            None
        )
    ]

    for configuration in graph_configurations:

        generate_bar_graph(
            results,
            *configuration
        )

    generate_grouped_metrics_graph(results)

    generate_combined_roc_graph(
        results,
        all_curves
    )

    generate_combined_pr_graph(
        results,
        all_curves
    )

    generate_confusion_matrix_comparison(results)

    generate_accuracy_complexity_graph(results)

    print("\nAll comparison graphs generated.")


# ==========================================================
# 24. IDENTIFY BEST MODELS
# ==========================================================

def identify_best_models(results):

    def best(metric, higher_is_better=True):

        available = [

            result

            for result in results

            if result.get(metric) is not None
        ]

        if not available:

            return None

        selector = (

            max if higher_is_better else min
        )

        selected = selector(

            available,

            key=lambda result: result[metric]
        )

        return {

            "model": selected["model"],

            "value": selected[metric],

            "tied_models": [

                result["model"]

                for result in available

                if result[metric] == selected[metric]
            ]
        }

    return {

        "highest_accuracy": best("accuracy"),

        "highest_precision": best("precision"),

        "highest_recall": best("recall"),

        "highest_f1_score": best("f1_score"),

        "highest_roc_auc": best("roc_auc"),

        "highest_average_precision": best(
            "average_precision"
        ),

        "highest_sensitivity": best("sensitivity"),

        "highest_specificity": best("specificity"),

        "fewest_parameters": best(
            "total_parameters",
            False
        ),

        "smallest_checkpoint": best(
            "model_size_mb",
            False
        ),

        "fastest_inference": best(
            "average_inference_time_ms",
            False
        )
    }


# ==========================================================
# 25. DISPLAY FINAL COMPARISON TABLE
# ==========================================================

def display_comparison(results, best_models):

    print("\n" + "=" * 105)

    print("FINAL FIVE-MODEL PERFORMANCE COMPARISON")

    print("=" * 105)

    print(

        f"{'Model':<20}"

        f"{'Accuracy':>12}"

        f"{'Precision':>12}"

        f"{'Recall':>12}"

        f"{'F1-score':>12}"

        f"{'ROC-AUC':>12}"

        f"{'AP':>12}"
    )

    print("-" * 105)

    for result in results:

        print(

            f"{result['model']:<20}"

            f"{result['accuracy']:>11.2f}%"

            f"{result['precision']:>11.2f}%"

            f"{result['recall']:>11.2f}%"

            f"{result['f1_score']:>11.2f}%"

            f"{result['roc_auc']:>11.2f}%"

            f"{result['average_precision']:>11.2f}%"
        )

    print("=" * 105)

    print("\nBEST MODELS BY METRIC")

    print("-" * 65)

    for metric, information in best_models.items():

        if information is None:

            continue

        label = metric.replace(
            "_",
            " "
        ).title()

        print(

            f"{label:<30}: "

            f"{information['model']} "

            f"({information['value']:.2f})"
        )

        if len(information["tied_models"]) > 1:

            print(

                "  Tied models:",

                ", ".join(
                    information["tied_models"]
                )
            )

    print("\nMODELS ACHIEVING 90% TEST ACCURACY")

    print("-" * 65)

    qualified = [

        result

        for result in results

        if result["target_achieved"]
    ]

    if qualified:

        for result in qualified:

            print(

                f"{result['model']}: "

                f"{result['accuracy']:.2f}%"
            )

    else:

        print("No model reached the target.")

    print("\nResults directory:")

    print(COMPARISON_DIR)


# ==========================================================
# 26. MAIN PROGRAM
# ==========================================================

def main():

    initialize_environment()

    start_time = time.perf_counter()

    print("=" * 75)

    print("MALARIA CELL IMAGE RECOGNITION")

    print("FIVE-MODEL PERFORMANCE COMPARISON")

    print("=" * 75)

    print("Device:", DEVICE)

    print("CPU threads:", CPU_THREADS)

    print("Batch size:", BATCH_SIZE)

    print("Models:", len(MODEL_CONFIGS))

    test_records, distribution = (

        load_common_test_records()
    )

    results = []

    all_curves = {}

    # ------------------------------------------------------
    # Evaluate all five models sequentially
    # ------------------------------------------------------

    for index, model_key in enumerate(

        MODEL_CONFIGS,

        start=1
    ):

        print(

            f"\nMODEL {index}/{len(MODEL_CONFIGS)}"
        )

        metrics, curves = evaluate_model(

            model_key,

            test_records,

            distribution
        )

        results.append(metrics)

        all_curves[model_key] = curves

    # ------------------------------------------------------
    # Identify highest-performing models
    # ------------------------------------------------------

    best_models = identify_best_models(
        results
    )

    ranking = sorted(

        results,

        key=lambda result: (

            -result["accuracy"],

            -result["f1_score"],

            -result["roc_auc"]
        )
    )

    # ------------------------------------------------------
    # Prepare consolidated comparison summary
    # ------------------------------------------------------

    summary = {

        "project": (
            "Malaria Cell Image Recognition "
            "Using Deep Learning"
        ),

        "total_models": len(results),

        "total_dataset_images": TOTAL_DATASET_IMAGES,

        "common_test_images": len(test_records),

        "class_distribution": distribution,

        "class_to_index": CLASS_TO_INDEX,

        "evaluation_method": "common_test_subset",

        "metric_unit": "percentage",

        "positive_class": "Parasitized",

        "averaging_method": "weighted",

        "target_accuracy": TARGET_ACCURACY,

        "device": str(DEVICE),

        "batch_size": BATCH_SIZE,

        "cpu_threads": CPU_THREADS,

        "data_leakage_path_overlap": 0,

        "patient_level_independence_verified": False,

        "models": results,

        "best_models": best_models,

        "best_model": ranking[0]["model"],

        "best_accuracy": ranking[0]["accuracy"],

        "ranking_method": (

            "Accuracy descending, then F1-score, "

            "then ROC-AUC"
        ),

        "accuracy_ranking": [

            {

                "rank": index,

                "model": result["model"],

                "accuracy": result["accuracy"],

                "f1_score": result["f1_score"],

                "roc_auc": result["roc_auc"]
            }

            for index, result in enumerate(

                ranking,

                start=1
            )
        ],

        "models_reaching_target": [

            result["model"]

            for result in results

            if result["target_achieved"]
        ],

        "comparison_limitations": [

            "Models were trained using different "
            "training dataset sizes.",

            "Models use different image resolutions.",

            "Training strategies differ between models.",

            "Patient-level independence is not verified.",

            "Inference time represents batched CPU "
            "forward-pass time per image.",

            "Training durations may have different "
            "recording scopes."
        ],

        "generated_at": datetime.now().isoformat()
    }

    # ------------------------------------------------------
    # Save comparison files
    # ------------------------------------------------------

    save_comparison_csv(results)

    print("\nGenerating comparison graphs...")

    generate_all_graphs(
        results,
        all_curves
    )

    summary["comparison_time_seconds"] = (

        time.perf_counter() - start_time
    )

    save_json(

        summary,

        COMPARISON_SUMMARY_FILE
    )

    display_comparison(
        results,
        best_models
    )

    print("\n" + "=" * 75)

    print("FIVE-MODEL COMPARISON COMPLETED SUCCESSFULLY")

    print("=" * 75)

    print(

        f"Total comparison time: "

        f"{summary['comparison_time_seconds'] / 60:.2f} minutes"
    )

    print("Summary:", COMPARISON_SUMMARY_FILE)

    print("CSV:", COMPARISON_CSV_FILE)


# ==========================================================
# 27. PROGRAM ENTRY POINT
# ==========================================================

if __name__ == "__main__":

    main()
