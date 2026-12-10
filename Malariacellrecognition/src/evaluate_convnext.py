
import json
import csv
import time

from pathlib import Path
from datetime import datetime

import numpy as np

import torch
import torch.nn as nn

from torch.utils.data import DataLoader

from PIL import Image

import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt

from convnext_model import build_convnext_model

from modern_models_dataset import (
    ModernMalariaDataset,
    load_dataset_split,
    get_evaluation_transform,
    CLASS_TO_INDEX,
    IMAGENET_MEAN,
    IMAGENET_STD
)


# ==========================================================
# 1. PROJECT CONFIGURATION
# ==========================================================

PROJECT_ROOT = Path(__file__).resolve().parent.parent

MODEL_FILE = (
    PROJECT_ROOT
    / "models"
    / "convnext"
    / "best_model.pth"
)

RESULTS_DIR = (
    PROJECT_ROOT
    / "results"
    / "evaluation"
    / "convnext"
)

METRICS_FILE = RESULTS_DIR / "metrics.json"

REPORT_FILE = RESULTS_DIR / "classification_report.txt"

PREDICTIONS_FILE = RESULTS_DIR / "predictions.csv"

CONFUSION_MATRIX_FILE = (
    RESULTS_DIR / "confusion_matrix.png"
)

ROC_CURVE_FILE = RESULTS_DIR / "roc_curve.png"

PR_CURVE_FILE = RESULTS_DIR / "pr_curve.png"

SAMPLE_PREDICTIONS_FILE = (
    RESULTS_DIR / "sample_predictions.png"
)

CORRECT_PREDICTIONS_FILE = (
    RESULTS_DIR / "correct_predictions.png"
)

INCORRECT_PREDICTIONS_FILE = (
    RESULTS_DIR / "incorrect_predictions.png"
)


# ==========================================================
# 2. EVALUATION CONFIGURATION
# ==========================================================

MODEL_NAME = "ConvNeXt-Tiny"

IMAGE_SIZE = 128

BATCH_SIZE = 16

NUM_CLASSES = 2

NUM_WORKERS = 0

CPU_THREADS = 4

RANDOM_SEED = 42

TARGET_ACCURACY = 90.0

DEVICE = torch.device("cpu")

CLASS_NAMES = [
    "Parasitized",
    "Uninfected"
]

POSITIVE_CLASS = 0

NEGATIVE_CLASS = 1


# ==========================================================
# 3. INITIALIZE EVALUATION ENVIRONMENT
# ==========================================================

def initialize_environment():

    torch.manual_seed(RANDOM_SEED)

    np.random.seed(RANDOM_SEED)

    torch.set_num_threads(CPU_THREADS)

    torch.set_num_interop_threads(1)

    RESULTS_DIR.mkdir(
        parents=True,
        exist_ok=True
    )

    if not MODEL_FILE.is_file():

        raise FileNotFoundError(
            f"Trained model not found:\n{MODEL_FILE}\n"
            "Execute train_convnext.py first."
        )


# ==========================================================
# 4. LOAD TRAINED MODEL
# ==========================================================

def load_trained_model():

    print("\nLoading trained ConvNeXt-Tiny model...")

    checkpoint = torch.load(
        MODEL_FILE,
        map_location=DEVICE,
        weights_only=True
    )

    if checkpoint["model_name"] != MODEL_NAME:

        raise ValueError(
            "Checkpoint model name does not match."
        )

    if checkpoint["num_classes"] != NUM_CLASSES:

        raise ValueError(
            "Checkpoint class count does not match."
        )

    if checkpoint["image_size"] != IMAGE_SIZE:

        raise ValueError(
            "Checkpoint image size does not match."
        )

    if checkpoint["class_to_index"] != CLASS_TO_INDEX:

        raise ValueError(
            "Checkpoint class mapping does not match."
        )

    if not np.allclose(
        checkpoint["normalization_mean"],
        IMAGENET_MEAN
    ):

        raise ValueError(
            "Normalization mean does not match."
        )

    if not np.allclose(
        checkpoint["normalization_std"],
        IMAGENET_STD
    ):

        raise ValueError(
            "Normalization standard deviation "
            "does not match."
        )

    # Pretrained=False prevents unnecessary downloading.
    # All trained weights are loaded from the checkpoint.

    model = build_convnext_model(
        num_classes=NUM_CLASSES,
        pretrained=False,
        freeze_backbone=True,
        device=DEVICE
    )

    model.load_state_dict(
        checkpoint["model_state_dict"],
        strict=True
    )

    model.eval()

    print("Model loaded successfully.")

    print(
        "Best training epoch:",
        checkpoint["epoch"]
    )

    print(
        "Best validation accuracy:",
        f"{checkpoint['validation_accuracy']:.2f}%"
    )

    print(
        "Training phase:",
        checkpoint["training_phase"]
    )

    return model, checkpoint


# ==========================================================
# 5. CREATE TEST DATA LOADER
# ==========================================================

def create_test_dataloader():

    dataset_split = load_dataset_split()

    test_records = dataset_split["test"]

    test_dataset = ModernMalariaDataset(
        records=test_records,
        transform=get_evaluation_transform(
            image_size=IMAGE_SIZE
        )
    )

    test_loader = DataLoader(
        test_dataset,
        batch_size=BATCH_SIZE,
        shuffle=False,
        num_workers=NUM_WORKERS,
        pin_memory=False,
        drop_last=False
    )

    class_distribution = {
        name: sum(
            record["label"] == name
            for record in test_records
        )
        for name in CLASS_NAMES
    }

    if any(
        count == 0
        for count in class_distribution.values()
    ):

        raise ValueError(
            "Both classes must be present in the test set."
        )

    print("\nTEST DATASET INFORMATION")

    print("-" * 65)

    print("Total testing images:", len(test_dataset))

    print(
        "Parasitized images:",
        class_distribution["Parasitized"]
    )

    print(
        "Uninfected images:",
        class_distribution["Uninfected"]
    )

    print("Batch size:", BATCH_SIZE)

    print("Total batches:", len(test_loader))

    print("Data augmentation: Disabled")

    return test_loader, test_records, class_distribution


# ==========================================================
# 6. EVALUATE MODEL ON TEST DATASET
# ==========================================================

def evaluate_model(model, test_loader):

    model.eval()

    criterion = nn.CrossEntropyLoss()

    all_labels = []

    all_predictions = []

    all_probabilities = []

    running_loss = 0.0

    correct_predictions = 0

    total_samples = 0

    total_inference_time = 0.0

    evaluation_start = time.perf_counter()

    print("\n" + "=" * 75)

    print("EVALUATING CONVNEXT-TINY")

    print("=" * 75)

    with torch.inference_mode():

        for batch_index, (images, labels) in enumerate(
            test_loader,
            start=1
        ):

            images = images.to(DEVICE)

            labels = labels.to(DEVICE)

            # Measure model forward-pass time only.

            inference_start = time.perf_counter()

            outputs = model(images)

            total_inference_time += (
                time.perf_counter() - inference_start
            )

            if not torch.isfinite(outputs).all().item():

                raise RuntimeError(
                    "Invalid model outputs detected."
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

            batch_size = labels.size(0)

            running_loss += (
                loss.item() * batch_size
            )

            correct_predictions += (
                predictions == labels
            ).sum().item()

            total_samples += batch_size

            all_labels.extend(
                labels.cpu().tolist()
            )

            all_predictions.extend(
                predictions.cpu().tolist()
            )

            all_probabilities.extend(
                probabilities.cpu().tolist()
            )

            if (
                batch_index == 1
                or batch_index % 10 == 0
                or batch_index == len(test_loader)
            ):

                elapsed = (
                    time.perf_counter()
                    - evaluation_start
                )

                progress = (
                    batch_index
                    / len(test_loader)
                    * 100
                )

                current_accuracy = (
                    correct_predictions
                    / total_samples
                    * 100
                )

                print(
                    f"Batch {batch_index}/{len(test_loader)} "
                    f"| Progress: {progress:.2f}% "
                    f"| Accuracy: {current_accuracy:.2f}% "
                    f"| Elapsed: {elapsed:.2f}s",
                    flush=True
                )

    if total_samples != len(test_loader.dataset):

        raise RuntimeError(
            "Not all test images were evaluated."
        )

    evaluation_time = (
        time.perf_counter() - evaluation_start
    )

    test_loss = (
        running_loss / total_samples
    )

    return {

        "labels": np.asarray(
            all_labels,
            dtype=np.int64
        ),

        "predictions": np.asarray(
            all_predictions,
            dtype=np.int64
        ),

        "probabilities": np.asarray(
            all_probabilities,
            dtype=np.float64
        ),

        "test_loss": test_loss,

        "total_samples": total_samples,

        "correct_predictions": correct_predictions,

        "incorrect_predictions": (
            total_samples - correct_predictions
        ),

        "total_inference_time_seconds": (
            total_inference_time
        ),

        "evaluation_time_seconds": evaluation_time,

        "average_inference_time_ms": (
            total_inference_time
            / total_samples
            * 1000
        )
    }


# ==========================================================
# 7. SAFE DIVISION
# ==========================================================

def safe_divide(numerator, denominator):

    if denominator == 0:

        return 0.0

    return float(
        numerator / denominator
    )


# ==========================================================
# 8. CALCULATE CONFUSION MATRIX
# ==========================================================

def calculate_confusion_matrix(
    actual_labels,
    predicted_labels
):

    matrix = np.zeros(
        (NUM_CLASSES, NUM_CLASSES),
        dtype=np.int64
    )

    for actual, predicted in zip(
        actual_labels,
        predicted_labels
    ):

        matrix[actual, predicted] += 1

    return matrix


# ==========================================================
# 9. CALCULATE CLASS-SPECIFIC METRICS
# ==========================================================

def calculate_classification_metrics(matrix):

    class_metrics = {}

    total_samples = int(matrix.sum())

    for class_index, class_name in enumerate(
        CLASS_NAMES
    ):

        tp = int(
            matrix[class_index, class_index]
        )

        fp = int(
            matrix[:, class_index].sum() - tp
        )

        fn = int(
            matrix[class_index, :].sum() - tp
        )

        tn = (
            total_samples - tp - fp - fn
        )

        precision = safe_divide(
            tp,
            tp + fp
        )

        recall = safe_divide(
            tp,
            tp + fn
        )

        specificity = safe_divide(
            tn,
            tn + fp
        )

        f1_score = safe_divide(
            2 * precision * recall,
            precision + recall
        )

        class_metrics[class_name] = {

            "precision": precision * 100,

            "recall": recall * 100,

            "f1_score": f1_score * 100,

            "specificity": specificity * 100,

            "support": tp + fn,

            "true_positive": tp,

            "false_positive": fp,

            "false_negative": fn,

            "true_negative": tn
        }

    # ------------------------------------------------------
    # Calculate weighted and macro averages
    # ------------------------------------------------------

    weighted_metrics = {}

    macro_metrics = {}

    for metric in [
        "precision",
        "recall",
        "f1_score"
    ]:

        weighted_metrics[metric] = sum(

            class_metrics[name][metric]
            * class_metrics[name]["support"]

            for name in CLASS_NAMES

        ) / total_samples

        macro_metrics[metric] = sum(

            class_metrics[name][metric]

            for name in CLASS_NAMES

        ) / NUM_CLASSES

    accuracy = (
        np.trace(matrix)
        / total_samples
        * 100
    )

    return {

        "accuracy": float(accuracy),

        "class_metrics": class_metrics,

        "weighted_average": weighted_metrics,

        "macro_average": macro_metrics
    }


# ==========================================================
# 10. CALCULATE ROC AND PRECISION-RECALL CURVES
# ==========================================================

def calculate_binary_curves(
    actual_labels,
    positive_probabilities
):

    # Parasitized is treated as the positive class.

    binary_labels = (
        actual_labels == POSITIVE_CLASS
    ).astype(np.int64)

    total_positive = int(
        binary_labels.sum()
    )

    total_negative = (
        len(binary_labels) - total_positive
    )

    if total_positive == 0 or total_negative == 0:

        raise ValueError(
            "ROC and PR evaluation require both classes."
        )

    # Sort predicted probabilities in descending order.

    sorted_indices = np.argsort(
        -positive_probabilities,
        kind="stable"
    )

    sorted_scores = positive_probabilities[
        sorted_indices
    ]

    sorted_labels = binary_labels[
        sorted_indices
    ]

    # Group equal scores to handle tied probabilities.

    distinct_indices = np.where(
        np.diff(sorted_scores) != 0
    )[0]

    threshold_indices = np.concatenate(
        (
            distinct_indices,
            [len(sorted_scores) - 1]
        )
    )

    true_positives = np.cumsum(
        sorted_labels
    )[threshold_indices]

    false_positives = (
        threshold_indices + 1 - true_positives
    )

    # ------------------------------------------------------
    # ROC curve
    # ------------------------------------------------------

    true_positive_rate = (
        true_positives / total_positive
    )

    false_positive_rate = (
        false_positives / total_negative
    )

    true_positive_rate = np.concatenate(
        ([0.0], true_positive_rate)
    )

    false_positive_rate = np.concatenate(
        ([0.0], false_positive_rate)
    )

    # Trapezoidal integration for ROC-AUC.

    roc_auc = np.sum(

        np.diff(false_positive_rate)

        * (

            true_positive_rate[:-1]
            + true_positive_rate[1:]

        ) / 2

    )

    # ------------------------------------------------------
    # Precision-recall curve
    # ------------------------------------------------------

    precision = (

        true_positives

        / (true_positives + false_positives)
    )

    recall = (
        true_positives / total_positive
    )

    precision = np.concatenate(
        ([1.0], precision)
    )

    recall = np.concatenate(
        ([0.0], recall)
    )

    # Average precision uses recall-weighted precision,
    # rather than trapezoidal integration.

    average_precision = np.sum(

        np.diff(recall)

        * precision[1:]
    )

    return {

        "false_positive_rate": false_positive_rate,

        "true_positive_rate": true_positive_rate,

        "roc_auc": float(roc_auc),

        "precision": precision,

        "recall": recall,

        "average_precision": float(
            average_precision
        ),

        "positive_prevalence": (
            total_positive / len(binary_labels)
        )
    }


# ==========================================================
# 11. GENERATE CONFUSION MATRIX GRAPH
# ==========================================================

def generate_confusion_matrix_graph(matrix):

    fig, ax = plt.subplots(
        figsize=(7, 6)
    )

    image = ax.imshow(
        matrix,
        cmap="Blues"
    )

    fig.colorbar(
        image,
        ax=ax
    )

    ax.set_xticks(
        range(NUM_CLASSES),
        labels=CLASS_NAMES
    )

    ax.set_yticks(
        range(NUM_CLASSES),
        labels=CLASS_NAMES
    )

    ax.set_xlabel("Predicted Class")

    ax.set_ylabel("Actual Class")

    ax.set_title(
        "ConvNeXt-Tiny - Confusion Matrix"
    )

    threshold = matrix.max() / 2

    for row in range(NUM_CLASSES):

        for column in range(NUM_CLASSES):

            count = matrix[row, column]

            row_percentage = safe_divide(
                count,
                matrix[row].sum()
            ) * 100

            ax.text(
                column,
                row,
                f"{count}\n({row_percentage:.2f}%)",
                ha="center",
                va="center",
                fontsize=13,
                fontweight="bold",
                color=(
                    "white"
                    if count > threshold
                    else "black"
                )
            )

    fig.tight_layout()

    fig.savefig(
        CONFUSION_MATRIX_FILE,
        dpi=200,
        bbox_inches="tight"
    )

    plt.close(fig)


# ==========================================================
# 12. GENERATE ROC CURVE
# ==========================================================

def generate_roc_curve(curves):

    plt.figure(figsize=(8, 6))

    plt.plot(

        curves["false_positive_rate"],

        curves["true_positive_rate"],

        color="#2563eb",

        linewidth=2,

        label=(
            f"ConvNeXt-Tiny "
            f"(AUC = {curves['roc_auc']:.4f})"
        )
    )

    plt.plot(
        [0, 1],
        [0, 1],
        linestyle="--",
        color="gray",
        label="Random classifier"
    )

    plt.xlabel("False Positive Rate")

    plt.ylabel("True Positive Rate")

    plt.title(
        "ConvNeXt-Tiny - ROC Curve"
    )

    plt.xlim(0, 1)

    plt.ylim(0, 1.02)

    plt.grid(alpha=0.25)

    plt.legend(loc="lower right")

    plt.tight_layout()

    plt.savefig(
        ROC_CURVE_FILE,
        dpi=200,
        bbox_inches="tight"
    )

    plt.close()


# ==========================================================
# 13. GENERATE PRECISION-RECALL CURVE
# ==========================================================

def generate_pr_curve(curves):

    plt.figure(figsize=(8, 6))

    plt.step(

        curves["recall"],

        curves["precision"],

        where="pre",

        color="#16a34a",

        linewidth=2,

        label=(
            f"ConvNeXt-Tiny "
            f"(AP = {curves['average_precision']:.4f})"
        )
    )

    plt.axhline(

        y=curves["positive_prevalence"],

        color="gray",

        linestyle="--",

        label="Random classifier baseline"
    )

    plt.xlabel("Recall")

    plt.ylabel("Precision")

    plt.title(
        "ConvNeXt-Tiny - Precision-Recall Curve"
    )

    plt.xlim(0, 1)

    plt.ylim(0, 1.02)

    plt.grid(alpha=0.25)

    plt.legend(loc="lower left")

    plt.tight_layout()

    plt.savefig(
        PR_CURVE_FILE,
        dpi=200,
        bbox_inches="tight"
    )

    plt.close()


# ==========================================================
# 14. GENERATE SAMPLE PREDICTION GRAPHS
# ==========================================================

def plot_prediction_samples(
    indices,
    test_records,
    evaluation,
    output_file,
    title
):

    if len(indices) == 0:

        fig, ax = plt.subplots(
            figsize=(8, 3)
        )

        ax.text(
            0.5,
            0.5,
            "No matching predictions found.",
            ha="center",
            va="center",
            fontsize=14
        )

        ax.axis("off")

        fig.savefig(
            output_file,
            dpi=200,
            bbox_inches="tight"
        )

        plt.close(fig)

        return

    columns = 4

    rows = (
        len(indices) + columns - 1
    ) // columns

    fig, axes = plt.subplots(

        rows,

        columns,

        figsize=(12, rows * 3.5),

        squeeze=False
    )

    axes = axes.flatten()

    for ax in axes:

        ax.axis("off")

    for ax, index in zip(
        axes,
        indices
    ):

        index = int(index)

        image_path = (
            PROJECT_ROOT
            / test_records[index]["path"]
        )

        with Image.open(image_path) as image:

            image = image.convert("RGB")

            ax.imshow(image)

        actual = int(
            evaluation["labels"][index]
        )

        predicted = int(
            evaluation["predictions"][index]
        )

        confidence = float(

            evaluation["probabilities"][
                index,
                predicted
            ] * 100
        )

        correct = actual == predicted

        ax.set_title(

            f"Actual: {CLASS_NAMES[actual]}\n"

            f"Predicted: {CLASS_NAMES[predicted]}\n"

            f"Confidence: {confidence:.2f}%",

            fontsize=10,

            color=(
                "green" if correct else "red"
            )
        )

    fig.suptitle(
        title,
        fontsize=15,
        fontweight="bold"
    )

    fig.tight_layout(
        rect=[0, 0, 1, 0.95]
    )

    fig.savefig(
        output_file,
        dpi=200,
        bbox_inches="tight"
    )

    plt.close(fig)


def generate_sample_predictions(
    test_records,
    evaluation
):

    rng = np.random.default_rng(
        RANDOM_SEED
    )

    correct_indices = np.where(

        evaluation["labels"]

        == evaluation["predictions"]

    )[0]

    incorrect_indices = np.where(

        evaluation["labels"]

        != evaluation["predictions"]

    )[0]

    correct_samples = rng.choice(

        correct_indices,

        size=min(8, len(correct_indices)),

        replace=False
    )

    incorrect_samples = rng.choice(

        incorrect_indices,

        size=min(8, len(incorrect_indices)),

        replace=False
    )

    mixed_samples = np.concatenate(

        (
            correct_samples[:4],
            incorrect_samples[:4]
        )
    )

    plot_prediction_samples(

        mixed_samples,

        test_records,

        evaluation,

        SAMPLE_PREDICTIONS_FILE,

        "ConvNeXt-Tiny - Sample Predictions"
    )

    plot_prediction_samples(

        correct_samples,

        test_records,

        evaluation,

        CORRECT_PREDICTIONS_FILE,

        "ConvNeXt-Tiny - Correct Predictions"
    )

    plot_prediction_samples(

        incorrect_samples,

        test_records,

        evaluation,

        INCORRECT_PREDICTIONS_FILE,

        "ConvNeXt-Tiny - Incorrect Predictions"
    )


# ==========================================================
# 15. SAVE INDIVIDUAL PREDICTIONS
# ==========================================================

def save_predictions_csv(
    test_records,
    evaluation
):

    with PREDICTIONS_FILE.open(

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

            "uninfected_probability",

            "confidence_percentage",

            "correct_prediction"
        ])

        for index, record in enumerate(
            test_records
        ):

            actual = int(
                evaluation["labels"][index]
            )

            predicted = int(
                evaluation["predictions"][index]
            )

            probabilities = (
                evaluation["probabilities"][index]
            )

            writer.writerow([

                record["path"],

                CLASS_NAMES[actual],

                CLASS_NAMES[predicted],

                round(float(probabilities[0]), 8),

                round(float(probabilities[1]), 8),

                round(
                    float(probabilities[predicted])
                    * 100,
                    4
                ),

                actual == predicted
            ])


# ==========================================================
# 16. SAVE CLASSIFICATION REPORT
# ==========================================================

def save_classification_report(
    classification_metrics
):

    lines = [

        "CONVNEXT-TINY CLASSIFICATION REPORT",

        "=" * 75,

        "",

        f"{'Class':<20}"
        f"{'Precision':>12}"
        f"{'Recall':>12}"
        f"{'F1-score':>12}"
        f"{'Support':>12}",

        "-" * 75
    ]

    for class_name in CLASS_NAMES:

        metrics = (
            classification_metrics[
                "class_metrics"
            ][class_name]
        )

        lines.append(

            f"{class_name:<20}"

            f"{metrics['precision']:>11.2f}%"

            f"{metrics['recall']:>11.2f}%"

            f"{metrics['f1_score']:>11.2f}%"

            f"{metrics['support']:>12}"
        )

    lines.append("-" * 75)

    total_support = sum(

        classification_metrics[
            "class_metrics"
        ][name]["support"]

        for name in CLASS_NAMES
    )

    for average_name, key in [

        ("Macro Average", "macro_average"),

        ("Weighted Average", "weighted_average")
    ]:

        metrics = classification_metrics[key]

        lines.append(

            f"{average_name:<20}"

            f"{metrics['precision']:>11.2f}%"

            f"{metrics['recall']:>11.2f}%"

            f"{metrics['f1_score']:>11.2f}%"

            f"{total_support:>12}"
        )

    lines.extend([

        "",

        (
            f"Overall Accuracy: "
            f"{classification_metrics['accuracy']:.2f}%"
        ),

        "",

        "All classification scores are percentages.",

        "=" * 75
    ])

    report = "\n".join(lines)

    REPORT_FILE.write_text(
        report,
        encoding="utf-8"
    )

    print("\n" + report)


# ==========================================================
# 17. SAVE EVALUATION METRICS
# ==========================================================

def save_metrics(metrics):

    temporary_file = METRICS_FILE.with_suffix(
        ".tmp"
    )

    with temporary_file.open(

        "w",

        encoding="utf-8"

    ) as file:

        json.dump(

            metrics,

            file,

            indent=4,

            allow_nan=False
        )

    temporary_file.replace(
        METRICS_FILE
    )


# ==========================================================
# 18. DISPLAY FINAL EVALUATION RESULTS
# ==========================================================

def display_final_results(metrics):

    print("\n" + "=" * 75)

    print("CONVNEXT-TINY EVALUATION COMPLETED")

    print("=" * 75)

    print(
        "Model                 :",
        metrics["model"]
    )

    print(
        "Testing images        :",
        metrics["test_images"]
    )

    print(
        "Correct predictions   :",
        metrics["correct_predictions"]
    )

    print(
        "Incorrect predictions :",
        metrics["incorrect_predictions"]
    )

    print(
        f"Test loss             : "
        f"{metrics['test_loss']:.4f}"
    )

    print(
        f"Test accuracy         : "
        f"{metrics['accuracy']:.2f}%"
    )

    print(
        f"Weighted precision    : "
        f"{metrics['precision']:.2f}%"
    )

    print(
        f"Weighted recall       : "
        f"{metrics['recall']:.2f}%"
    )

    print(
        f"Weighted F1-score     : "
        f"{metrics['f1_score']:.2f}%"
    )

    print(
        f"Sensitivity           : "
        f"{metrics['sensitivity']:.2f}%"
    )

    print(
        f"Specificity           : "
        f"{metrics['specificity']:.2f}%"
    )

    print(
        f"ROC-AUC               : "
        f"{metrics['roc_auc']:.2f}%"
    )

    print(
        f"Average precision     : "
        f"{metrics['average_precision']:.2f}%"
    )

    print(
        f"Best val accuracy     : "
        f"{metrics['best_validation_accuracy']:.2f}%"
    )

    print(
        f"Target test accuracy  : "
        f"{metrics['target_accuracy']:.2f}%"
    )

    print(
        "Target achieved       :",
        metrics["target_achieved"]
    )

    print(
        f"Inference time/image  : "
        f"{metrics['average_inference_time_ms']:.2f} ms"
    )

    print(
        f"Evaluation time       : "
        f"{metrics['evaluation_time_seconds']:.2f}s"
    )

    print("\nConfusion matrix:")

    print(
        np.asarray(
            metrics["confusion_matrix"]
        )
    )

    print("\nResults saved in:")

    print(RESULTS_DIR)

    print("=" * 75)


# ==========================================================
# 19. MAIN EVALUATION PROGRAM
# ==========================================================

def main():

    initialize_environment()

    print("=" * 75)

    print("MALARIA CELL RECOGNITION - CONVNEXT-TINY EVALUATION")

    print("=" * 75)

    print("Device:", DEVICE)

    print("Image size:", IMAGE_SIZE)

    print("Batch size:", BATCH_SIZE)

    print("CPU threads:", CPU_THREADS)

    # ------------------------------------------------------
    # Load trained model
    # ------------------------------------------------------

    model, checkpoint = load_trained_model()

    # ------------------------------------------------------
    # Load independent test dataset
    # ------------------------------------------------------

    (
        test_loader,
        test_records,
        class_distribution
    ) = create_test_dataloader()

    # ------------------------------------------------------
    # Perform model inference
    # ------------------------------------------------------

    evaluation = evaluate_model(
        model,
        test_loader
    )

    # ------------------------------------------------------
    # Calculate confusion matrix
    # ------------------------------------------------------

    matrix = calculate_confusion_matrix(

        evaluation["labels"],

        evaluation["predictions"]
    )

    # ------------------------------------------------------
    # Calculate classification metrics
    # ------------------------------------------------------

    classification_metrics = (
        calculate_classification_metrics(matrix)
    )

    # ------------------------------------------------------
    # Calculate ROC and PR curves
    # ------------------------------------------------------

    curves = calculate_binary_curves(

        evaluation["labels"],

        evaluation["probabilities"][:, POSITIVE_CLASS]
    )

    # ------------------------------------------------------
    # Extract malaria-specific metrics
    # ------------------------------------------------------

    parasitized_metrics = (
        classification_metrics[
            "class_metrics"
        ]["Parasitized"]
    )

    weighted_metrics = (
        classification_metrics["weighted_average"]
    )

    accuracy = (
        classification_metrics["accuracy"]
    )

    # ------------------------------------------------------
    # Prepare final evaluation metrics
    # ------------------------------------------------------

    metrics = {

        "model": MODEL_NAME,

        "device": str(DEVICE),

        "image_size": IMAGE_SIZE,

        "batch_size": BATCH_SIZE,

        "num_classes": NUM_CLASSES,

        "class_names": CLASS_NAMES,

        "class_to_index": CLASS_TO_INDEX,

        "positive_class": "Parasitized",

        "test_images": evaluation["total_samples"],

        "test_batches": len(test_loader),

        "class_distribution": class_distribution,

        "correct_predictions": (
            evaluation["correct_predictions"]
        ),

        "incorrect_predictions": (
            evaluation["incorrect_predictions"]
        ),

        "test_loss": evaluation["test_loss"],

        "accuracy": accuracy,

        "precision": weighted_metrics["precision"],

        "recall": weighted_metrics["recall"],

        "f1_score": weighted_metrics["f1_score"],

        "averaging_method": "weighted",

        "sensitivity": (
            parasitized_metrics["recall"]
        ),

        "specificity": (
            parasitized_metrics["specificity"]
        ),

        "parasitized_precision": (
            parasitized_metrics["precision"]
        ),

        "parasitized_f1_score": (
            parasitized_metrics["f1_score"]
        ),

        "roc_auc": curves["roc_auc"] * 100,

        "average_precision": (
            curves["average_precision"] * 100
        ),

        "roc_auc_fraction": curves["roc_auc"],

        "average_precision_fraction": (
            curves["average_precision"]
        ),

        "confusion_matrix": matrix.tolist(),

        "true_positive": int(matrix[0, 0]),

        "false_negative": int(matrix[0, 1]),

        "false_positive": int(matrix[1, 0]),

        "true_negative": int(matrix[1, 1]),

        "classification_report": (
            classification_metrics["class_metrics"]
        ),

        "macro_average": (
            classification_metrics["macro_average"]
        ),

        "weighted_average": weighted_metrics,

        "metric_unit": "percentage",

        "best_epoch": checkpoint["epoch"],

        "best_validation_accuracy": (
            checkpoint["validation_accuracy"]
        ),

        "training_phase": (
            checkpoint["training_phase"]
        ),

        "target_accuracy": TARGET_ACCURACY,

        "target_achieved": (
            accuracy >= TARGET_ACCURACY
        ),

        "total_inference_time_seconds": (
            evaluation["total_inference_time_seconds"]
        ),

        "average_inference_time_ms": (
            evaluation["average_inference_time_ms"]
        ),

        "evaluation_time_seconds": (
            evaluation["evaluation_time_seconds"]
        ),

        "normalization_mean": IMAGENET_MEAN,

        "normalization_std": IMAGENET_STD,

        "data_augmentation": False,

        "model_file": str(
            MODEL_FILE.relative_to(PROJECT_ROOT)
        ),

        "evaluated_at": datetime.now().isoformat()
    }

    # ------------------------------------------------------
    # Generate evaluation graphs
    # ------------------------------------------------------

    print("\nGenerating evaluation graphs...")

    generate_confusion_matrix_graph(matrix)

    generate_roc_curve(curves)

    generate_pr_curve(curves)

    generate_sample_predictions(
        test_records,
        evaluation
    )

    print("Evaluation graphs generated successfully.")

    # ------------------------------------------------------
    # Save evaluation files
    # ------------------------------------------------------

    save_predictions_csv(
        test_records,
        evaluation
    )

    save_classification_report(
        classification_metrics
    )

    save_metrics(metrics)

    # ------------------------------------------------------
    # Display final results
    # ------------------------------------------------------

    display_final_results(metrics)


# ==========================================================
# 20. PROGRAM ENTRY POINT
# ==========================================================

if __name__ == "__main__":

    main()
