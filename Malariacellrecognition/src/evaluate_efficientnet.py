
import json
import csv
import time

from pathlib import Path
from datetime import datetime

import numpy as np

import torch
import torch.nn as nn

import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt

from PIL import Image

from efficientnet_model import (
    build_efficientnet_model
)

from modern_models_dataset import (
    get_dataloaders,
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
    / "efficientnet"
    / "best_model.pth"
)

RESULTS_DIR = (
    PROJECT_ROOT
    / "results"
    / "evaluation"
    / "efficientnet"
)

METRICS_FILE = RESULTS_DIR / "metrics.json"

SUMMARY_FILE = (
    RESULTS_DIR / "evaluation_summary.json"
)

CLASSIFICATION_REPORT_FILE = (
    RESULTS_DIR / "classification_report.json"
)

CONFUSION_MATRIX_FILE = (
    RESULTS_DIR / "confusion_matrix.png"
)

ROC_CURVE_FILE = (
    RESULTS_DIR / "roc_curve.png"
)

PR_CURVE_FILE = (
    RESULTS_DIR / "pr_curve.png"
)

METRICS_GRAPH_FILE = (
    RESULTS_DIR / "performance_metrics.png"
)

PREDICTIONS_FILE = (
    RESULTS_DIR / "predictions.csv"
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

MODEL_NAME = "EfficientNet-B0"

IMAGE_SIZE = 128

BATCH_SIZE = 16

CPU_THREADS = 4

RANDOM_SEED = 42

DEVICE = torch.device("cpu")

CLASS_NAMES = [
    "Parasitized",
    "Uninfected"
]

INDEX_TO_CLASS = {
    0: "Parasitized",
    1: "Uninfected"
}

POSITIVE_CLASS = 0

NEGATIVE_CLASS = 1


# ==========================================================
# 3. INITIALIZE ENVIRONMENT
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
            f"Trained model not found:\n"
            f"{MODEL_FILE}\n"
            f"Execute train_efficientnet.py first."
        )


# ==========================================================
# 4. SAFE DIVISION
# ==========================================================

def safe_divide(numerator, denominator):

    if denominator == 0:

        return 0.0

    return float(numerator / denominator)


# ==========================================================
# 5. SAVE JSON FILE
# ==========================================================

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
# 6. LOAD TRAINED MODEL
# ==========================================================

def load_trained_model():

    print("\nLoading trained EfficientNet-B0...")

    checkpoint = torch.load(

        MODEL_FILE,

        map_location=DEVICE,

        weights_only=True
    )

    # Verify checkpoint configuration

    if checkpoint.get("model_name") != MODEL_NAME:

        raise ValueError(
            "Checkpoint belongs to a different model."
        )

    if checkpoint.get("image_size") != IMAGE_SIZE:

        raise ValueError(
            "Checkpoint image size does not match "
            "evaluation image size."
        )

    if checkpoint.get("class_to_index") != CLASS_TO_INDEX:

        raise ValueError(
            "Checkpoint class mapping does not match."
        )

    if checkpoint.get("normalization_mean") != IMAGENET_MEAN:

        raise ValueError(
            "Checkpoint normalization mean does not match."
        )

    if checkpoint.get("normalization_std") != IMAGENET_STD:

        raise ValueError(
            "Checkpoint normalization std does not match."
        )

    # Pretrained weights are not downloaded again.
    # The complete trained weights are in the checkpoint.

    model = build_efficientnet_model(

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
        checkpoint.get("epoch")
    )

    print(
        "Best validation accuracy:",
        f"{checkpoint['validation_accuracy']:.2f}%"
    )

    print(
        "Training phase:",
        checkpoint.get("training_phase")
    )

    return model, checkpoint


# ==========================================================
# 7. PERFORM MODEL INFERENCE
# ==========================================================

def evaluate_model(model, test_loader):

    criterion = nn.CrossEntropyLoss()

    all_labels = []

    all_predictions = []

    all_probabilities = []

    running_loss = 0.0

    total_samples = 0

    total_correct = 0

    inference_time = 0.0

    total_start_time = time.perf_counter()

    total_batches = len(test_loader)

    model.eval()

    print("\n" + "=" * 75)

    print("EVALUATING EFFICIENTNET-B0")

    print("=" * 75)

    with torch.inference_mode():

        for batch_index, (images, labels) in enumerate(
            test_loader,
            start=1
        ):

            images = images.to(DEVICE)

            labels = labels.to(DEVICE)

            # Measure model forward-pass time

            inference_start = time.perf_counter()

            outputs = model(images)

            inference_time += (
                time.perf_counter()
                - inference_start
            )

            loss = criterion(
                outputs,
                labels
            )

            if not torch.isfinite(loss).item():

                raise RuntimeError(
                    "Invalid evaluation loss detected."
                )

            probabilities = torch.softmax(
                outputs,
                dim=1
            )

            predictions = torch.argmax(
                probabilities,
                dim=1
            )

            batch_size = labels.size(0)

            running_loss += (
                loss.item() * batch_size
            )

            total_samples += batch_size

            total_correct += (
                predictions == labels
            ).sum().item()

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
                or batch_index == total_batches
            ):

                current_accuracy = (
                    total_correct
                    / total_samples
                    * 100
                )

                progress = (
                    batch_index
                    / total_batches
                    * 100
                )

                print(
                    f"Batch {batch_index}/{total_batches} "
                    f"| Progress: {progress:.2f}% "
                    f"| Accuracy: {current_accuracy:.2f}%",
                    flush=True
                )

    total_evaluation_time = (
        time.perf_counter()
        - total_start_time
    )

    if total_samples != len(test_loader.dataset):

        raise RuntimeError(
            "Not all testing images were evaluated."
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

        "test_loss": (
            running_loss / total_samples
        ),

        "total_samples": total_samples,

        "correct_predictions": total_correct,

        "incorrect_predictions": (
            total_samples - total_correct
        ),

        "inference_time_seconds": inference_time,

        "evaluation_time_seconds": (
            total_evaluation_time
        ),

        "average_inference_time_ms": (
            inference_time / total_samples * 1000
        ),

        "images_per_second": safe_divide(
            total_samples,
            inference_time
        )
    }


# ==========================================================
# 8. CALCULATE CONFUSION MATRIX
# ==========================================================

def calculate_confusion_matrix(
    labels,
    predictions
):

    matrix = np.zeros(
        (2, 2),
        dtype=np.int64
    )

    np.add.at(
        matrix,
        (labels, predictions),
        1
    )

    return matrix


# ==========================================================
# 9. CALCULATE CLASSIFICATION METRICS
# ==========================================================

def calculate_metrics(
    labels,
    predictions,
    matrix
):

    # Class order:
    # 0 = Parasitized (positive)
    # 1 = Uninfected (negative)

    tp = int(matrix[0, 0])

    fn = int(matrix[0, 1])

    fp = int(matrix[1, 0])

    tn = int(matrix[1, 1])

    total = tp + tn + fp + fn

    accuracy = safe_divide(
        tp + tn,
        total
    )

    sensitivity = safe_divide(
        tp,
        tp + fn
    )

    specificity = safe_divide(
        tn,
        tn + fp
    )

    positive_precision = safe_divide(
        tp,
        tp + fp
    )

    positive_f1 = safe_divide(

        2 * positive_precision * sensitivity,

        positive_precision + sensitivity
    )

    false_positive_rate = safe_divide(
        fp,
        fp + tn
    )

    false_negative_rate = safe_divide(
        fn,
        fn + tp
    )

    # ------------------------------------------------------
    # Class-wise precision, recall and F1-score
    # ------------------------------------------------------

    classification_report = {}

    precision_values = []

    recall_values = []

    f1_values = []

    support_values = []

    for class_index, class_name in enumerate(
        CLASS_NAMES
    ):

        class_tp = int(
            matrix[class_index, class_index]
        )

        class_fp = int(
            matrix[:, class_index].sum()
            - class_tp
        )

        class_fn = int(
            matrix[class_index, :].sum()
            - class_tp
        )

        support = int(
            matrix[class_index, :].sum()
        )

        precision = safe_divide(
            class_tp,
            class_tp + class_fp
        )

        recall = safe_divide(
            class_tp,
            class_tp + class_fn
        )

        f1_score = safe_divide(

            2 * precision * recall,

            precision + recall
        )

        precision_values.append(precision)

        recall_values.append(recall)

        f1_values.append(f1_score)

        support_values.append(support)

        classification_report[class_name] = {

            "precision": precision * 100,

            "recall": recall * 100,

            "f1_score": f1_score * 100,

            "support": support
        }

    # ------------------------------------------------------
    # Macro averages
    # ------------------------------------------------------

    macro_precision = float(
        np.mean(precision_values)
    )

    macro_recall = float(
        np.mean(recall_values)
    )

    macro_f1 = float(
        np.mean(f1_values)
    )

    # ------------------------------------------------------
    # Weighted averages
    # ------------------------------------------------------

    weighted_precision = float(

        np.average(

            precision_values,

            weights=support_values
        )
    )

    weighted_recall = float(

        np.average(

            recall_values,

            weights=support_values
        )
    )

    weighted_f1 = float(

        np.average(

            f1_values,

            weights=support_values
        )
    )

    classification_report["macro_avg"] = {

        "precision": macro_precision * 100,

        "recall": macro_recall * 100,

        "f1_score": macro_f1 * 100,

        "support": total
    }

    classification_report["weighted_avg"] = {

        "precision": weighted_precision * 100,

        "recall": weighted_recall * 100,

        "f1_score": weighted_f1 * 100,

        "support": total
    }

    classification_report["accuracy"] = (
        accuracy * 100
    )

    metrics = {

        "accuracy": accuracy * 100,

        "precision": weighted_precision * 100,

        "recall": weighted_recall * 100,

        "f1_score": weighted_f1 * 100,

        "macro_precision": macro_precision * 100,

        "macro_recall": macro_recall * 100,

        "macro_f1_score": macro_f1 * 100,

        "sensitivity": sensitivity * 100,

        "specificity": specificity * 100,

        "positive_class_precision": (
            positive_precision * 100
        ),

        "positive_class_f1_score": (
            positive_f1 * 100
        ),

        "false_positive_rate": (
            false_positive_rate * 100
        ),

        "false_negative_rate": (
            false_negative_rate * 100
        ),

        "balanced_accuracy": (
            (sensitivity + specificity) / 2 * 100
        ),

        "true_positives": tp,

        "true_negatives": tn,

        "false_positives": fp,

        "false_negatives": fn,

        "confusion_matrix": matrix.tolist()
    }

    return metrics, classification_report


# ==========================================================
# 10. CALCULATE ROC AND PRECISION-RECALL CURVES
#     WITHOUT SCIKIT-LEARN
# ==========================================================

def calculate_binary_curves(
    labels,
    scores
):

    # Convert Parasitized to binary positive label 1

    binary_labels = (
        labels == POSITIVE_CLASS
    ).astype(np.int64)

    if not np.isfinite(scores).all():

        raise ValueError(
            "Invalid prediction probabilities."
        )

    positive_count = int(
        binary_labels.sum()
    )

    negative_count = int(
        len(binary_labels) - positive_count
    )

    if positive_count == 0 or negative_count == 0:

        raise ValueError(
            "Both classes are required for ROC evaluation."
        )

    # Sort probabilities in descending order

    sorted_indices = np.argsort(
        -scores,
        kind="stable"
    )

    sorted_scores = scores[sorted_indices]

    sorted_labels = binary_labels[sorted_indices]

    # Group identical scores into common thresholds

    distinct_indices = np.where(
        np.diff(sorted_scores) != 0
    )[0]

    threshold_indices = np.concatenate([

        distinct_indices,

        np.array(
            [len(sorted_scores) - 1]
        )
    ])

    true_positives = np.cumsum(
        sorted_labels
    )[threshold_indices]

    false_positives = (

        threshold_indices + 1

        - true_positives
    )

    # ------------------------------------------------------
    # ROC curve
    # ------------------------------------------------------

    tpr = np.concatenate([

        [0.0],

        true_positives / positive_count
    ])

    fpr = np.concatenate([

        [0.0],

        false_positives / negative_count
    ])

    # Trapezoidal integration

    roc_auc = float(

        np.sum(

            np.diff(fpr)

            * (tpr[:-1] + tpr[1:])

            / 2
        )
    )

    # ------------------------------------------------------
    # Precision-recall curve
    # ------------------------------------------------------

    precision = (

        true_positives

        / (true_positives + false_positives)
    )

    recall = (
        true_positives / positive_count
    )

    precision = np.concatenate([

        [1.0],

        precision
    ])

    recall = np.concatenate([

        [0.0],

        recall
    ])

    # Average precision using step-wise integration

    average_precision = float(

        np.sum(

            np.diff(recall)

            * precision[1:]
        )
    )

    return {

        "fpr": fpr,

        "tpr": tpr,

        "roc_auc": roc_auc,

        "precision": precision,

        "recall": recall,

        "average_precision": average_precision
    }


# ==========================================================
# 11. GENERATE CONFUSION MATRIX GRAPH
# ==========================================================

def plot_confusion_matrix(matrix):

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

    threshold = matrix.max() / 2

    for row in range(2):

        for column in range(2):

            value = matrix[row, column]

            ax.text(

                column,

                row,

                str(value),

                ha="center",

                va="center",

                fontsize=18,

                fontweight="bold",

                color=(
                    "white"
                    if value > threshold
                    else "black"
                )
            )

    ax.set_xticks([0, 1])

    ax.set_yticks([0, 1])

    ax.set_xticklabels(CLASS_NAMES)

    ax.set_yticklabels(CLASS_NAMES)

    ax.set_xlabel("Predicted Class")

    ax.set_ylabel("Actual Class")

    ax.set_title(
        "EfficientNet-B0 Confusion Matrix"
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

def plot_roc_curve(curves):

    plt.figure(figsize=(8, 6))

    plt.plot(

        curves["fpr"],

        curves["tpr"],

        color="#2563eb",

        linewidth=2.5,

        label=(
            f"EfficientNet-B0 "
            f"(AUC = {curves['roc_auc']:.4f})"
        )
    )

    plt.plot(

        [0, 1],

        [0, 1],

        linestyle="--",

        color="#64748b",

        label="Random Classifier"
    )

    plt.xlabel("False Positive Rate")

    plt.ylabel("True Positive Rate")

    plt.title(
        "EfficientNet-B0 ROC Curve"
    )

    plt.xlim(0, 1)

    plt.ylim(0, 1.05)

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

def plot_precision_recall_curve(
    curves,
    positive_prevalence
):

    plt.figure(figsize=(8, 6))

    plt.step(

        curves["recall"],

        curves["precision"],

        where="pre",

        linewidth=2.5,

        color="#16a34a",

        label=(
            f"EfficientNet-B0 "
            f"(AP = "
            f"{curves['average_precision']:.4f})"
        )
    )

    plt.axhline(

        y=positive_prevalence,

        linestyle="--",

        color="#64748b",

        label="Positive Class Prevalence"
    )

    plt.xlabel("Recall")

    plt.ylabel("Precision")

    plt.title(
        "EfficientNet-B0 Precision-Recall Curve"
    )

    plt.xlim(0, 1)

    plt.ylim(0, 1.05)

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
# 14. GENERATE PERFORMANCE METRICS GRAPH
# ==========================================================

def plot_performance_metrics(metrics):

    names = [

        "Accuracy",

        "Precision",

        "Recall",

        "F1-score",

        "Sensitivity",

        "Specificity",

        "ROC-AUC",

        "Average Precision"
    ]

    values = [

        metrics["accuracy"],

        metrics["precision"],

        metrics["recall"],

        metrics["f1_score"],

        metrics["sensitivity"],

        metrics["specificity"],

        metrics["roc_auc"],

        metrics["average_precision"]
    ]

    fig, ax = plt.subplots(
        figsize=(11, 6)
    )

    bars = ax.bar(

        names,

        values,

        color=[

            "#2563eb",

            "#0d9488",

            "#16a34a",

            "#9333ea",

            "#0891b2",

            "#ea580c",

            "#4f46e5",

            "#64748b"
        ]
    )

    for bar, value in zip(
        bars,
        values
    ):

        ax.text(

            bar.get_x()
            + bar.get_width() / 2,

            value + 0.7,

            f"{value:.2f}%",

            ha="center",

            fontsize=10
        )

    ax.axhline(

        y=90,

        linestyle="--",

        color="#dc2626",

        label="90% Reference"
    )

    ax.set_ylim(0, 110)

    ax.set_ylabel("Percentage (%)")

    ax.set_title(
        "EfficientNet-B0 Evaluation Metrics"
    )

    ax.tick_params(
        axis="x",
        rotation=25
    )

    ax.grid(
        axis="y",
        alpha=0.2
    )

    ax.legend()

    fig.tight_layout()

    fig.savefig(

        METRICS_GRAPH_FILE,

        dpi=200,

        bbox_inches="tight"
    )

    plt.close(fig)


# ==========================================================
# 15. SAVE INDIVIDUAL PREDICTIONS
# ==========================================================

def save_predictions(
    records,
    labels,
    predictions,
    probabilities
):

    if len(records) != len(labels):

        raise ValueError(
            "Prediction count does not match dataset."
        )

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

        for index, record in enumerate(records):

            actual = int(
                labels[index]
            )

            predicted = int(
                predictions[index]
            )

            confidence = float(

                probabilities[index, predicted]

                * 100
            )

            writer.writerow([

                record["path"],

                INDEX_TO_CLASS[actual],

                INDEX_TO_CLASS[predicted],

                round(
                    float(probabilities[index, 0]),
                    6
                ),

                round(
                    float(probabilities[index, 1]),
                    6
                ),

                round(confidence, 4),

                actual == predicted
            ])


# ==========================================================
# 16. GENERATE SAMPLE PREDICTION IMAGES
# ==========================================================

def plot_sample_predictions(
    records,
    labels,
    predictions,
    probabilities,
    correct=True,
    maximum_images=12
):

    if correct:

        indices = np.where(
            labels == predictions
        )[0]

        output_file = CORRECT_PREDICTIONS_FILE

        title = (
            "EfficientNet-B0 Correct Predictions"
        )

        title_color = "#16a34a"

    else:

        indices = np.where(
            labels != predictions
        )[0]

        output_file = INCORRECT_PREDICTIONS_FILE

        title = (
            "EfficientNet-B0 Incorrect Predictions"
        )

        title_color = "#dc2626"

    if len(indices) == 0:

        fig, ax = plt.subplots(
            figsize=(8, 3)
        )

        ax.text(

            0.5,

            0.5,

            "No matching predictions found.",

            ha="center",

            va="center"
        )

        ax.axis("off")

        fig.savefig(
            output_file,
            dpi=200,
            bbox_inches="tight"
        )

        plt.close(fig)

        return

    rng = np.random.default_rng(
        RANDOM_SEED
    )

    selected_indices = rng.choice(

        indices,

        size=min(
            maximum_images,
            len(indices)
        ),

        replace=False
    )

    columns = 4

    rows = int(
        np.ceil(
            len(selected_indices) / columns
        )
    )

    fig, axes = plt.subplots(

        rows,

        columns,

        figsize=(14, rows * 3.5),

        squeeze=False
    )

    axes = axes.flatten()

    for axis in axes:

        axis.axis("off")

    for axis, index in zip(
        axes,
        selected_indices
    ):

        record = records[int(index)]

        image_path = (
            PROJECT_ROOT / record["path"]
        )

        with Image.open(image_path) as source:

            image = source.convert("RGB")

        actual = int(labels[index])

        predicted = int(predictions[index])

        confidence = float(

            probabilities[index, predicted]

            * 100
        )

        axis.imshow(image)

        axis.set_title(

            f"Actual: {INDEX_TO_CLASS[actual]}\n"

            f"Predicted: {INDEX_TO_CLASS[predicted]}\n"

            f"Confidence: {confidence:.2f}%",

            fontsize=9,

            color=title_color
        )

    fig.suptitle(

        title,

        fontsize=16,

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


# ==========================================================
# 17. DISPLAY CLASSIFICATION REPORT
# ==========================================================

def display_classification_report(report):

    print("\n" + "=" * 75)

    print("CLASSIFICATION REPORT")

    print("=" * 75)

    print(

        f"{'Class':<18}"

        f"{'Precision':>12}"

        f"{'Recall':>12}"

        f"{'F1-score':>12}"

        f"{'Support':>12}"
    )

    print("-" * 75)

    for name in [

        "Parasitized",

        "Uninfected",

        "macro_avg",

        "weighted_avg"
    ]:

        values = report[name]

        print(

            f"{name:<18}"

            f"{values['precision']:>11.2f}%"

            f"{values['recall']:>11.2f}%"

            f"{values['f1_score']:>11.2f}%"

            f"{values['support']:>12}"
        )

    print("-" * 75)


# ==========================================================
# 18. MAIN EVALUATION PROGRAM
# ==========================================================

def main():

    initialize_environment()

    print("=" * 75)

    print("MALARIA CELL RECOGNITION - EFFICIENTNET-B0 EVALUATION")

    print("=" * 75)

    print("Model      :", MODEL_NAME)

    print("Device     :", DEVICE)

    print("Image size :", IMAGE_SIZE)

    print("Batch size :", BATCH_SIZE)

    print("CPU threads:", CPU_THREADS)

    # ------------------------------------------------------
    # Load best trained model
    # ------------------------------------------------------

    model, checkpoint = load_trained_model()

    # ------------------------------------------------------
    # Load testing dataset
    # ------------------------------------------------------

    print("\nLoading testing dataset...")

    _, _, test_loader = get_dataloaders(

        image_size=IMAGE_SIZE,

        batch_size=BATCH_SIZE,

        augment=False,

        train_shuffle=False,

        num_workers=0
    )

    records = test_loader.dataset.records

    print(
        "Testing images:",
        len(test_loader.dataset)
    )

    print(
        "Testing batches:",
        len(test_loader)
    )

    print(

        "Class distribution:",

        test_loader.dataset.get_class_distribution()
    )

    # ------------------------------------------------------
    # Evaluate model
    # ------------------------------------------------------

    evaluation = evaluate_model(

        model,

        test_loader
    )

    labels = evaluation["labels"]

    predictions = evaluation["predictions"]

    probabilities = evaluation["probabilities"]

    # ------------------------------------------------------
    # Calculate confusion matrix
    # ------------------------------------------------------

    matrix = calculate_confusion_matrix(

        labels,

        predictions
    )

    # ------------------------------------------------------
    # Calculate performance metrics
    # ------------------------------------------------------

    metrics, classification_report = (

        calculate_metrics(

            labels,

            predictions,

            matrix
        )
    )

    # ------------------------------------------------------
    # ROC-AUC and average precision
    # ------------------------------------------------------

    parasitized_probabilities = (

        probabilities[:, POSITIVE_CLASS]
    )

    curves = calculate_binary_curves(

        labels,

        parasitized_probabilities
    )

    metrics["roc_auc"] = (

        curves["roc_auc"] * 100
    )

    metrics["average_precision"] = (

        curves["average_precision"] * 100
    )

    # ------------------------------------------------------
    # Additional evaluation information
    # ------------------------------------------------------

    metrics.update({

        "model": MODEL_NAME,

        "test_loss": evaluation["test_loss"],

        "test_images": evaluation["total_samples"],

        "correct_predictions": (
            evaluation["correct_predictions"]
        ),

        "incorrect_predictions": (
            evaluation["incorrect_predictions"]
        ),

        "best_epoch": checkpoint.get("epoch"),

        "best_validation_accuracy": (
            checkpoint["validation_accuracy"]
        ),

        "training_phase": (
            checkpoint.get("training_phase")
        ),

        "positive_class": "Parasitized",

        "negative_class": "Uninfected",

        "averaging_method": "weighted",

        "metric_scale": "percentage",

        "class_to_index": CLASS_TO_INDEX,

        "image_size": IMAGE_SIZE,

        "batch_size": BATCH_SIZE,

        "device": str(DEVICE),

        "inference_time_seconds": (
            evaluation["inference_time_seconds"]
        ),

        "evaluation_time_seconds": (
            evaluation["evaluation_time_seconds"]
        ),

        "average_inference_time_ms": (
            evaluation["average_inference_time_ms"]
        ),

        "images_per_second": (
            evaluation["images_per_second"]
        ),

        "evaluated_at": datetime.now().isoformat()
    })

    # ------------------------------------------------------
    # Verify metrics
    # ------------------------------------------------------

    if int(matrix.sum()) != len(labels):

        raise RuntimeError(
            "Confusion matrix verification failed."
        )

    expected_accuracy = (

        evaluation["correct_predictions"]

        / evaluation["total_samples"]

        * 100
    )

    if not np.isclose(

        metrics["accuracy"],

        expected_accuracy
    ):

        raise RuntimeError(
            "Accuracy verification failed."
        )

    # ------------------------------------------------------
    # Save evaluation JSON files
    # ------------------------------------------------------

    save_json(
        metrics,
        METRICS_FILE
    )

    save_json(

        classification_report,

        CLASSIFICATION_REPORT_FILE
    )

    summary = {

        "model": MODEL_NAME,

        "test_images": metrics["test_images"],

        "accuracy": metrics["accuracy"],

        "precision": metrics["precision"],

        "recall": metrics["recall"],

        "f1_score": metrics["f1_score"],

        "sensitivity": metrics["sensitivity"],

        "specificity": metrics["specificity"],

        "roc_auc": metrics["roc_auc"],

        "average_precision": (
            metrics["average_precision"]
        ),

        "test_loss": metrics["test_loss"],

        "target_test_accuracy": 90.0,

        "target_test_accuracy_achieved": (
            metrics["accuracy"] >= 90.0
        ),

        "correct_predictions": (
            metrics["correct_predictions"]
        ),

        "incorrect_predictions": (
            metrics["incorrect_predictions"]
        ),

        "best_epoch": metrics["best_epoch"],

        "best_validation_accuracy": (
            metrics["best_validation_accuracy"]
        ),

        "evaluation_time_seconds": (
            metrics["evaluation_time_seconds"]
        ),

        "average_inference_time_ms": (
            metrics["average_inference_time_ms"]
        ),

        "checkpoint": str(
            MODEL_FILE.relative_to(PROJECT_ROOT)
        )
    }

    save_json(
        summary,
        SUMMARY_FILE
    )

    # ------------------------------------------------------
    # Generate evaluation graphs
    # ------------------------------------------------------

    print("\nGenerating evaluation graphs...")

    plot_confusion_matrix(matrix)

    plot_roc_curve(curves)

    positive_prevalence = float(

        np.mean(
            labels == POSITIVE_CLASS
        )
    )

    plot_precision_recall_curve(

        curves,

        positive_prevalence
    )

    plot_performance_metrics(metrics)

    # ------------------------------------------------------
    # Save individual predictions
    # ------------------------------------------------------

    save_predictions(

        records,

        labels,

        predictions,

        probabilities
    )

    # ------------------------------------------------------
    # Generate sample prediction images
    # ------------------------------------------------------

    plot_sample_predictions(

        records,

        labels,

        predictions,

        probabilities,

        correct=True
    )

    plot_sample_predictions(

        records,

        labels,

        predictions,

        probabilities,

        correct=False
    )

    # ------------------------------------------------------
    # Display classification report
    # ------------------------------------------------------

    display_classification_report(
        classification_report
    )

    # ------------------------------------------------------
    # Display confusion matrix
    # ------------------------------------------------------

    print("\nCONFUSION MATRIX")

    print(matrix)

    print(

        "True Positives :",

        metrics["true_positives"]
    )

    print(

        "True Negatives :",

        metrics["true_negatives"]
    )

    print(

        "False Positives:",

        metrics["false_positives"]
    )

    print(

        "False Negatives:",

        metrics["false_negatives"]
    )

    # ------------------------------------------------------
    # Display final evaluation results
    # ------------------------------------------------------

    print("\n" + "=" * 75)

    print("EFFICIENTNET-B0 FINAL EVALUATION RESULTS")

    print("=" * 75)

    print(

        f"Testing images       : "

        f"{metrics['test_images']}"
    )

    print(

        f"Correct predictions  : "

        f"{metrics['correct_predictions']}"
    )

    print(

        f"Incorrect predictions: "

        f"{metrics['incorrect_predictions']}"
    )

    print(

        f"Test loss            : "

        f"{metrics['test_loss']:.4f}"
    )

    print(

        f"Accuracy             : "

        f"{metrics['accuracy']:.2f}%"
    )

    print(

        f"Precision (weighted) : "

        f"{metrics['precision']:.2f}%"
    )

    print(

        f"Recall (weighted)    : "

        f"{metrics['recall']:.2f}%"
    )

    print(

        f"F1-score (weighted)  : "

        f"{metrics['f1_score']:.2f}%"
    )

    print(

        f"Sensitivity          : "

        f"{metrics['sensitivity']:.2f}%"
    )

    print(

        f"Specificity          : "

        f"{metrics['specificity']:.2f}%"
    )

    print(

        f"ROC-AUC              : "

        f"{metrics['roc_auc']:.2f}%"
    )

    print(

        f"Average Precision    : "

        f"{metrics['average_precision']:.2f}%"
    )

    print(

        f"Average inference    : "

        f"{metrics['average_inference_time_ms']:.2f} ms/image"
    )

    print(

        f"Images per second    : "

        f"{metrics['images_per_second']:.2f}"
    )

    print(

        f"Evaluation time      : "

        f"{metrics['evaluation_time_seconds']:.2f} seconds"
    )

    print(

        f"90% test target met  : "

        f"{summary['target_test_accuracy_achieved']}"
    )

    print("\nGenerated files:")

    for file_path in sorted(
        RESULTS_DIR.iterdir()
    ):

        if file_path.is_file():

            print(file_path.name)

    print("\n" + "=" * 75)

    print("EFFICIENTNET-B0 EVALUATION COMPLETED SUCCESSFULLY")

    print("=" * 75)


# ==========================================================
# 19. PROGRAM ENTRY POINT
# ==========================================================

if __name__ == "__main__":

    main()
