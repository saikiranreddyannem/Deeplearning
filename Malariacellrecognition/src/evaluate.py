
import json
from pathlib import Path

import torch
import matplotlib.pyplot as plt

from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    roc_auc_score,
    confusion_matrix,
    classification_report,
    roc_curve,
    precision_recall_curve,
    average_precision_score
)

from dataset import create_dataloaders
from ann_model import MalariaANN
from cnn_model import MalariaCNN
from resnet_model import MalariaResNet18


# --------------------------------------------------
# 1. PROJECT CONFIGURATION
# --------------------------------------------------

PROJECT_ROOT = Path(__file__).resolve().parent.parent

MODEL_ROOT = PROJECT_ROOT / "models"

EVALUATION_DIR = (
    PROJECT_ROOT
    / "results"
    / "evaluation"
)

DEVICE = torch.device("cpu")

CLASS_NAMES = [
    "Parasitized",
    "Uninfected"
]

# Class 0: Parasitized
# Class 1: Uninfected

MODEL_CONFIGS = {

    "ann": {
        "checkpoint": MODEL_ROOT / "ann" / "best_model.pth",
        "image_size": 64
    },

    "cnn": {
        "checkpoint": MODEL_ROOT / "cnn" / "best_model.pth",
        "image_size": 128
    },

    "resnet18": {
        "checkpoint": MODEL_ROOT / "resnet18" / "best_model.pth",
        "image_size": 160
    }

}


# --------------------------------------------------
# 2. CREATE EVALUATION DIRECTORIES
# --------------------------------------------------

def create_evaluation_directories():

    EVALUATION_DIR.mkdir(
        parents=True,
        exist_ok=True
    )

    for model_name in MODEL_CONFIGS:

        model_directory = (
            EVALUATION_DIR / model_name
        )

        model_directory.mkdir(
            parents=True,
            exist_ok=True
        )


# --------------------------------------------------
# 3. LOAD MODEL CHECKPOINT
# --------------------------------------------------

def load_checkpoint(model, checkpoint_path):

    if not checkpoint_path.exists():

        raise FileNotFoundError(
            f"Model checkpoint not found: {checkpoint_path}"
        )

    # These are checkpoints created by this project.
    # Support both dictionary checkpoints and raw state_dict.

    try:

        checkpoint = torch.load(
            checkpoint_path,
            map_location=DEVICE,
            weights_only=False
        )

    except TypeError:

        # Compatibility with older PyTorch versions

        checkpoint = torch.load(
            checkpoint_path,
            map_location=DEVICE
        )

    if (
        isinstance(checkpoint, dict)
        and "model_state_dict" in checkpoint
    ):

        state_dict = checkpoint["model_state_dict"]

        saved_epoch = checkpoint.get("epoch")

        saved_accuracy = checkpoint.get(
            "validation_accuracy"
        )

    else:

        # ResNet18 best_model.pth stores
        # the model state_dict directly.

        state_dict = checkpoint

        saved_epoch = None

        saved_accuracy = None

    model.load_state_dict(state_dict)

    model = model.to(DEVICE)

    model.eval()

    return model, saved_epoch, saved_accuracy


# --------------------------------------------------
# 4. CREATE MODEL
# --------------------------------------------------

def create_model(model_name):

    if model_name == "ann":

        model = MalariaANN()

    elif model_name == "cnn":

        model = MalariaCNN()

    elif model_name == "resnet18":

        model = MalariaResNet18(
            num_classes=2,
            pretrained=False,
            freeze_backbone=False
        )

    else:

        raise ValueError(
            f"Unknown model: {model_name}"
        )

    return model


# --------------------------------------------------
# 5. EVALUATE MODEL ON TEST DATASET
# --------------------------------------------------

def evaluate_model(model, test_loader):

    model.eval()

    all_labels = []

    all_predictions = []

    all_probabilities = []

    with torch.inference_mode():

        for images, labels in test_loader:

            images = images.to(DEVICE)

            labels = labels.to(DEVICE)

            # Forward propagation

            outputs = model(images)

            # Convert logits to probabilities

            probabilities = torch.softmax(
                outputs,
                dim=1
            )

            # Predicted class

            predictions = torch.argmax(
                probabilities,
                dim=1
            )

            all_labels.extend(
                labels.cpu().numpy().tolist()
            )

            all_predictions.extend(
                predictions.cpu().numpy().tolist()
            )

            all_probabilities.extend(
                probabilities.cpu().numpy().tolist()
            )

    return (
        all_labels,
        all_predictions,
        all_probabilities
    )


# --------------------------------------------------
# 6. CALCULATE EVALUATION METRICS
# --------------------------------------------------

def calculate_metrics(
    y_true,
    y_pred,
    y_prob
):

    # Convert probabilities into a tensor-like
    # Python list of class probabilities.

    # Parasitized = class 0 (positive class)
    # Uninfected = class 1

    parasitized_true = [
        1 if label == 0 else 0
        for label in y_true
    ]

    parasitized_probability = [
        probability[0]
        for probability in y_prob
    ]

    # Confusion matrix

    cm = confusion_matrix(
        y_true,
        y_pred,
        labels=[0, 1]
    )

    # Classification report

    report = classification_report(
        y_true,
        y_pred,
        labels=[0, 1],
        target_names=CLASS_NAMES,
        output_dict=True,
        zero_division=0
    )

    # Calculate ROC-AUC for Parasitized class

    roc_auc = roc_auc_score(
        parasitized_true,
        parasitized_probability
    )

    # Calculate Average Precision for Parasitized class

    average_precision = average_precision_score(
        parasitized_true,
        parasitized_probability
    )

    metrics = {

        "accuracy": accuracy_score(
            y_true,
            y_pred
        ),

        "macro_precision": precision_score(
            y_true,
            y_pred,
            average="macro",
            zero_division=0
        ),

        "macro_recall": recall_score(
            y_true,
            y_pred,
            average="macro",
            zero_division=0
        ),

        "macro_f1_score": f1_score(
            y_true,
            y_pred,
            average="macro",
            zero_division=0
        ),

        "roc_auc_parasitized": roc_auc,

        "average_precision_parasitized": average_precision,

        "confusion_matrix": cm.tolist(),

        "classification_report": report

    }

    return metrics


# --------------------------------------------------
# 7. GENERATE CONFUSION MATRIX
# --------------------------------------------------

def save_confusion_matrix(
    y_true,
    y_pred,
    output_directory,
    model_name
):

    cm = confusion_matrix(
        y_true,
        y_pred,
        labels=[0, 1]
    )

    fig, ax = plt.subplots(figsize=(7, 6))

    display = plt.matshow(
        cm,
        fignum=fig.number,
        cmap="Blues"
    )

    fig.colorbar(display, ax=ax)

    ax.set_xticks([0, 1])

    ax.set_yticks([0, 1])

    ax.set_xticklabels(CLASS_NAMES)

    ax.set_yticklabels(CLASS_NAMES)

    ax.set_xlabel("Predicted Label")

    ax.set_ylabel("Actual Label")

    ax.set_title(
        f"{model_name.upper()} - Confusion Matrix",
        pad=15
    )

    for i in range(2):

        for j in range(2):

            ax.text(
                j,
                i,
                str(cm[i, j]),
                ha="center",
                va="center"
            )

    plt.tight_layout()

    plt.savefig(
        output_directory / "confusion_matrix.png",
        dpi=300,
        bbox_inches="tight"
    )

    plt.close(fig)


# --------------------------------------------------
# 8. GENERATE ROC CURVE
# --------------------------------------------------

def save_roc_curve(
    y_true,
    y_prob,
    output_directory,
    model_name
):

    # Parasitized is the positive class

    binary_true = [
        1 if label == 0 else 0
        for label in y_true
    ]

    positive_probability = [
        probability[0]
        for probability in y_prob
    ]

    fpr, tpr, thresholds = roc_curve(
        binary_true,
        positive_probability
    )

    auc_score = roc_auc_score(
        binary_true,
        positive_probability
    )

    fig, ax = plt.subplots(figsize=(7, 6))

    ax.plot(
        fpr,
        tpr,
        label=f"ROC-AUC = {auc_score:.4f}"
    )

    ax.plot(
        [0, 1],
        [0, 1],
        linestyle="--",
        label="Random Classifier"
    )

    ax.set_title(
        f"{model_name.upper()} - ROC Curve"
    )

    ax.set_xlabel("False Positive Rate")

    ax.set_ylabel("True Positive Rate")

    ax.legend()

    ax.grid(True)

    plt.tight_layout()

    plt.savefig(
        output_directory / "roc_curve.png",
        dpi=300,
        bbox_inches="tight"
    )

    plt.close(fig)


# --------------------------------------------------
# 9. GENERATE PRECISION-RECALL CURVE
# --------------------------------------------------

def save_precision_recall_curve(
    y_true,
    y_prob,
    output_directory,
    model_name
):

    # Parasitized is the positive class

    binary_true = [
        1 if label == 0 else 0
        for label in y_true
    ]

    positive_probability = [
        probability[0]
        for probability in y_prob
    ]

    precision, recall, thresholds = (
        precision_recall_curve(
            binary_true,
            positive_probability
        )
    )

    ap_score = average_precision_score(
        binary_true,
        positive_probability
    )

    fig, ax = plt.subplots(figsize=(7, 6))

    ax.plot(
        recall,
        precision,
        label=f"Average Precision = {ap_score:.4f}"
    )

    ax.set_title(
        f"{model_name.upper()} - Precision-Recall Curve"
    )

    ax.set_xlabel("Recall")

    ax.set_ylabel("Precision")

    ax.legend()

    ax.grid(True)

    plt.tight_layout()

    plt.savefig(
        output_directory / "precision_recall_curve.png",
        dpi=300,
        bbox_inches="tight"
    )

    plt.close(fig)


# --------------------------------------------------
# 10. SAVE EVALUATION RESULTS
# --------------------------------------------------

def save_evaluation_results(
    model_name,
    metrics,
    saved_epoch,
    saved_accuracy
):

    output_directory = (
        EVALUATION_DIR / model_name
    )

    results = {

        "model": model_name.upper(),

        "test_dataset_size": 4134,

        "best_checkpoint_epoch": saved_epoch,

        "best_validation_accuracy": saved_accuracy,

        "test_metrics": metrics

    }

    output_file = (
        output_directory / "evaluation_metrics.json"
    )

    with open(
        output_file,
        "w",
        encoding="utf-8"
    ) as file:

        json.dump(
            results,
            file,
            indent=4
        )

    print(
        "\nEvaluation results saved:",
        output_file
    )


# --------------------------------------------------
# 11. EVALUATE ALL THREE MODELS
# --------------------------------------------------

def main():

    print("=" * 65)

    print("          MALARIA MODEL EVALUATION")

    print("=" * 65)

    print("\nEvaluation device:", DEVICE)

    create_evaluation_directories()

    all_model_results = {}

    for model_name, config in MODEL_CONFIGS.items():

        print("\n" + "=" * 65)

        print(
            f"EVALUATING {model_name.upper()}"
        )

        print("=" * 65)

        # ------------------------------------------
        # Load test dataset
        # ------------------------------------------

        print("\nLoading test dataset...")

        (
            train_loader,
            validation_loader,
            test_loader
        ) = create_dataloaders(model_name)

        print(
            "Test images:",
            len(test_loader.dataset)
        )

        # ------------------------------------------
        # Create model architecture
        # ------------------------------------------

        print("\nCreating model architecture...")

        model = create_model(model_name)

        # ------------------------------------------
        # Load best checkpoint
        # ------------------------------------------

        print("\nLoading best model checkpoint...")

        model, saved_epoch, saved_accuracy = (
            load_checkpoint(
                model,
                config["checkpoint"]
            )
        )

        print("Best checkpoint loaded successfully.")

        if saved_epoch is not None:

            print("Best epoch:", saved_epoch)

        if saved_accuracy is not None:

            print(
                "Saved validation accuracy:",
                f"{saved_accuracy:.2f}%"
            )

        # ------------------------------------------
        # Evaluate model
        # ------------------------------------------

        print("\nEvaluating on test dataset...")

        (
            y_true,
            y_pred,
            y_prob
        ) = evaluate_model(
            model,
            test_loader
        )

        # ------------------------------------------
        # Calculate metrics
        # ------------------------------------------

        metrics = calculate_metrics(
            y_true,
            y_pred,
            y_prob
        )

        # ------------------------------------------
        # Print results
        # ------------------------------------------

        print("\nTEST EVALUATION RESULTS")

        print(
            f"Accuracy: "
            f"{metrics['accuracy'] * 100:.2f}%"
        )

        print(
            f"Macro Precision: "
            f"{metrics['macro_precision']:.4f}"
        )

        print(
            f"Macro Recall: "
            f"{metrics['macro_recall']:.4f}"
        )

        print(
            f"Macro F1-score: "
            f"{metrics['macro_f1_score']:.4f}"
        )

        print(
            f"ROC-AUC (Parasitized): "
            f"{metrics['roc_auc_parasitized']:.4f}"
        )

        print(
            f"Average Precision (Parasitized): "
            f"{metrics['average_precision_parasitized']:.4f}"
        )

        print("\nConfusion Matrix:")

        print(
            metrics["confusion_matrix"]
        )

        print("\nClassification Report:")

        print(
            classification_report(
                y_true,
                y_pred,
                labels=[0, 1],
                target_names=CLASS_NAMES,
                zero_division=0
            )
        )

        # ------------------------------------------
        # Generate charts
        # ------------------------------------------

        print("\nGenerating evaluation charts...")

        output_directory = (
            EVALUATION_DIR / model_name
        )

        save_confusion_matrix(
            y_true,
            y_pred,
            output_directory,
            model_name
        )

        save_roc_curve(
            y_true,
            y_prob,
            output_directory,
            model_name
        )

        save_precision_recall_curve(
            y_true,
            y_prob,
            output_directory,
            model_name
        )

        # ------------------------------------------
        # Save evaluation results
        # ------------------------------------------

        save_evaluation_results(
            model_name,
            metrics,
            saved_epoch,
            saved_accuracy
        )

        all_model_results[model_name] = {

            "accuracy": metrics["accuracy"],

            "macro_precision": metrics["macro_precision"],

            "macro_recall": metrics["macro_recall"],

            "macro_f1_score": metrics["macro_f1_score"],

            "roc_auc_parasitized": (
                metrics["roc_auc_parasitized"]
            )

        }

        # Release model memory before next model

        del model

        print(
            f"\n{model_name.upper()} evaluation completed."
        )

    # ----------------------------------------------
    # Save combined evaluation summary
    # ----------------------------------------------

    summary_file = (
        EVALUATION_DIR / "evaluation_summary.json"
    )

    with open(
        summary_file,
        "w",
        encoding="utf-8"
    ) as file:

        json.dump(
            all_model_results,
            file,
            indent=4
        )

    # ----------------------------------------------
    # Final comparison summary
    # ----------------------------------------------

    print("\n" + "=" * 65)

    print("       ALL MODELS EVALUATION COMPLETED")

    print("=" * 65)

    print("\nMODEL COMPARISON")

    print(
        f"{'MODEL':<15}"
        f"{'ACCURACY':<15}"
        f"{'PRECISION':<15}"
        f"{'RECALL':<15}"
        f"{'F1-SCORE':<15}"
    )

    print("-" * 75)

    for model_name, metrics in all_model_results.items():

        print(
            f"{model_name.upper():<15}"
            f"{metrics['accuracy'] * 100:<15.2f}"
            f"{metrics['macro_precision']:<15.4f}"
            f"{metrics['macro_recall']:<15.4f}"
            f"{metrics['macro_f1_score']:<15.4f}"
        )

    print("\nEvaluation summary saved:")

    print(summary_file)

    print("\nAll evaluation charts saved.")

    print("=" * 65)


# --------------------------------------------------
# 12. EXECUTION
# --------------------------------------------------

if __name__ == "__main__":

    main()
