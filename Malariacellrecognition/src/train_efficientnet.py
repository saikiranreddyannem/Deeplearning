
import json
import time
import random
import math

from pathlib import Path
from datetime import datetime

import torch
import torch.nn as nn

from torch.utils.data import (
    DataLoader,
    TensorDataset
)

import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt

from efficientnet_model import (
    build_efficientnet_model
)

from modern_models_dataset import (
    get_dataloaders,
    get_feature_extraction_dataloaders,
    CLASS_TO_INDEX,
    IMAGENET_MEAN,
    IMAGENET_STD
)


# ==========================================================
# 1. PROJECT CONFIGURATION
# ==========================================================

PROJECT_ROOT = Path(__file__).resolve().parent.parent

MODEL_DIR = (
    PROJECT_ROOT
    / "models"
    / "efficientnet"
)

RESULTS_DIR = (
    PROJECT_ROOT
    / "results"
    / "training"
    / "efficientnet"
)

BEST_MODEL_FILE = (
    MODEL_DIR / "best_model.pth"
)

HISTORY_FILE = (
    RESULTS_DIR / "training_history.json"
)

ACCURACY_GRAPH_FILE = (
    RESULTS_DIR / "accuracy_curve.png"
)

LOSS_GRAPH_FILE = (
    RESULTS_DIR / "loss_curve.png"
)

TRAINING_SUMMARY_FILE = (
    RESULTS_DIR / "training_summary.json"
)


# ==========================================================
# 2. TRAINING CONFIGURATION
# ==========================================================

MODEL_NAME = "EfficientNet-B0"

IMAGE_SIZE = 128

BATCH_SIZE = 16

FEATURE_BATCH_SIZE = 64

TARGET_ACCURACY = 90.0

MIN_EPOCHS = 10

MAX_EPOCHS = 20

CLASSIFIER_EPOCHS = 10

CLASSIFIER_LR = 0.001

FINE_TUNE_LR = 0.0001

WEIGHT_DECAY = 0.0001

UNFREEZE_BLOCKS = 2

RANDOM_SEED = 42

CPU_THREADS = 4

DEVICE = torch.device("cpu")


# ==========================================================
# 3. INITIALIZE TRAINING ENVIRONMENT
# ==========================================================

def initialize_environment():

    if not 1 <= MIN_EPOCHS <= MAX_EPOCHS:

        raise ValueError(
            "Invalid minimum or maximum epoch configuration"
        )

    if not 1 <= CLASSIFIER_EPOCHS <= MAX_EPOCHS:

        raise ValueError(
            "Invalid classifier epoch configuration"
        )

    random.seed(RANDOM_SEED)

    torch.manual_seed(RANDOM_SEED)

    torch.set_num_threads(CPU_THREADS)

    torch.set_num_interop_threads(1)

    MODEL_DIR.mkdir(
        parents=True,
        exist_ok=True
    )

    RESULTS_DIR.mkdir(
        parents=True,
        exist_ok=True
    )


# ==========================================================
# 4. DISPLAY TRAINING CONFIGURATION
# ==========================================================

def display_configuration():

    print("=" * 75)

    print("MALARIA CELL RECOGNITION - EFFICIENTNET-B0 TRAINING")

    print("=" * 75)

    print("Model                  :", MODEL_NAME)

    print("Device                 :", DEVICE)

    print("CPU threads            :", CPU_THREADS)

    print("Image size             :", IMAGE_SIZE)

    print("Image batch size       :", BATCH_SIZE)

    print("Feature batch size     :", FEATURE_BATCH_SIZE)

    print("Target accuracy        :", TARGET_ACCURACY)

    print("Minimum epochs         :", MIN_EPOCHS)

    print("Maximum epochs         :", MAX_EPOCHS)

    print("Classifier-only epochs :", CLASSIFIER_EPOCHS)

    print("Classifier LR          :", CLASSIFIER_LR)

    print("Fine-tuning LR         :", FINE_TUNE_LR)

    print("Weight decay           :", WEIGHT_DECAY)

    print("Optimizer              : AdamW")

    print("Loss function          : CrossEntropyLoss")

    print("Pretrained weights     : ImageNet")

    print("Random seed            :", RANDOM_SEED)

    print("=" * 75)


# ==========================================================
# 5. EXTRACT AND CACHE PRETRAINED FEATURES
# ==========================================================

def cache_features(
    model,
    dataloader,
    dataset_name
):

    print("\n" + "-" * 75)

    print(f"EXTRACTING {dataset_name.upper()} FEATURES")

    print("-" * 75)

    model.eval()

    all_features = []

    all_labels = []

    start_time = time.perf_counter()

    total_batches = len(dataloader)

    with torch.no_grad():

        for batch_index, (images, labels) in enumerate(
            dataloader,
            start=1
        ):

            images = images.to(DEVICE)

            features = model.extract_features(
                images
            )

            all_features.append(
                features.cpu()
            )

            all_labels.append(
                labels.cpu()
            )

            if (
                batch_index == 1
                or batch_index % 10 == 0
                or batch_index == total_batches
            ):

                progress = (
                    batch_index
                    / total_batches
                    * 100
                )

                elapsed = (
                    time.perf_counter()
                    - start_time
                )

                print(
                    f"Batch {batch_index}/{total_batches} "
                    f"| Progress: {progress:.2f}% "
                    f"| Elapsed: {elapsed:.1f}s",
                    flush=True
                )

    features = torch.cat(
        all_features,
        dim=0
    )

    labels = torch.cat(
        all_labels,
        dim=0
    )

    if not torch.isfinite(features).all().item():

        raise RuntimeError(
            "Extracted features contain invalid values"
        )

    elapsed_time = (
        time.perf_counter()
        - start_time
    )

    print("\nFeature extraction completed.")

    print("Feature shape :", features.shape)

    print("Label shape   :", labels.shape)

    print(
        "Extraction time:",
        f"{elapsed_time:.2f} seconds"
    )

    return features, labels, elapsed_time


# ==========================================================
# 6. CREATE CACHED FEATURE DATA LOADERS
# ==========================================================

def create_feature_loaders(
    train_features,
    train_labels,
    val_features,
    val_labels
):

    train_dataset = TensorDataset(

        train_features,

        train_labels
    )

    validation_dataset = TensorDataset(

        val_features,

        val_labels
    )

    generator = torch.Generator()

    generator.manual_seed(RANDOM_SEED)

    train_loader = DataLoader(

        train_dataset,

        batch_size=FEATURE_BATCH_SIZE,

        shuffle=True,

        num_workers=0,

        generator=generator
    )

    validation_loader = DataLoader(

        validation_dataset,

        batch_size=FEATURE_BATCH_SIZE,

        shuffle=False,

        num_workers=0
    )

    return train_loader, validation_loader


# ==========================================================
# 7. TRAIN ONE EPOCH
# ==========================================================

def train_one_epoch(
    model,
    dataloader,
    criterion,
    optimizer,
    epoch,
    cached_features=False
):

    model.train()

    running_loss = 0.0

    correct_predictions = 0

    total_samples = 0

    total_batches = len(dataloader)

    for batch_index, (inputs, labels) in enumerate(
        dataloader,
        start=1
    ):

        inputs = inputs.to(DEVICE)

        labels = labels.to(DEVICE)

        optimizer.zero_grad(
            set_to_none=True
        )

        # Use cached features during classifier training

        if cached_features:

            outputs = model.classify_features(
                inputs
            )

        # Use complete model during fine-tuning

        else:

            outputs = model(inputs)

        loss = criterion(
            outputs,
            labels
        )

        if not torch.isfinite(loss).item():

            raise RuntimeError(
                f"Invalid training loss at epoch {epoch}, "
                f"batch {batch_index}"
            )

        loss.backward()

        optimizer.step()

        batch_size = labels.size(0)

        running_loss += (
            loss.item() * batch_size
        )

        predictions = torch.argmax(
            outputs,
            dim=1
        )

        correct_predictions += (

            predictions == labels

        ).sum().item()

        total_samples += batch_size

        if (
            batch_index == 1
            or batch_index % 20 == 0
            or batch_index == total_batches
        ):

            current_loss = (
                running_loss / total_samples
            )

            current_accuracy = (
                correct_predictions
                / total_samples
                * 100
            )

            print(
                f"Epoch {epoch}/{MAX_EPOCHS} "
                f"| Batch {batch_index}/{total_batches} "
                f"| Loss: {current_loss:.4f} "
                f"| Accuracy: {current_accuracy:.2f}%",
                flush=True
            )

    epoch_loss = (
        running_loss / total_samples
    )

    epoch_accuracy = (
        correct_predictions
        / total_samples
        * 100
    )

    return epoch_loss, epoch_accuracy


# ==========================================================
# 8. VALIDATE MODEL
# ==========================================================

def validate_model(
    model,
    dataloader,
    criterion,
    cached_features=False
):

    model.eval()

    running_loss = 0.0

    correct_predictions = 0

    total_samples = 0

    with torch.no_grad():

        for inputs, labels in dataloader:

            inputs = inputs.to(DEVICE)

            labels = labels.to(DEVICE)

            if cached_features:

                outputs = model.classify_features(
                    inputs
                )

            else:

                outputs = model(inputs)

            loss = criterion(
                outputs,
                labels
            )

            if not torch.isfinite(loss).item():

                raise RuntimeError(
                    "Invalid validation loss detected"
                )

            batch_size = labels.size(0)

            running_loss += (
                loss.item() * batch_size
            )

            predictions = torch.argmax(
                outputs,
                dim=1
            )

            correct_predictions += (

                predictions == labels

            ).sum().item()

            total_samples += batch_size

    validation_loss = (
        running_loss / total_samples
    )

    validation_accuracy = (
        correct_predictions
        / total_samples
        * 100
    )

    return (
        validation_loss,
        validation_accuracy
    )


# ==========================================================
# 9. SAVE BEST MODEL CHECKPOINT
# ==========================================================

def save_best_model(
    model,
    epoch,
    validation_accuracy,
    validation_loss,
    phase
):

    checkpoint = {

        "model_name": MODEL_NAME,

        "model_state_dict": model.state_dict(),

        "epoch": epoch,

        "validation_accuracy": validation_accuracy,

        "validation_loss": validation_loss,

        "training_phase": phase,

        "image_size": IMAGE_SIZE,

        "num_classes": 2,

        "class_to_index": CLASS_TO_INDEX,

        "normalization_mean": IMAGENET_MEAN,

        "normalization_std": IMAGENET_STD,

        "pretrained": True,

        "target_accuracy": TARGET_ACCURACY,

        "minimum_epochs": MIN_EPOCHS,

        "maximum_epochs": MAX_EPOCHS
    }

    temporary_file = BEST_MODEL_FILE.with_suffix(
        ".tmp"
    )

    torch.save(
        checkpoint,
        temporary_file
    )

    temporary_file.replace(
        BEST_MODEL_FILE
    )

    print("\nBest model saved successfully.")

    print(
        f"Best validation accuracy: "
        f"{validation_accuracy:.2f}%"
    )


# ==========================================================
# 10. SAVE JSON FILES
# ==========================================================

def save_json(data, file_path):

    temporary_file = file_path.with_suffix(
        ".tmp"
    )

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


def save_training_history(history):

    save_json(
        history,
        HISTORY_FILE
    )


# ==========================================================
# 11. GENERATE TRAINING GRAPHS
# ==========================================================

def generate_training_graphs(history):

    epochs = history["epoch"]

    train_accuracy = history["train_accuracy"]

    val_accuracy = history["val_accuracy"]

    train_loss = history["train_loss"]

    val_loss = history["val_loss"]

    best_epoch = history["best_epoch"]

    best_accuracy = history["best_val_accuracy"]

    fine_tuning_epochs = [

        epoch

        for epoch, phase in zip(
            epochs,
            history["phase"]
        )

        if phase == "partial_fine_tuning"
    ]

    # ------------------------------------------------------
    # ACCURACY GRAPH
    # ------------------------------------------------------

    plt.figure(figsize=(11, 6))

    plt.plot(

        epochs,

        train_accuracy,

        marker="o",

        linewidth=2,

        color="#2563eb",

        label="Training Accuracy"
    )

    plt.plot(

        epochs,

        val_accuracy,

        marker="s",

        linewidth=2,

        color="#16a34a",

        label="Validation Accuracy"
    )

    # Target accuracy reference line

    plt.axhline(

        y=TARGET_ACCURACY,

        color="#dc2626",

        linestyle="--",

        label=f"Target Accuracy ({TARGET_ACCURACY:.0f}%)"
    )

    # Minimum epoch reference line

    plt.axvline(

        x=MIN_EPOCHS,

        color="#d97706",

        linestyle="--",

        alpha=0.8,

        label=f"Minimum Epochs ({MIN_EPOCHS})"
    )

    # Highlight best validation accuracy

    plt.scatter(

        best_epoch,

        best_accuracy,

        color="#9333ea",

        s=100,

        zorder=5,

        label=f"Best Accuracy ({best_accuracy:.2f}%)"
    )

    if fine_tuning_epochs:

        plt.axvline(

            x=fine_tuning_epochs[0] - 0.5,

            color="#64748b",

            linestyle=":",

            label="Fine-tuning begins"
        )

    plt.title(
        "EfficientNet-B0 Training and Validation Accuracy"
    )

    plt.xlabel("Epoch")

    plt.ylabel("Accuracy (%)")

    plt.xticks(epochs)

    plt.ylim(0, 105)

    plt.grid(alpha=0.25)

    plt.legend()

    plt.tight_layout()

    plt.savefig(

        ACCURACY_GRAPH_FILE,

        dpi=200,

        bbox_inches="tight"
    )

    plt.close()

    # ------------------------------------------------------
    # LOSS GRAPH
    # ------------------------------------------------------

    plt.figure(figsize=(11, 6))

    plt.plot(

        epochs,

        train_loss,

        marker="o",

        linewidth=2,

        color="#2563eb",

        label="Training Loss"
    )

    plt.plot(

        epochs,

        val_loss,

        marker="s",

        linewidth=2,

        color="#dc2626",

        label="Validation Loss"
    )

    plt.axvline(

        x=MIN_EPOCHS,

        color="#d97706",

        linestyle="--",

        alpha=0.8,

        label=f"Minimum Epochs ({MIN_EPOCHS})"
    )

    if fine_tuning_epochs:

        plt.axvline(

            x=fine_tuning_epochs[0] - 0.5,

            color="#64748b",

            linestyle=":",

            label="Fine-tuning begins"
        )

    plt.title(
        "EfficientNet-B0 Training and Validation Loss"
    )

    plt.xlabel("Epoch")

    plt.ylabel("Cross-Entropy Loss")

    plt.xticks(epochs)

    plt.grid(alpha=0.25)

    plt.legend()

    plt.tight_layout()

    plt.savefig(

        LOSS_GRAPH_FILE,

        dpi=200,

        bbox_inches="tight"
    )

    plt.close()

    print("\nTraining graphs generated successfully.")


# ==========================================================
# 12. EXECUTE TRAINING PHASE
# ==========================================================

def run_training_phase(
    model,
    train_loader,
    validation_loader,
    criterion,
    optimizer,
    scheduler,
    history,
    start_epoch,
    number_of_epochs,
    best_accuracy,
    best_epoch,
    best_loss,
    phase,
    cached_features=False
):

    target_achieved = False

    for epoch in range(

        start_epoch,

        start_epoch + number_of_epochs
    ):

        epoch_start = time.perf_counter()

        print("\n" + "=" * 75)

        print(f"EPOCH {epoch}/{MAX_EPOCHS}")

        print("Training phase:", phase)

        print("=" * 75)

        current_lr = (
            optimizer.param_groups[0]["lr"]
        )

        # --------------------------------------------------
        # Train model
        # --------------------------------------------------

        train_loss, train_accuracy = (

            train_one_epoch(

                model,

                train_loader,

                criterion,

                optimizer,

                epoch,

                cached_features
            )
        )

        # --------------------------------------------------
        # Validate model
        # --------------------------------------------------

        val_loss, val_accuracy = (

            validate_model(

                model,

                validation_loader,

                criterion,

                cached_features
            )
        )

        if not all(
            math.isfinite(value)
            for value in (
                train_loss,
                train_accuracy,
                val_loss,
                val_accuracy
            )
        ):

            raise RuntimeError(
                f"Invalid metrics at epoch {epoch}"
            )

        # --------------------------------------------------
        # Update learning rate
        # --------------------------------------------------

        scheduler.step(val_loss)

        epoch_time = (

            time.perf_counter()

            - epoch_start
        )

        # --------------------------------------------------
        # Record epoch results
        # --------------------------------------------------

        history["epoch"].append(epoch)

        history["phase"].append(phase)

        history["train_loss"].append(
            train_loss
        )

        history["train_accuracy"].append(
            train_accuracy
        )

        history["val_loss"].append(
            val_loss
        )

        history["val_accuracy"].append(
            val_accuracy
        )

        history["learning_rate"].append(
            current_lr
        )

        history["epoch_time_seconds"].append(
            epoch_time
        )

        # --------------------------------------------------
        # Display epoch results
        # --------------------------------------------------

        print("\n" + "-" * 75)

        print("EPOCH SUMMARY")

        print("-" * 75)

        print(
            f"Training loss       : "
            f"{train_loss:.4f}"
        )

        print(
            f"Training accuracy   : "
            f"{train_accuracy:.2f}%"
        )

        print(
            f"Validation loss     : "
            f"{val_loss:.4f}"
        )

        print(
            f"Validation accuracy : "
            f"{val_accuracy:.2f}%"
        )

        print(
            f"Learning rate       : "
            f"{current_lr:.8f}"
        )

        print(
            f"Epoch duration      : "
            f"{epoch_time:.2f} seconds"
        )

        # --------------------------------------------------
        # Save best model
        # --------------------------------------------------

        improved = (

            val_accuracy > best_accuracy

            or

            (
                val_accuracy == best_accuracy
                and val_loss < best_loss
            )
        )

        if improved:

            best_accuracy = val_accuracy

            best_epoch = epoch

            best_loss = val_loss

            save_best_model(

                model,

                epoch,

                val_accuracy,

                val_loss,

                phase
            )

        # --------------------------------------------------
        # Update best model information
        # --------------------------------------------------

        history["best_val_accuracy"] = (
            best_accuracy
        )

        history["best_epoch"] = best_epoch

        history["best_val_loss"] = best_loss

        history["epochs_completed"] = len(
            history["epoch"]
        )

        history["target_achieved"] = (
            best_accuracy >= TARGET_ACCURACY
        )

        history["minimum_epochs_completed"] = (
            epoch >= MIN_EPOCHS
        )

        # ==================================================
        # 13. MINIMUM EPOCHS AND ACCURACY-BASED STOPPING
        # ==================================================

        # Target achieved before minimum epochs:
        # Continue training until epoch 10.

        if epoch < MIN_EPOCHS:

            remaining_epochs = (
                MIN_EPOCHS - epoch
            )

            if best_accuracy >= TARGET_ACCURACY:

                print("\nTarget accuracy has been achieved.")

                print(
                    f"Best validation accuracy: "
                    f"{best_accuracy:.2f}%"
                )

            else:

                print("\nTarget accuracy not yet achieved.")

            print(
                f"Minimum epochs required: "
                f"{MIN_EPOCHS}"
            )

            print(
                f"Remaining mandatory epochs: "
                f"{remaining_epochs}"
            )

            print("Continuing training...")

        # Stop only when both requirements are satisfied.

        if (

            epoch >= MIN_EPOCHS

            and

            best_accuracy >= TARGET_ACCURACY
        ):

            target_achieved = True

            history["target_achieved"] = True

            history["stop_reason"] = (
                "minimum_epochs_and_target_accuracy_reached"
            )

            save_training_history(history)

            print("\n" + "=" * 75)

            print("TRAINING REQUIREMENTS SATISFIED!")

            print("=" * 75)

            print(
                f"Minimum epochs required  : "
                f"{MIN_EPOCHS}"
            )

            print(
                f"Target accuracy          : "
                f"{TARGET_ACCURACY:.2f}%"
            )

            print(
                f"Current val accuracy     : "
                f"{val_accuracy:.2f}%"
            )

            print(
                f"Best validation accuracy : "
                f"{best_accuracy:.2f}%"
            )

            print(
                f"Best epoch               : "
                f"{best_epoch}"
            )

            print(
                f"Training stopped at epoch {epoch}"
            )

            print("=" * 75)

            break

        # Save history after every completed epoch

        save_training_history(history)

    return (

        best_accuracy,

        best_epoch,

        best_loss,

        target_achieved
    )


# ==========================================================
# 14. MAIN TRAINING PROGRAM
# ==========================================================

def main():

    initialize_environment()

    display_configuration()

    total_start_time = time.perf_counter()

    # ------------------------------------------------------
    # Initialize training history
    # ------------------------------------------------------

    history = {

        "model": MODEL_NAME,

        "image_size": IMAGE_SIZE,

        "batch_size": BATCH_SIZE,

        "feature_batch_size": FEATURE_BATCH_SIZE,

        "epochs": MAX_EPOCHS,

        "min_epochs": MIN_EPOCHS,

        "max_epochs": MAX_EPOCHS,

        "target_accuracy": TARGET_ACCURACY,

        "classifier_epochs_limit": CLASSIFIER_EPOCHS,

        "learning_rate": CLASSIFIER_LR,

        "fine_tune_learning_rate": FINE_TUNE_LR,

        "weight_decay": WEIGHT_DECAY,

        "optimizer": "AdamW",

        "loss_function": "CrossEntropyLoss",

        "scheduler": "ReduceLROnPlateau",

        "device": str(DEVICE),

        "cpu_threads": CPU_THREADS,

        "pretrained": True,

        "random_seed": RANDOM_SEED,

        "started_at": datetime.now().isoformat(),

        "epoch": [],

        "phase": [],

        "train_loss": [],

        "train_accuracy": [],

        "val_loss": [],

        "val_accuracy": [],

        "learning_rate": [],

        "epoch_time_seconds": [],

        "target_achieved": False,

        "minimum_epochs_completed": False,

        "stop_reason": None,

        "status": "running"
    }

    save_training_history(history)

    # ------------------------------------------------------
    # Load pretrained EfficientNet-B0
    # ------------------------------------------------------

    print("\nLoading pretrained EfficientNet-B0...")

    model = build_efficientnet_model(

        pretrained=True,

        freeze_backbone=True,

        device=DEVICE
    )

    print("Model loaded successfully.")

    initial_stats = (
        model.get_parameter_statistics()
    )

    history["initial_parameter_statistics"] = (
        initial_stats
    )

    print(
        "Total parameters:",
        initial_stats["total_parameters"]
    )

    print(
        "Trainable parameters:",
        initial_stats["trainable_parameters"]
    )

    print(
        "Frozen parameters:",
        initial_stats["frozen_parameters"]
    )

    # ------------------------------------------------------
    # Load deterministic datasets
    # ------------------------------------------------------

    print("\nLoading dataset subsets...")

    (

        feature_train_loader,

        feature_val_loader,

        _

    ) = get_feature_extraction_dataloaders(

        image_size=IMAGE_SIZE,

        batch_size=BATCH_SIZE
    )

    history["training_images"] = len(
        feature_train_loader.dataset
    )

    history["validation_images"] = len(
        feature_val_loader.dataset
    )

    print(
        "Training images:",
        history["training_images"]
    )

    print(
        "Validation images:",
        history["validation_images"]
    )

    # ------------------------------------------------------
    # Extract and cache training features
    # ------------------------------------------------------

    (

        train_features,

        train_labels,

        train_cache_time

    ) = cache_features(

        model,

        feature_train_loader,

        "Training"
    )

    # ------------------------------------------------------
    # Extract and cache validation features
    # ------------------------------------------------------

    (

        val_features,

        val_labels,

        val_cache_time

    ) = cache_features(

        model,

        feature_val_loader,

        "Validation"
    )

    history["feature_extraction_time_seconds"] = (

        train_cache_time + val_cache_time
    )

    # ------------------------------------------------------
    # Create cached feature data loaders
    # ------------------------------------------------------

    (

        cached_train_loader,

        cached_val_loader

    ) = create_feature_loaders(

        train_features,

        train_labels,

        val_features,

        val_labels
    )

    # ------------------------------------------------------
    # Configure loss function
    # ------------------------------------------------------

    criterion = nn.CrossEntropyLoss()

    best_accuracy = -1.0

    best_epoch = 0

    best_loss = float("inf")

    # ======================================================
    # PHASE 1: CLASSIFIER-ONLY TRAINING
    # ======================================================

    print("\n" + "=" * 75)

    print("PHASE 1 - CLASSIFIER-ONLY TRAINING")

    print("=" * 75)

    print(
        f"Minimum training epochs: {MIN_EPOCHS}"
    )

    print(
        f"Classifier training epochs: {CLASSIFIER_EPOCHS}"
    )

    model.freeze_backbone()

    optimizer = torch.optim.AdamW(

        model.classifier.parameters(),

        lr=CLASSIFIER_LR,

        weight_decay=WEIGHT_DECAY
    )

    scheduler = (

        torch.optim.lr_scheduler.ReduceLROnPlateau(

            optimizer,

            mode="min",

            factor=0.5,

            patience=2
        )
    )

    (

        best_accuracy,

        best_epoch,

        best_loss,

        target_achieved

    ) = run_training_phase(

        model=model,

        train_loader=cached_train_loader,

        validation_loader=cached_val_loader,

        criterion=criterion,

        optimizer=optimizer,

        scheduler=scheduler,

        history=history,

        start_epoch=1,

        number_of_epochs=min(

            CLASSIFIER_EPOCHS,

            MAX_EPOCHS
        ),

        best_accuracy=best_accuracy,

        best_epoch=best_epoch,

        best_loss=best_loss,

        phase="classifier_only",

        cached_features=True
    )

    # ======================================================
    # PHASE 2: PARTIAL FINE-TUNING
    # ======================================================

    if (

        not target_achieved

        and

        len(history["epoch"]) < MAX_EPOCHS
    ):

        print("\n" + "=" * 75)

        print("PHASE 2 - PARTIAL FINE-TUNING")

        print("=" * 75)

        print(
            "Target accuracy was not achieved "
            "during classifier-only training."
        )

        print(
            "Loading best classifier checkpoint..."
        )

        checkpoint = torch.load(

            BEST_MODEL_FILE,

            map_location=DEVICE,

            weights_only=True
        )

        model.load_state_dict(

            checkpoint["model_state_dict"]
        )

        del checkpoint

        # --------------------------------------------------
        # Release cached features
        # --------------------------------------------------

        del cached_train_loader

        del cached_val_loader

        del train_features

        del train_labels

        del val_features

        del val_labels

        # --------------------------------------------------
        # Unfreeze selected feature extraction blocks
        # --------------------------------------------------

        model.unfreeze_last_layers(

            num_blocks=UNFREEZE_BLOCKS
        )

        fine_tune_stats = (
            model.get_parameter_statistics()
        )

        history["fine_tuning_parameter_statistics"] = (
            fine_tune_stats
        )

        print(
            "Unfrozen feature blocks:",
            UNFREEZE_BLOCKS
        )

        print(
            "Trainable parameters:",
            fine_tune_stats["trainable_parameters"]
        )

        print(
            "Frozen parameters:",
            fine_tune_stats["frozen_parameters"]
        )

        # --------------------------------------------------
        # Create image data loaders with augmentation
        # --------------------------------------------------

        (

            train_loader,

            validation_loader,

            _

        ) = get_dataloaders(

            image_size=IMAGE_SIZE,

            batch_size=BATCH_SIZE,

            augment=True,

            train_shuffle=True,

            num_workers=0
        )

        # --------------------------------------------------
        # Configure fine-tuning optimizer
        # --------------------------------------------------

        trainable_parameters = [

            parameter

            for parameter in model.parameters()

            if parameter.requires_grad
        ]

        optimizer = torch.optim.AdamW(

            trainable_parameters,

            lr=FINE_TUNE_LR,

            weight_decay=WEIGHT_DECAY
        )

        scheduler = (

            torch.optim.lr_scheduler.ReduceLROnPlateau(

                optimizer,

                mode="min",

                factor=0.5,

                patience=2
            )
        )

        completed_epochs = len(
            history["epoch"]
        )

        remaining_epochs = (

            MAX_EPOCHS - completed_epochs
        )

        print(
            "Remaining available epochs:",
            remaining_epochs
        )

        # --------------------------------------------------
        # Execute fine-tuning
        # --------------------------------------------------

        (

            best_accuracy,

            best_epoch,

            best_loss,

            target_achieved

        ) = run_training_phase(

            model=model,

            train_loader=train_loader,

            validation_loader=validation_loader,

            criterion=criterion,

            optimizer=optimizer,

            scheduler=scheduler,

            history=history,

            start_epoch=completed_epochs + 1,

            number_of_epochs=remaining_epochs,

            best_accuracy=best_accuracy,

            best_epoch=best_epoch,

            best_loss=best_loss,

            phase="partial_fine_tuning",

            cached_features=False
        )

    # ======================================================
    # 15. FINAL TRAINING RESULTS
    # ======================================================

    total_training_time = (

        time.perf_counter()

        - total_start_time
    )

    completed_epochs = len(
        history["epoch"]
    )

    classifier_epochs_completed = sum(

        phase == "classifier_only"

        for phase in history["phase"]
    )

    fine_tuning_epochs_completed = sum(

        phase == "partial_fine_tuning"

        for phase in history["phase"]
    )

    minimum_epochs_completed = (

        completed_epochs >= MIN_EPOCHS
    )

    target_achieved = (

        best_accuracy >= TARGET_ACCURACY
    )

    history["epochs"] = completed_epochs

    history["epochs_completed"] = completed_epochs

    history["classifier_epochs_completed"] = (
        classifier_epochs_completed
    )

    history["fine_tuning_epochs_completed"] = (
        fine_tuning_epochs_completed
    )

    history["best_val_accuracy"] = best_accuracy

    history["best_epoch"] = best_epoch

    history["best_val_loss"] = best_loss

    history["target_achieved"] = target_achieved

    history["minimum_epochs_completed"] = (
        minimum_epochs_completed
    )

    history["final_train_accuracy"] = (
        history["train_accuracy"][-1]
    )

    history["final_val_accuracy"] = (
        history["val_accuracy"][-1]
    )

    history["final_train_loss"] = (
        history["train_loss"][-1]
    )

    history["final_val_loss"] = (
        history["val_loss"][-1]
    )

    history["total_training_time_seconds"] = (
        total_training_time
    )

    history["total_training_time_minutes"] = (
        total_training_time / 60
    )

    history["completed_at"] = (
        datetime.now().isoformat()
    )

    if target_achieved and minimum_epochs_completed:

        history["stop_reason"] = (
            "minimum_epochs_and_target_accuracy_reached"
        )

    else:

        history["stop_reason"] = (
            "maximum_epochs_reached"
        )

    history["status"] = "completed"

    save_training_history(history)

    # ======================================================
    # 16. SAVE FINAL TRAINING SUMMARY
    # ======================================================

    summary = {

        "model": MODEL_NAME,

        "target_accuracy": TARGET_ACCURACY,

        "target_achieved": target_achieved,

        "minimum_epochs": MIN_EPOCHS,

        "maximum_epochs": MAX_EPOCHS,

        "minimum_epochs_completed": (
            minimum_epochs_completed
        ),

        "epochs_completed": completed_epochs,

        "classifier_epochs_completed": (
            classifier_epochs_completed
        ),

        "fine_tuning_epochs_completed": (
            fine_tuning_epochs_completed
        ),

        "best_epoch": best_epoch,

        "best_validation_accuracy": best_accuracy,

        "best_validation_loss": best_loss,

        "final_training_accuracy": (
            history["final_train_accuracy"]
        ),

        "final_validation_accuracy": (
            history["final_val_accuracy"]
        ),

        "final_training_loss": (
            history["final_train_loss"]
        ),

        "final_validation_loss": (
            history["final_val_loss"]
        ),

        "training_images": (
            history["training_images"]
        ),

        "validation_images": (
            history["validation_images"]
        ),

        "feature_extraction_time_seconds": (
            history["feature_extraction_time_seconds"]
        ),

        "total_training_time_seconds": (
            total_training_time
        ),

        "total_training_time_minutes": (
            total_training_time / 60
        ),

        "stop_reason": history["stop_reason"],

        "model_file": str(

            BEST_MODEL_FILE.relative_to(
                PROJECT_ROOT
            )
        )
    }

    save_json(

        summary,

        TRAINING_SUMMARY_FILE
    )

    # ======================================================
    # 17. GENERATE TRAINING GRAPHS
    # ======================================================

    generate_training_graphs(history)

    # ======================================================
    # 18. DISPLAY FINAL TRAINING RESULTS
    # ======================================================

    print("\n" + "=" * 75)

    print("EFFICIENTNET-B0 TRAINING COMPLETED")

    print("=" * 75)

    print(
        f"Target accuracy        : "
        f"{TARGET_ACCURACY:.2f}%"
    )

    print(
        f"Minimum epochs         : "
        f"{MIN_EPOCHS}"
    )

    print(
        f"Maximum epochs         : "
        f"{MAX_EPOCHS}"
    )

    print(
        f"Epochs completed       : "
        f"{completed_epochs}"
    )

    print(
        f"Classifier epochs      : "
        f"{classifier_epochs_completed}"
    )

    print(
        f"Fine-tuning epochs     : "
        f"{fine_tuning_epochs_completed}"
    )

    print(
        f"Best epoch             : "
        f"{best_epoch}"
    )

    print(
        f"Best val accuracy      : "
        f"{best_accuracy:.2f}%"
    )

    print(
        f"Final train accuracy   : "
        f"{history['final_train_accuracy']:.2f}%"
    )

    print(
        f"Final val accuracy     : "
        f"{history['final_val_accuracy']:.2f}%"
    )

    print(
        f"Best validation loss   : "
        f"{best_loss:.4f}"
    )

    print(
        f"Target achieved        : "
        f"{target_achieved}"
    )

    print(
        f"Minimum epochs met     : "
        f"{minimum_epochs_completed}"
    )

    print(
        f"Total training time    : "
        f"{total_training_time / 60:.2f} minutes"
    )

    print(
        f"Stop reason            : "
        f"{history['stop_reason']}"
    )

    print("\nSaved model:")

    print(BEST_MODEL_FILE)

    print("\nGenerated result files:")

    print(HISTORY_FILE)

    print(TRAINING_SUMMARY_FILE)

    print(ACCURACY_GRAPH_FILE)

    print(LOSS_GRAPH_FILE)

    print("=" * 75)


# ==========================================================
# 19. PROGRAM ENTRY POINT
# ==========================================================

if __name__ == "__main__":

    main()
