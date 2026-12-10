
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

from convnext_model import (
    build_convnext_model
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

MODEL_DIR = PROJECT_ROOT / "models" / "convnext"

RESULTS_DIR = (
    PROJECT_ROOT / "results" / "training" / "convnext"
)

BEST_MODEL_FILE = MODEL_DIR / "best_model.pth"

HISTORY_FILE = RESULTS_DIR / "training_history.json"

TRAINING_SUMMARY_FILE = (
    RESULTS_DIR / "training_summary.json"
)

ACCURACY_GRAPH_FILE = (
    RESULTS_DIR / "accuracy_curve.png"
)

LOSS_GRAPH_FILE = (
    RESULTS_DIR / "loss_curve.png"
)


# ==========================================================
# 2. TRAINING CONFIGURATION
# ==========================================================

MODEL_NAME = "ConvNeXt-Tiny"

IMAGE_SIZE = 128

BATCH_SIZE = 16

FEATURE_BATCH_SIZE = 64

FEATURE_DIMENSION = 768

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
            "Invalid minimum or maximum epochs."
        )

    if not 1 <= CLASSIFIER_EPOCHS <= MAX_EPOCHS:

        raise ValueError(
            "Invalid classifier epoch configuration."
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

    print("MALARIA CELL RECOGNITION - CONVNEXT-TINY TRAINING")

    print("=" * 75)

    print("Model                  :", MODEL_NAME)
    print("Device                 :", DEVICE)
    print("CPU threads            :", CPU_THREADS)
    print("Image size             :", IMAGE_SIZE)
    print("Image batch size       :", BATCH_SIZE)
    print("Feature batch size     :", FEATURE_BATCH_SIZE)
    print("Feature dimension      :", FEATURE_DIMENSION)
    print("Target accuracy        :", TARGET_ACCURACY)
    print("Minimum epochs         :", MIN_EPOCHS)
    print("Maximum epochs         :", MAX_EPOCHS)
    print("Classifier-only epochs :", CLASSIFIER_EPOCHS)
    print("Classifier LR          :", CLASSIFIER_LR)
    print("Fine-tuning LR         :", FINE_TUNE_LR)
    print("Weight decay           :", WEIGHT_DECAY)
    print("Optimizer              : AdamW")
    print("Loss function          : CrossEntropyLoss")
    print("Pretrained weights     : ImageNet-1K")
    print("Random seed            :", RANDOM_SEED)

    print("=" * 75)


# ==========================================================
# 5. SAVE JSON FILES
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


def save_training_history(history):

    save_json(
        history,
        HISTORY_FILE
    )


# ==========================================================
# 6. EXTRACT AND CACHE PRETRAINED FEATURES
# ==========================================================

def cache_features(
    model,
    dataloader,
    dataset_name
):

    print("\n" + "=" * 75)

    print(
        f"EXTRACTING {dataset_name.upper()} FEATURES"
    )

    print("=" * 75)

    model.eval()

    all_features = []
    all_labels = []

    start_time = time.perf_counter()

    total_batches = len(dataloader)

    # Use no_grad rather than inference_mode because
    # cached tensors will later be used for training.

    with torch.no_grad():

        for batch_index, (images, labels) in enumerate(
            dataloader,
            start=1
        ):

            images = images.to(DEVICE)

            features = model.extract_features(images)

            if (
                features.ndim != 2
                or features.shape[1] != FEATURE_DIMENSION
            ):

                raise RuntimeError(
                    f"Unexpected feature shape: "
                    f"{features.shape}"
                )

            all_features.append(features.cpu())

            all_labels.append(labels.cpu())

            if (
                batch_index == 1
                or batch_index % 10 == 0
                or batch_index == total_batches
            ):

                elapsed = (
                    time.perf_counter() - start_time
                )

                progress = (
                    batch_index / total_batches * 100
                )

                remaining_batches = (
                    total_batches - batch_index
                )

                estimated_remaining = (
                    elapsed / batch_index
                    * remaining_batches
                )

                print(
                    f"Batch {batch_index}/{total_batches} "
                    f"| Progress: {progress:.2f}% "
                    f"| Elapsed: {elapsed:.1f}s "
                    f"| Estimated remaining: "
                    f"{estimated_remaining:.1f}s",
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

    if len(features) != len(dataloader.dataset):

        raise RuntimeError(
            "Feature count does not match dataset size."
        )

    if len(features) != len(labels):

        raise RuntimeError(
            "Feature and label counts do not match."
        )

    if not torch.isfinite(features).all().item():

        raise RuntimeError(
            "Extracted features contain invalid values."
        )

    elapsed_time = (
        time.perf_counter() - start_time
    )

    feature_memory_mb = (
        features.numel()
        * features.element_size()
        / (1024 ** 2)
    )

    print("\nFeature extraction completed.")

    print("Feature shape :", features.shape)

    print("Label shape   :", labels.shape)

    print(
        "Feature memory:",
        f"{feature_memory_mb:.2f} MiB"
    )

    print(
        "Extraction time:",
        f"{elapsed_time:.2f} seconds"
    )

    return features, labels, elapsed_time


# ==========================================================
# 7. CREATE CACHED FEATURE DATA LOADERS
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
# 8. TRAIN ONE EPOCH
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

        # Classifier-only training

        if cached_features:

            outputs = model.classify_features(
                inputs
            )

        # Complete forward pass during fine-tuning

        else:

            outputs = model(inputs)

        loss = criterion(
            outputs,
            labels
        )

        if not torch.isfinite(loss).item():

            raise RuntimeError(
                f"Invalid training loss at epoch "
                f"{epoch}, batch {batch_index}"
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

    if total_samples != len(dataloader.dataset):

        raise RuntimeError(
            "Not all training samples were processed."
        )

    epoch_loss = (
        running_loss / total_samples
    )

    epoch_accuracy = (
        correct_predictions / total_samples * 100
    )

    return epoch_loss, epoch_accuracy


# ==========================================================
# 9. VALIDATE MODEL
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
                    "Invalid validation loss detected."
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

    if total_samples != len(dataloader.dataset):

        raise RuntimeError(
            "Not all validation samples were processed."
        )

    validation_loss = (
        running_loss / total_samples
    )

    validation_accuracy = (
        correct_predictions / total_samples * 100
    )

    return validation_loss, validation_accuracy


# ==========================================================
# 10. SAVE BEST MODEL CHECKPOINT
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

        "feature_dimension": FEATURE_DIMENSION,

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
# 11. GENERATE TRAINING GRAPHS
# ==========================================================

def generate_training_graphs(history):

    epochs = history["epoch"]

    fine_tuning_epochs = [

        epoch

        for epoch, phase in zip(
            epochs,
            history["phase"]
        )

        if phase == "partial_fine_tuning"
    ]

    # ------------------------------------------------------
    # Accuracy graph
    # ------------------------------------------------------

    plt.figure(figsize=(11, 6))

    plt.plot(
        epochs,
        history["train_accuracy"],
        marker="o",
        linewidth=2,
        color="#2563eb",
        label="Training Accuracy"
    )

    plt.plot(
        epochs,
        history["val_accuracy"],
        marker="s",
        linewidth=2,
        color="#16a34a",
        label="Validation Accuracy"
    )

    plt.axhline(
        y=TARGET_ACCURACY,
        color="#dc2626",
        linestyle="--",
        label=f"Target Accuracy ({TARGET_ACCURACY:.0f}%)"
    )

    plt.axvline(
        x=MIN_EPOCHS,
        color="#d97706",
        linestyle="--",
        alpha=0.8,
        label=f"Minimum Epochs ({MIN_EPOCHS})"
    )

    plt.scatter(
        history["best_epoch"],
        history["best_val_accuracy"],
        color="#9333ea",
        s=100,
        zorder=5,
        label=(
            f"Best Accuracy "
            f"({history['best_val_accuracy']:.2f}%)"
        )
    )

    if fine_tuning_epochs:

        plt.axvline(
            x=fine_tuning_epochs[0] - 0.5,
            color="#64748b",
            linestyle=":",
            label="Fine-tuning begins"
        )

    plt.title(
        "ConvNeXt-Tiny Training and Validation Accuracy"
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
    # Loss graph
    # ------------------------------------------------------

    plt.figure(figsize=(11, 6))

    plt.plot(
        epochs,
        history["train_loss"],
        marker="o",
        linewidth=2,
        color="#2563eb",
        label="Training Loss"
    )

    plt.plot(
        epochs,
        history["val_loss"],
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
        "ConvNeXt-Tiny Training and Validation Loss"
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

        train_loss, train_accuracy = train_one_epoch(
            model,
            train_loader,
            criterion,
            optimizer,
            epoch,
            cached_features
        )

        # --------------------------------------------------
        # Validate model
        # --------------------------------------------------

        val_loss, val_accuracy = validate_model(
            model,
            validation_loader,
            criterion,
            cached_features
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
            time.perf_counter() - epoch_start
        )

        # --------------------------------------------------
        # Record epoch results
        # --------------------------------------------------

        history["epoch"].append(epoch)

        history["phase"].append(phase)

        history["train_loss"].append(train_loss)

        history["train_accuracy"].append(
            train_accuracy
        )

        history["val_loss"].append(val_loss)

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
        # Display epoch summary
        # --------------------------------------------------

        print("\n" + "-" * 75)

        print("EPOCH SUMMARY")

        print("-" * 75)

        print(
            f"Training loss       : {train_loss:.4f}"
        )

        print(
            f"Training accuracy   : {train_accuracy:.2f}%"
        )

        print(
            f"Validation loss     : {val_loss:.4f}"
        )

        print(
            f"Validation accuracy : {val_accuracy:.2f}%"
        )

        print(
            f"Learning rate       : {current_lr:.8f}"
        )

        print(
            f"Epoch duration      : {epoch_time:.2f} seconds"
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

        history["best_val_accuracy"] = best_accuracy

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
        # MINIMUM EPOCHS AND ACCURACY-BASED STOPPING
        # ==================================================

        if epoch < MIN_EPOCHS:

            if best_accuracy >= TARGET_ACCURACY:

                print(
                    "\nTarget accuracy has been achieved."
                )

            else:

                print(
                    "\nTarget accuracy not yet achieved."
                )

            print(
                f"Best validation accuracy: "
                f"{best_accuracy:.2f}%"
            )

            print(
                f"Minimum epochs required: "
                f"{MIN_EPOCHS}"
            )

            print(
                f"Remaining mandatory epochs: "
                f"{MIN_EPOCHS - epoch}"
            )

            print("Continuing training...")

        # Stop only when both conditions are satisfied.

        if (
            epoch >= MIN_EPOCHS
            and best_accuracy >= TARGET_ACCURACY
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
                f"Minimum epochs required  : {MIN_EPOCHS}"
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
                f"Best epoch               : {best_epoch}"
            )

            print(
                f"Training stopped at epoch {epoch}"
            )

            print("=" * 75)

            break

        save_training_history(history)

    return (
        best_accuracy,
        best_epoch,
        best_loss,
        target_achieved
    )


# ==========================================================
# 13. CREATE OPTIMIZER AND SCHEDULER
# ==========================================================

def create_optimizer_and_scheduler(
    parameters,
    learning_rate
):

    optimizer = torch.optim.AdamW(
        parameters,
        lr=learning_rate,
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

    return optimizer, scheduler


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

        "feature_dimension": FEATURE_DIMENSION,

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
    # Load pretrained ConvNeXt-Tiny
    # ------------------------------------------------------

    print("\nLoading pretrained ConvNeXt-Tiny...")

    model = build_convnext_model(
        pretrained=True,
        freeze_backbone=True,
        device=DEVICE
    )

    print("Model loaded successfully.")

    initial_stats = model.get_parameter_statistics()

    history["initial_parameter_statistics"] = (
        initial_stats
    )

    print(
        "Total parameters:",
        f"{initial_stats['total_parameters']:,}"
    )

    print(
        "Trainable parameters:",
        f"{initial_stats['trainable_parameters']:,}"
    )

    print(
        "Frozen parameters:",
        f"{initial_stats['frozen_parameters']:,}"
    )

    # ------------------------------------------------------
    # Load deterministic dataset subsets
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
    # Extract training features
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
    # Extract validation features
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

    history["training_feature_shape"] = list(
        train_features.shape
    )

    history["validation_feature_shape"] = list(
        val_features.shape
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

    print("\nCached feature data loaders created.")

    print(
        "Training batches:",
        len(cached_train_loader)
    )

    print(
        "Validation batches:",
        len(cached_val_loader)
    )

    # ------------------------------------------------------
    # Configure loss function
    # ------------------------------------------------------

    criterion = nn.CrossEntropyLoss()

    best_accuracy = -1.0

    best_epoch = 0

    best_loss = float("inf")

    # ======================================================
    # PHASE 1 - CLASSIFIER-ONLY TRAINING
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

    optimizer, scheduler = (
        create_optimizer_and_scheduler(
            model.classifier.parameters(),
            CLASSIFIER_LR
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
    # PHASE 2 - PARTIAL FINE-TUNING
    # ======================================================

    if (
        not target_achieved
        and len(history["epoch"]) < MAX_EPOCHS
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
            checkpoint["model_state_dict"],
            strict=True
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
        # Unfreeze final feature extraction modules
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
            "Unfrozen feature modules:",
            UNFREEZE_BLOCKS
        )

        print(
            "Trainable parameters:",
            f"{fine_tune_stats['trainable_parameters']:,}"
        )

        print(
            "Frozen parameters:",
            f"{fine_tune_stats['frozen_parameters']:,}"
        )

        # --------------------------------------------------
        # Create augmented image data loaders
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

        optimizer, scheduler = (
            create_optimizer_and_scheduler(
                trainable_parameters,
                FINE_TUNE_LR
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
        # Execute partial fine-tuning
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
        time.perf_counter() - total_start_time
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

    history.update({

        "epochs": completed_epochs,

        "epochs_completed": completed_epochs,

        "classifier_epochs_completed": (
            classifier_epochs_completed
        ),

        "fine_tuning_epochs_completed": (
            fine_tuning_epochs_completed
        ),

        "best_val_accuracy": best_accuracy,

        "best_epoch": best_epoch,

        "best_val_loss": best_loss,

        "target_achieved": target_achieved,

        "minimum_epochs_completed": (
            minimum_epochs_completed
        ),

        "final_train_accuracy": (
            history["train_accuracy"][-1]
        ),

        "final_val_accuracy": (
            history["val_accuracy"][-1]
        ),

        "final_train_loss": (
            history["train_loss"][-1]
        ),

        "final_val_loss": (
            history["val_loss"][-1]
        ),

        "total_training_time_seconds": (
            total_training_time
        ),

        "total_training_time_minutes": (
            total_training_time / 60
        ),

        "completed_at": datetime.now().isoformat(),

        "status": "completed"
    })

    if target_achieved and minimum_epochs_completed:

        history["stop_reason"] = (
            "minimum_epochs_and_target_accuracy_reached"
        )

    else:

        history["stop_reason"] = (
            "maximum_epochs_reached"
        )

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

        "feature_dimension": FEATURE_DIMENSION,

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
            BEST_MODEL_FILE.relative_to(PROJECT_ROOT)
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

    print("CONVNEXT-TINY TRAINING COMPLETED")

    print("=" * 75)

    print(
        f"Target accuracy        : "
        f"{TARGET_ACCURACY:.2f}%"
    )

    print(
        f"Minimum epochs         : {MIN_EPOCHS}"
    )

    print(
        f"Maximum epochs         : {MAX_EPOCHS}"
    )

    print(
        f"Epochs completed       : {completed_epochs}"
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
        f"Best epoch             : {best_epoch}"
    )

    print(
        f"Best val accuracy      : {best_accuracy:.2f}%"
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
        f"Best validation loss   : {best_loss:.4f}"
    )

    print(
        f"Target achieved        : {target_achieved}"
    )

    print(
        f"Minimum epochs met     : "
        f"{minimum_epochs_completed}"
    )

    print(
        f"Feature extraction time: "
        f"{history['feature_extraction_time_seconds']:.2f}s"
    )

    print(
        f"Total training time    : "
        f"{total_training_time / 60:.2f} minutes"
    )

    print(
        f"Stop reason            : {history['stop_reason']}"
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
