
import json
import time
from pathlib import Path

import torch
import torch.nn as nn
import torch.optim as optim

from tqdm import tqdm

from dataset import create_dataloaders
from resnet_model import MalariaResNet18


# --------------------------------------------------
# 1. PROJECT CONFIGURATION
# --------------------------------------------------

PROJECT_ROOT = Path(__file__).resolve().parent.parent

MODEL_DIR = PROJECT_ROOT / "models" / "resnet18"

RESULTS_DIR = (
    PROJECT_ROOT
    / "results"
    / "training"
    / "resnet18"
)

BEST_MODEL_PATH = MODEL_DIR / "best_model.pth"

LAST_CHECKPOINT_PATH = MODEL_DIR / "last_checkpoint.pth"

HISTORY_PATH = RESULTS_DIR / "training_history.json"


# Training configuration

TOTAL_EPOCHS = 10

FROZEN_EPOCHS = 2

NUM_CLASSES = 2

DEVICE = torch.device("cpu")


# Learning rates

FC_LEARNING_RATE = 0.001

FINE_TUNE_LEARNING_RATE = 0.0001


# --------------------------------------------------
# 2. CREATE REQUIRED DIRECTORIES
# --------------------------------------------------

MODEL_DIR.mkdir(
    parents=True,
    exist_ok=True
)

RESULTS_DIR.mkdir(
    parents=True,
    exist_ok=True
)


# --------------------------------------------------
# 3. SAVE TRAINING HISTORY
# --------------------------------------------------

def save_history(history):

    with open(
        HISTORY_PATH,
        "w",
        encoding="utf-8"
    ) as file:

        json.dump(
            history,
            file,
            indent=4
        )


# --------------------------------------------------
# 4. SAVE MODEL CHECKPOINT
# --------------------------------------------------

def save_checkpoint(
    model,
    optimizer,
    epoch,
    best_val_accuracy,
    history,
    phase
):

    checkpoint = {

        "epoch": epoch,

        "model_state_dict": model.state_dict(),

        "optimizer_state_dict": optimizer.state_dict(),

        "best_val_accuracy": best_val_accuracy,

        "history": history,

        "phase": phase,

        "class_to_index": {
            "Parasitized": 0,
            "Uninfected": 1
        },

        "image_size": 160,

        "normalization": "ImageNet"

    }

    torch.save(
        checkpoint,
        LAST_CHECKPOINT_PATH
    )


# --------------------------------------------------
# 5. TRAINING FUNCTION
# --------------------------------------------------

def train_one_epoch(
    model,
    loader,
    criterion,
    optimizer,
    epoch,
    phase
):

    model.train()

    # Keep frozen backbone BatchNorm layers
    # in evaluation mode.

    if phase == 1:

        model.model.eval()

        model.model.fc.train()

    else:

        model.model.eval()

        model.model.layer4.train()

        model.model.fc.train()

    running_loss = 0.0

    correct_predictions = 0

    total_predictions = 0

    progress_bar = tqdm(
        loader,
        desc=f"Epoch {epoch}/{TOTAL_EPOCHS} - Training"
    )

    for images, labels in progress_bar:

        images = images.to(DEVICE)

        labels = labels.to(DEVICE)

        # Clear previous gradients

        optimizer.zero_grad()

        # Forward propagation

        outputs = model(images)

        # Calculate loss

        loss = criterion(
            outputs,
            labels
        )

        # Backpropagation

        loss.backward()

        # Update model parameters

        optimizer.step()

        # Calculate training statistics

        running_loss += (
            loss.item() * images.size(0)
        )

        _, predicted = torch.max(
            outputs.data,
            1
        )

        total_predictions += labels.size(0)

        correct_predictions += (
            predicted == labels
        ).sum().item()

        progress_bar.set_postfix({

            "loss": f"{loss.item():.4f}",

            "accuracy": (
                f"{100 * correct_predictions / total_predictions:.2f}%"
            )

        })

    epoch_loss = (
        running_loss / total_predictions
    )

    epoch_accuracy = (
        100 * correct_predictions / total_predictions
    )

    return epoch_loss, epoch_accuracy


# --------------------------------------------------
# 6. VALIDATION FUNCTION
# --------------------------------------------------

def validate(
    model,
    loader,
    criterion
):

    model.eval()

    running_loss = 0.0

    correct_predictions = 0

    total_predictions = 0

    with torch.no_grad():

        progress_bar = tqdm(
            loader,
            desc="Validation"
        )

        for images, labels in progress_bar:

            images = images.to(DEVICE)

            labels = labels.to(DEVICE)

            outputs = model(images)

            loss = criterion(
                outputs,
                labels
            )

            running_loss += (
                loss.item() * images.size(0)
            )

            _, predicted = torch.max(
                outputs.data,
                1
            )

            total_predictions += labels.size(0)

            correct_predictions += (
                predicted == labels
            ).sum().item()

    val_loss = (
        running_loss / total_predictions
    )

    val_accuracy = (
        100 * correct_predictions / total_predictions
    )

    return val_loss, val_accuracy


# --------------------------------------------------
# 7. MAIN TRAINING PROCESS
# --------------------------------------------------

def main():

    print("=" * 65)

    print("             RESNET18 TRAINING")

    print("=" * 65)

    print("\nDevice:", DEVICE)

    print("Total epochs:", TOTAL_EPOCHS)

    print("Frozen backbone epochs:", FROZEN_EPOCHS)

    print(
        "Fine-tuning epochs:",
        TOTAL_EPOCHS - FROZEN_EPOCHS
    )

    # ----------------------------------------------
    # Load dataset
    # ----------------------------------------------

    print("\nLoading malaria dataset...")

    (
        train_loader,
        validation_loader,
        test_loader
    ) = create_dataloaders("resnet18")

    print("\nDataset loaded successfully.")

    print(
        "Training images:",
        len(train_loader.dataset)
    )

    print(
        "Validation images:",
        len(validation_loader.dataset)
    )

    # Test loader is deliberately not used during training.
    # The test set remains untouched until final evaluation.

    # ----------------------------------------------
    # Create ResNet18 model
    # ----------------------------------------------

    print("\nLoading pretrained ResNet18...")

    model = MalariaResNet18(
        num_classes=NUM_CLASSES,
        pretrained=True,
        freeze_backbone=True
    )

    model = model.to(DEVICE)

    total_parameters, trainable_parameters = (
        model.count_parameters()
    )

    print("\nModel parameters:")

    print(
        "Total parameters:",
        f"{total_parameters:,}"
    )

    print(
        "Initially trainable parameters:",
        f"{trainable_parameters:,}"
    )

    # ----------------------------------------------
    # Loss function
    # ----------------------------------------------

    criterion = nn.CrossEntropyLoss()

    # ----------------------------------------------
    # Phase 1 optimizer
    # Train only the classification layer
    # ----------------------------------------------

    optimizer = optim.Adam(

        model.model.fc.parameters(),

        lr=FC_LEARNING_RATE

    )

    # ----------------------------------------------
    # Training history
    # ----------------------------------------------

    history = {

        "model": "ResNet18",

        "device": str(DEVICE),

        "image_size": 160,

        "batch_size": 8,

        "total_epochs": TOTAL_EPOCHS,

        "frozen_epochs": FROZEN_EPOCHS,

        "fine_tune_learning_rate": FINE_TUNE_LEARNING_RATE,

        "fc_learning_rate": FC_LEARNING_RATE,

        "epochs": []

    }

    best_val_accuracy = 0.0

    # ----------------------------------------------
    # Start training
    # ----------------------------------------------

    print("\nStarting ResNet18 training...")

    overall_start_time = time.perf_counter()

    try:

        for epoch in range(1, TOTAL_EPOCHS + 1):

            epoch_start_time = time.perf_counter()

            # --------------------------------------
            # Switch to fine-tuning after frozen phase
            # --------------------------------------

            if epoch == FROZEN_EPOCHS + 1:

                print("\n" + "=" * 65)

                print("STARTING RESNET18 FINE-TUNING")

                print("=" * 65)

                model.unfreeze_layer4()

                _, trainable_parameters = (
                    model.count_parameters()
                )

                print(
                    "Trainable parameters:",
                    f"{trainable_parameters:,}"
                )

                # Create optimizer with separate
                # learning rates for layer4 and fc.

                optimizer = optim.Adam([

                    {
                        "params": model.model.layer4.parameters(),

                        "lr": FINE_TUNE_LEARNING_RATE

                    },

                    {
                        "params": model.model.fc.parameters(),

                        "lr": FC_LEARNING_RATE

                    }

                ])

            # --------------------------------------
            # Identify current training phase
            # --------------------------------------

            if epoch <= FROZEN_EPOCHS:

                phase = 1

                phase_name = "Frozen backbone"

            else:

                phase = 2

                phase_name = "Fine-tuning"

            print("\n" + "=" * 65)

            print(
                f"EPOCH {epoch}/{TOTAL_EPOCHS}"
            )

            print("Training phase:", phase_name)

            print("=" * 65)

            # --------------------------------------
            # Training
            # --------------------------------------

            train_loss, train_accuracy = train_one_epoch(

                model,

                train_loader,

                criterion,

                optimizer,

                epoch,

                phase

            )

            # --------------------------------------
            # Validation
            # --------------------------------------

            val_loss, val_accuracy = validate(

                model,

                validation_loader,

                criterion

            )

            epoch_time = (
                time.perf_counter() - epoch_start_time
            )

            # --------------------------------------
            # Print epoch results
            # --------------------------------------

            print("\nEPOCH RESULTS")

            print(
                f"Training Loss: {train_loss:.4f}"
            )

            print(
                f"Training Accuracy: {train_accuracy:.2f}%"
            )

            print(
                f"Validation Loss: {val_loss:.4f}"
            )

            print(
                f"Validation Accuracy: {val_accuracy:.2f}%"
            )

            print(
                f"Epoch Time: {epoch_time / 60:.2f} minutes"
            )

            # --------------------------------------
            # Store training history
            # --------------------------------------

            epoch_record = {

                "epoch": epoch,

                "phase": phase_name,

                "train_loss": train_loss,

                "train_accuracy": train_accuracy,

                "val_loss": val_loss,

                "val_accuracy": val_accuracy,

                "epoch_time_seconds": epoch_time

            }

            history["epochs"].append(
                epoch_record
            )

            # --------------------------------------
            # Save latest checkpoint
            # --------------------------------------

            save_checkpoint(

                model,

                optimizer,

                epoch,

                best_val_accuracy,

                history,

                phase_name

            )

            # Save training history

            save_history(history)

            # --------------------------------------
            # Save best model
            # --------------------------------------

            if val_accuracy > best_val_accuracy:

                best_val_accuracy = val_accuracy

                torch.save(

                    model.state_dict(),

                    BEST_MODEL_PATH

                )

                print(
                    "\nBest model updated successfully!"
                )

                print(
                    "Best validation accuracy:",
                    f"{best_val_accuracy:.2f}%"
                )

            print("\nCheckpoint saved.")

    except KeyboardInterrupt:

        print("\nTraining interrupted by user.")

        print(
            "The latest completed epoch checkpoint "
            "has been preserved."
        )

        print(
            "Training history has also been saved."
        )

        return

    # ----------------------------------------------
    # Training completed
    # ----------------------------------------------

    total_training_time = (
        time.perf_counter() - overall_start_time
    )

    print("\n" + "=" * 65)

    print("RESNET18 TRAINING COMPLETED!")

    print("=" * 65)

    print(
        "Best validation accuracy:",
        f"{best_val_accuracy:.2f}%"
    )

    print(
        "Total training time:",
        f"{total_training_time / 60:.2f} minutes"
    )

    print("\nSaved files:")

    print("Best model:", BEST_MODEL_PATH)

    print("Last checkpoint:", LAST_CHECKPOINT_PATH)

    print("Training history:", HISTORY_PATH)

    print("\nThe test dataset has not been used.")

    print("=" * 65)


# --------------------------------------------------
# 8. EXECUTION
# --------------------------------------------------

if __name__ == "__main__":

    main()
