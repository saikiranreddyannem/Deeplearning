
import json
import time
import torch
import torch.nn as nn

from pathlib import Path

from ann_model import MalariaANN
from dataset import create_dataloaders


# --------------------------------------------------
# 1. PROJECT CONFIGURATION
# --------------------------------------------------

PROJECT_ROOT = Path(__file__).resolve().parent.parent

MODEL_DIR = PROJECT_ROOT / "models" / "ann"

RESULTS_DIR = PROJECT_ROOT / "results" / "training" / "ann"

CHECKPOINT_FILE = MODEL_DIR / "last_checkpoint.pth"

BEST_MODEL_FILE = MODEL_DIR / "best_model.pth"

HISTORY_FILE = RESULTS_DIR / "training_history.json"

EPOCHS = 10

LEARNING_RATE = 0.001

DEVICE = torch.device("cpu")

RANDOM_STATE = 42


# --------------------------------------------------
# 2. TRAINING FUNCTION
# --------------------------------------------------

def train_one_epoch(model, loader, criterion, optimizer):

    model.train()

    total_loss = 0.0
    correct_predictions = 0
    total_images = 0

    for batch_index, (images, labels) in enumerate(loader):

        images = images.to(DEVICE)
        labels = labels.to(DEVICE)

        # Clear previous gradients
        optimizer.zero_grad()

        # Forward propagation
        outputs = model(images)

        # Calculate loss
        loss = criterion(outputs, labels)

        # Backpropagation
        loss.backward()

        # Update model weights
        optimizer.step()

        # Calculate loss and accuracy
        batch_size = labels.size(0)

        total_loss += loss.item() * batch_size

        predictions = torch.argmax(outputs, dim=1)

        correct_predictions += (
            predictions == labels
        ).sum().item()

        total_images += batch_size

        if (batch_index + 1) % 100 == 0:

            print(
                f"    Training batches: "
                f"{batch_index + 1}/{len(loader)}"
            )

    epoch_loss = total_loss / total_images

    epoch_accuracy = (
        correct_predictions / total_images
    ) * 100

    return epoch_loss, epoch_accuracy


# --------------------------------------------------
# 3. VALIDATION FUNCTION
# --------------------------------------------------

def validate_model(model, loader, criterion):

    model.eval()

    total_loss = 0.0
    correct_predictions = 0
    total_images = 0

    with torch.no_grad():

        for images, labels in loader:

            images = images.to(DEVICE)
            labels = labels.to(DEVICE)

            outputs = model(images)

            loss = criterion(outputs, labels)

            batch_size = labels.size(0)

            total_loss += loss.item() * batch_size

            predictions = torch.argmax(outputs, dim=1)

            correct_predictions += (
                predictions == labels
            ).sum().item()

            total_images += batch_size

    validation_loss = total_loss / total_images

    validation_accuracy = (
        correct_predictions / total_images
    ) * 100

    return validation_loss, validation_accuracy


# --------------------------------------------------
# 4. SAVE TRAINING HISTORY
# --------------------------------------------------

def save_history(history):

    RESULTS_DIR.mkdir(
        parents=True,
        exist_ok=True
    )

    with open(HISTORY_FILE, "w", encoding="utf-8") as file:

        json.dump(history, file, indent=4)


# --------------------------------------------------
# 5. SAVE MODEL CHECKPOINT
# --------------------------------------------------

def save_checkpoint(
    model,
    optimizer,
    epoch,
    best_validation_accuracy
):

    MODEL_DIR.mkdir(
        parents=True,
        exist_ok=True
    )

    checkpoint = {
        "epoch": epoch,
        "model_state_dict": model.state_dict(),
        "optimizer_state_dict": optimizer.state_dict(),
        "best_validation_accuracy": best_validation_accuracy
    }

    torch.save(checkpoint, CHECKPOINT_FILE)


# --------------------------------------------------
# 6. MAIN TRAINING FUNCTION
# --------------------------------------------------

def main():

    print("=" * 60)
    print("             MALARIA ANN TRAINING")
    print("=" * 60)

    torch.manual_seed(RANDOM_STATE)

    print("\nExecution device:", DEVICE)

    print("Number of epochs:", EPOCHS)

    print("Learning rate:", LEARNING_RATE)

    # Create output directories
    MODEL_DIR.mkdir(parents=True, exist_ok=True)
    RESULTS_DIR.mkdir(parents=True, exist_ok=True)

    # Load dataset
    print("\nLoading ANN datasets...")

    train_loader, validation_loader, test_loader = (
        create_dataloaders("ann")
    )

    print("Training batches:", len(train_loader))
    print("Validation batches:", len(validation_loader))

    # Initialize model
    print("\nInitializing ANN model...")

    model = MalariaANN().to(DEVICE)

    # Loss function
    criterion = nn.CrossEntropyLoss()

    # Optimizer
    optimizer = torch.optim.Adam(
        model.parameters(),
        lr=LEARNING_RATE
    )

    # Training history
    history = {
        "model": "ANN",
        "image_size": 64,
        "batch_size": 32,
        "epochs": EPOCHS,
        "learning_rate": LEARNING_RATE,
        "optimizer": "Adam",
        "loss_function": "CrossEntropyLoss",
        "device": str(DEVICE),
        "train_loss": [],
        "train_accuracy": [],
        "validation_loss": [],
        "validation_accuracy": []
    }

    best_validation_accuracy = 0.0

    # --------------------------------------------------
    # EPOCH TRAINING LOOP
    # --------------------------------------------------

    for epoch in range(EPOCHS):

        start_time = time.time()

        print("\n" + "=" * 60)

        print(f"EPOCH {epoch + 1}/{EPOCHS}")

        print("=" * 60)

        # Training
        train_loss, train_accuracy = train_one_epoch(
            model,
            train_loader,
            criterion,
            optimizer
        )

        # Validation
        validation_loss, validation_accuracy = validate_model(
            model,
            validation_loader,
            criterion
        )

        epoch_time = time.time() - start_time

        # Store metrics
        history["train_loss"].append(train_loss)

        history["train_accuracy"].append(train_accuracy)

        history["validation_loss"].append(validation_loss)

        history["validation_accuracy"].append(
            validation_accuracy
        )

        # Display metrics
        print("\nEpoch Results")

        print(f"Training Loss: {train_loss:.4f}")

        print(f"Training Accuracy: {train_accuracy:.2f}%")

        print(f"Validation Loss: {validation_loss:.4f}")

        print(f"Validation Accuracy: {validation_accuracy:.2f}%")

        print(f"Epoch Time: {epoch_time:.2f} seconds")

        # Save latest checkpoint after every epoch
        if validation_accuracy > best_validation_accuracy:

            best_validation_accuracy = validation_accuracy

            torch.save(
                {
                    "epoch": epoch + 1,
                    "model_state_dict": model.state_dict(),
                    "validation_accuracy": validation_accuracy
                },
                BEST_MODEL_FILE
            )

            print("\nNew best ANN model saved!")

        save_checkpoint(
            model,
            optimizer,
            epoch + 1,
            best_validation_accuracy
        )

        # Save history after every epoch
        save_history(history)

        print("\nCheckpoint and training history saved.")

    # --------------------------------------------------
    # TRAINING COMPLETION
    # --------------------------------------------------

    print("\n" + "=" * 60)

    print("ANN TRAINING COMPLETED!")

    print("=" * 60)

    print(
        f"Best Validation Accuracy: "
        f"{best_validation_accuracy:.2f}%"
    )

    print("\nBest model:", BEST_MODEL_FILE)

    print("Latest checkpoint:", CHECKPOINT_FILE)

    print("Training history:", HISTORY_FILE)

    print("\nNote: Test data has not been used for training.")

    print("It will be used during final model evaluation.")


if __name__ == "__main__":

    main()
