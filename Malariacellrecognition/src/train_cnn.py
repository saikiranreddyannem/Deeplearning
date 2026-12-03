
import os
import sys
import json
import time
import torch
import torch.nn as nn
import torch.optim as optim

from cnn_model import MalariaCNN
from dataset import create_dataloaders


# ============================================================
# 1. CONFIGURATION
# ============================================================

BASE_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))

MODEL_DIR = os.path.join(BASE_DIR, "models", "cnn")

RESULTS_DIR = os.path.join(
    BASE_DIR, "results", "training", "cnn"
)

CHECKPOINT_FILE = os.path.join(
    MODEL_DIR, "last_checkpoint.pth"
)

BEST_MODEL_FILE = os.path.join(
    MODEL_DIR, "best_model.pth"
)

HISTORY_FILE = os.path.join(
    RESULTS_DIR, "training_history.json"
)

EPOCHS = 10
LEARNING_RATE = 0.001

DEVICE = torch.device("cpu")


# ============================================================
# 2. TRAINING FUNCTION
# ============================================================

def train_one_epoch(model, loader, criterion, optimizer):

    model.train()

    running_loss = 0.0
    correct = 0
    total = 0

    for batch_index, (images, labels) in enumerate(loader):

        images = images.to(DEVICE)
        labels = labels.to(DEVICE)

        # Clear previous gradients
        optimizer.zero_grad()

        # Forward pass
        outputs = model(images)

        # Calculate loss
        loss = criterion(outputs, labels)

        # Backpropagation
        loss.backward()

        # Update weights
        optimizer.step()

        running_loss += loss.item()

        # Calculate accuracy
        _, predicted = torch.max(outputs, 1)

        total += labels.size(0)
        correct += (predicted == labels).sum().item()

        if (batch_index + 1) % 100 == 0:
            print(
                f"    Training batches: "
                f"{batch_index + 1}/{len(loader)}"
            )

    epoch_loss = running_loss / len(loader)
    epoch_accuracy = 100 * correct / total

    return epoch_loss, epoch_accuracy


# ============================================================
# 3. VALIDATION FUNCTION
# ============================================================

def validate_model(model, loader, criterion):

    model.eval()

    running_loss = 0.0
    correct = 0
    total = 0

    with torch.no_grad():

        for images, labels in loader:

            images = images.to(DEVICE)
            labels = labels.to(DEVICE)

            outputs = model(images)

            loss = criterion(outputs, labels)

            running_loss += loss.item()

            _, predicted = torch.max(outputs, 1)

            total += labels.size(0)
            correct += (predicted == labels).sum().item()

    validation_loss = running_loss / len(loader)
    validation_accuracy = 100 * correct / total

    return validation_loss, validation_accuracy


# ============================================================
# 4. SAVE TRAINING HISTORY
# ============================================================

def save_history(history):

    with open(HISTORY_FILE, "w") as file:

        json.dump(history, file, indent=4)


# ============================================================
# 5. SAVE CHECKPOINT
# ============================================================

def save_checkpoint(
    model,
    optimizer,
    epoch,
    best_validation_accuracy
):

    checkpoint = {

        "epoch": epoch,

        "model_state_dict": model.state_dict(),

        "optimizer_state_dict": optimizer.state_dict(),

        "best_validation_accuracy": best_validation_accuracy
    }

    torch.save(checkpoint, CHECKPOINT_FILE)


# ============================================================
# 6. MAIN TRAINING PROGRAM
# ============================================================

def main():

    print("=" * 60)
    print("             MALARIA CNN TRAINING")
    print("=" * 60)

    print("\nExecution device:", DEVICE)
    print("Number of epochs:", EPOCHS)
    print("Learning rate:", LEARNING_RATE)

    # Create directories
    os.makedirs(MODEL_DIR, exist_ok=True)
    os.makedirs(RESULTS_DIR, exist_ok=True)

    # Load datasets
    print("\nLoading CNN datasets...")

    train_loader, val_loader, test_loader = (
        create_dataloaders("cnn")
    )

    print("\nInitializing CNN model...")

    model = MalariaCNN().to(DEVICE)

    # Loss function
    criterion = nn.CrossEntropyLoss()

    # Optimizer
    optimizer = optim.Adam(
        model.parameters(),
        lr=LEARNING_RATE
    )

    # Training history
    history = {

        "model": "Custom CNN",

        "epochs": EPOCHS,

        "learning_rate": LEARNING_RATE,

        "image_size": 128,

        "batch_size": 16,

        "train_loss": [],

        "train_accuracy": [],

        "validation_loss": [],

        "validation_accuracy": []
    }

    best_validation_accuracy = 0.0

    # ========================================================
    # EPOCH LOOP
    # ========================================================

    for epoch in range(EPOCHS):

        print("\n" + "=" * 60)

        print(f"EPOCH {epoch + 1}/{EPOCHS}")

        print("=" * 60)

        start_time = time.time()

        # Training
        train_loss, train_accuracy = train_one_epoch(
            model,
            train_loader,
            criterion,
            optimizer
        )

        # Validation
        val_loss, val_accuracy = validate_model(
            model,
            val_loader,
            criterion
        )

        epoch_time = time.time() - start_time

        # Store history
        history["train_loss"].append(train_loss)

        history["train_accuracy"].append(train_accuracy)

        history["validation_loss"].append(val_loss)

        history["validation_accuracy"].append(val_accuracy)

        print("\nEpoch Results")

        print(f"Training Loss: {train_loss:.4f}")

        print(f"Training Accuracy: {train_accuracy:.2f}%")

        print(f"Validation Loss: {val_loss:.4f}")

        print(f"Validation Accuracy: {val_accuracy:.2f}%")

        print(f"Epoch Time: {epoch_time:.2f} seconds")

        # Save best model
        if val_accuracy > best_validation_accuracy:

            best_validation_accuracy = val_accuracy

            torch.save(
                {
                    "epoch": epoch + 1,
                    "model_state_dict": model.state_dict(),
                    "validation_accuracy": val_accuracy
                },
                BEST_MODEL_FILE
            )

            print("\nNew best CNN model saved!")

        # Save checkpoint
        save_checkpoint(
            model,
            optimizer,
            epoch + 1,
            best_validation_accuracy
        )

        # Save history
        save_history(history)

        print("\nCheckpoint and training history saved.")

    print("\n" + "=" * 60)

    print("CNN TRAINING COMPLETED!")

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


# ============================================================
# 7. PROGRAM ENTRY POINT
# ============================================================

if __name__ == "__main__":

    try:
        main()

    except KeyboardInterrupt:
        print("\nTraining interrupted by user.")

        print(
            "The last completed epoch checkpoint "
            "should remain available."
        )

        sys.exit(1)
