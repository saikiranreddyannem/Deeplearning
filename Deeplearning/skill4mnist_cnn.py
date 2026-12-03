# ============================================================
# MNIST Handwritten Digit Classification using CNN and PyTorch
# Extracted and assembled from the supplied classroom PPT.
# ============================================================

import torch
import torch.nn as nn
from torch.utils.data import DataLoader, Subset
from torchvision import datasets, transforms
import matplotlib.pyplot as plt
from sklearn.metrics import confusion_matrix, classification_report


# -----------------------------
# 1. Configuration
# -----------------------------
DATA_PERCENT = 10
EPOCHS = 5
LR = 0.001
BATCH_SIZE = 64


# -----------------------------
# 2. Load and transform MNIST
# -----------------------------
def load_data():
    tfm = transforms.Compose([
        transforms.ToTensor(),
        transforms.Normalize((0.5,), (0.5,))
    ])

    train = datasets.MNIST(
        './data', train=True, download=True, transform=tfm
    )
    test = datasets.MNIST(
        './data', train=False, download=True, transform=tfm
    )

    # Select the first DATA_PERCENT percent of each dataset.
    n_train = int(len(train) * DATA_PERCENT / 100)
    n_test = int(len(test) * DATA_PERCENT / 100)

    train_loader = DataLoader(
        Subset(train, range(n_train)),
        batch_size=BATCH_SIZE,
        shuffle=True
    )

    test_loader = DataLoader(
        Subset(test, range(n_test)),
        batch_size=BATCH_SIZE,
        shuffle=False
    )

    return train_loader, test_loader


# -----------------------------
# 3. Define the CNN architecture
# -----------------------------
def build_model():
    return nn.Sequential(
        # First convolution block
        nn.Conv2d(1, 8, kernel_size=3, padding=1),
        nn.ReLU(),
        nn.MaxPool2d(2),

        # Second convolution block
        nn.Conv2d(8, 16, kernel_size=3, padding=1),
        nn.ReLU(),
        nn.MaxPool2d(2),

        # Classification layers
        nn.Flatten(),
        nn.Linear(16 * 7 * 7, 10)
    )


# -----------------------------
# 4. Train the CNN
# -----------------------------
def train(model, train_loader):
    loss_fn = nn.CrossEntropyLoss()
    optimizer = torch.optim.Adam(model.parameters(), lr=LR)

    losses = []
    accs = []

    for epoch in range(EPOCHS):
        model.train()

        total_loss = 0.0
        correct = 0
        total = 0

        for images, labels in train_loader:
            # 1. Forward pass
            outputs = model(images)

            # 2. Calculate loss
            loss = loss_fn(outputs, labels)

            # 3. Clear old gradients
            optimizer.zero_grad()

            # 4. Backpropagation
            loss.backward()

            # 5. Update model parameters
            optimizer.step()

            # Track loss and accuracy
            total_loss += loss.item() * len(labels)
            correct += (outputs.argmax(1) == labels).sum().item()
            total += len(labels)

        epoch_loss = total_loss / total
        epoch_acc = correct / total

        losses.append(epoch_loss)
        accs.append(epoch_acc)

        print(
            f"Epoch [{epoch + 1}/{EPOCHS}] "
            f"Loss: {epoch_loss:.4f} "
            f"Accuracy: {epoch_acc:.4f}"
        )

    return losses, accs


# -----------------------------
# 5. Evaluate on test data
# -----------------------------
def evaluate(model, test_loader):
    model.eval()

    preds = []
    all_labels = []
    images = []

    with torch.no_grad():
        for x, y in test_loader:
            outputs = model(x)

            preds.append(outputs.argmax(1))
            all_labels.append(y)
            images.append(x)

    preds = torch.cat(preds)
    all_labels = torch.cat(all_labels)
    images = torch.cat(images)

    test_accuracy = (preds == all_labels).float().mean().item()

    print(f"\nTest accuracy: {test_accuracy:.4f}")

    print("\nClassification Report:")
    print(
        classification_report(
            all_labels.numpy(),
            preds.numpy(),
            digits=3,
            zero_division=0
        )
    )

    return preds, all_labels, images


# -----------------------------
# 6. Plot training loss/accuracy
# -----------------------------
def plot_training(losses, accs):
    plt.figure(figsize=(7, 5))
    plt.plot(losses, marker='o')
    plt.title('Training loss')
    plt.xlabel('Epoch')
    plt.ylabel('Loss')
    plt.grid(True)
    plt.tight_layout()

    plt.figure(figsize=(7, 5))
    plt.plot(accs, marker='o')
    plt.title('Training accuracy')
    plt.xlabel('Epoch')
    plt.ylabel('Accuracy')
    plt.grid(True)
    plt.tight_layout()

    plt.show()


# -----------------------------
# 7. Plot confusion matrix
# -----------------------------
def plot_confusion(labels, preds):
    cm = confusion_matrix(labels.numpy(), preds.numpy())

    plt.figure(figsize=(8, 6))
    plt.imshow(cm, cmap='Blues')
    plt.title('Confusion Matrix')
    plt.xlabel('Predicted')
    plt.ylabel('True')
    plt.xticks(range(10))
    plt.yticks(range(10))
    plt.colorbar()
    plt.tight_layout()
    plt.show()


# -----------------------------
# 8. Main program
# -----------------------------
if __name__ == "__main__":
    torch.manual_seed(42)

    print("Loading MNIST dataset...")
    train_loader, test_loader = load_data()

    print("\nBuilding CNN model...")
    model = build_model()
    print(model)

    print("\nStarting training...")
    losses, accs = train(model, train_loader)

    print("\nEvaluating model...")
    preds, labels, images = evaluate(model, test_loader)

    print("\nPlotting training graphs...")
    plot_training(losses, accs)

    print("\nPlotting confusion matrix...")
    plot_confusion(labels, preds)

    # Save learned model parameters
    torch.save(model.state_dict(), "mnist_cnn.pth")
    print("\nModel saved to mnist_cnn.pth")
