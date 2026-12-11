
import torch
import torch.nn as nn
import torch.optim as optim

from torch.utils.data import DataLoader, Subset
from torchvision import datasets, transforms

import numpy as np
import matplotlib.pyplot as plt

from sklearn.metrics import (
    classification_report,
    confusion_matrix,
    ConfusionMatrixDisplay
)

# =====================================================
# 1. CONFIGURATION
# =====================================================

BATCH_SIZE = 128
EPOCHS = 2
LEARNING_RATE = 0.001
DATA_PERCENT = 5

device = torch.device("cpu")

print("Device:", device)

# =====================================================
# 2. LOAD MNIST DATASET
# =====================================================

transform = transforms.Compose([
    transforms.Resize((32, 32)),
    transforms.ToTensor(),
    transforms.Normalize((0.5,), (0.5,))
])

train_dataset = datasets.MNIST(
    root="./data",
    train=True,
    download=True,
    transform=transform
)

test_dataset = datasets.MNIST(
    root="./data",
    train=False,
    download=True,
    transform=transform
)

train_size = int(len(train_dataset) * DATA_PERCENT / 100)
test_size = int(len(test_dataset) * DATA_PERCENT / 100)

train_dataset = Subset(
    train_dataset,
    range(train_size)
)

test_dataset = Subset(
    test_dataset,
    range(test_size)
)

train_loader = DataLoader(
    train_dataset,
    batch_size=BATCH_SIZE,
    shuffle=True,
    num_workers=0
)

test_loader = DataLoader(
    test_dataset,
    batch_size=BATCH_SIZE,
    shuffle=False,
    num_workers=0
)

print("Training samples:", len(train_dataset))
print("Testing samples:", len(test_dataset))

# =====================================================
# 3. CONVNEXT BLOCK
# =====================================================

class ConvNeXtBlock(nn.Module):

    def __init__(self, channels):

        super().__init__()

        self.block = nn.Sequential(

            # Depthwise convolution
            nn.Conv2d(
                channels,
                channels,
                kernel_size=7,
                padding=3,
                groups=channels
            ),

            # Channel-wise normalization
            nn.GroupNorm(1, channels),

            # Pointwise expansion
            nn.Conv2d(
                channels,
                channels * 2,
                kernel_size=1
            ),

            nn.GELU(),

            # Pointwise projection
            nn.Conv2d(
                channels * 2,
                channels,
                kernel_size=1
            )
        )

    def forward(self, x):

        return x + self.block(x)


# =====================================================
# 4. LIGHTWEIGHT CONVNEXT MODEL
# =====================================================

class LightweightConvNeXt(nn.Module):

    def __init__(self):

        super().__init__()

        self.stem = nn.Sequential(

            nn.Conv2d(
                1,
                16,
                kernel_size=3,
                stride=2,
                padding=1
            ),

            nn.GELU()
        )

        self.convnext_block = nn.Sequential(
            ConvNeXtBlock(16),
            ConvNeXtBlock(16)
        )

        self.pool = nn.AdaptiveAvgPool2d(1)

        self.classifier = nn.Linear(16, 10)

    def forward(self, x):

        x = self.stem(x)

        x = self.convnext_block(x)

        x = self.pool(x)

        x = torch.flatten(x, 1)

        x = self.classifier(x)

        return x


model = LightweightConvNeXt().to(device)

print("\nModel Architecture:")
print(model)

print(
    "\nTotal Parameters:",
    sum(p.numel() for p in model.parameters())
)

# =====================================================
# 5. LOSS FUNCTION AND OPTIMIZER
# =====================================================

criterion = nn.CrossEntropyLoss()

optimizer = optim.Adam(
    model.parameters(),
    lr=LEARNING_RATE
)

# =====================================================
# 6. TRAINING
# =====================================================

train_losses = []
train_accuracies = []

print("\nStarting Training...\n")

for epoch in range(EPOCHS):

    model.train()

    running_loss = 0.0
    correct = 0
    total = 0

    for images, labels in train_loader:

        images = images.to(device)
        labels = labels.to(device)

        optimizer.zero_grad()

        outputs = model(images)

        loss = criterion(outputs, labels)

        loss.backward()

        optimizer.step()

        running_loss += loss.item()

        _, predicted = torch.max(outputs, 1)

        total += labels.size(0)

        correct += (predicted == labels).sum().item()

    epoch_loss = running_loss / len(train_loader)

    epoch_accuracy = 100 * correct / total

    train_losses.append(epoch_loss)
    train_accuracies.append(epoch_accuracy)

    print(
        f"Epoch [{epoch + 1}/{EPOCHS}] "
        f"Loss: {epoch_loss:.4f} "
        f"Accuracy: {epoch_accuracy:.2f}%"
    )

print("\nTraining Completed!")

# =====================================================
# 7. MODEL EVALUATION
# =====================================================

model.eval()

all_predictions = []
all_labels = []

with torch.no_grad():

    for images, labels in test_loader:

        outputs = model(images)

        _, predicted = torch.max(outputs, 1)

        all_predictions.extend(predicted.numpy())
        all_labels.extend(labels.numpy())

test_accuracy = (
    np.array(all_predictions) == np.array(all_labels)
).mean() * 100

print("\nTest Accuracy:", round(test_accuracy, 2), "%")

print("\nClassification Report:\n")

print(
    classification_report(
        all_labels,
        all_predictions,
        labels=list(range(10)),
        zero_division=0
    )
)

# =====================================================
# 8. TRAINING LOSS AND ACCURACY
# =====================================================

plt.figure(figsize=(10, 4))

plt.subplot(1, 2, 1)

plt.plot(train_losses, marker="o")

plt.title("Training Loss")
plt.xlabel("Epoch")
plt.ylabel("Loss")

plt.subplot(1, 2, 2)

plt.plot(train_accuracies, marker="o")

plt.title("Training Accuracy")
plt.xlabel("Epoch")
plt.ylabel("Accuracy (%)")

plt.tight_layout()

plt.savefig("lightweight_convnext_training.png")

plt.show()

# =====================================================
# 9. CONFUSION MATRIX
# =====================================================

cm = confusion_matrix(
    all_labels,
    all_predictions,
    labels=list(range(10))
)

disp = ConfusionMatrixDisplay(
    confusion_matrix=cm
)

disp.plot(cmap="Blues")

plt.title("Lightweight ConvNeXt Confusion Matrix")

plt.savefig("lightweight_convnext_confusion_matrix.png")

plt.show()

# =====================================================
# 10. SAVE MODEL
# =====================================================

torch.save(
    model.state_dict(),
    "lightweight_convnext_mnist.pth"
)

print("\nModel saved successfully!")
print("File: lightweight_convnext_mnist.pth")
