
# ============================================================
# RESNET-18 TRANSFER LEARNING WITH MNIST DATASET
# PyTorch Implementation
# Session 5
# ============================================================


# MODULE 1: IMPORTS AND CONFIGURATION

import torch
import torch.nn as nn
import torch.optim as optim

from torchvision import datasets, transforms, models
from torch.utils.data import DataLoader, Subset


BATCH_SIZE = 32
EPOCHS = 3
LR = 0.001


# ============================================================
# MODULE 2: IMAGE PREPROCESSING
# ============================================================

transform = transforms.Compose([

    transforms.Resize((224, 224)),

    transforms.Grayscale(num_output_channels=3),

    transforms.ToTensor(),

    transforms.Normalize(
        (0.485, 0.456, 0.406),
        (0.229, 0.224, 0.225)
    )

])


# ============================================================
# MODULE 3: LOAD MNIST AND CREATE DATALOADERS
# ============================================================

def load_data():

    train_data = datasets.MNIST(
        root='./data',
        train=True,
        download=True,
        transform=transform
    )

    test_data = datasets.MNIST(
        root='./data',
        train=False,
        download=True,
        transform=transform
    )

    # Select a small subset
    train_data = Subset(train_data, range(1000))
    test_data = Subset(test_data, range(200))

    # Create DataLoaders
    train_loader = DataLoader(
        train_data,
        batch_size=BATCH_SIZE,
        shuffle=True
    )

    test_loader = DataLoader(
        test_data,
        batch_size=BATCH_SIZE
    )

    return train_loader, test_loader


# ============================================================
# MODULE 4: LOAD PRETRAINED RESNET-18
# ============================================================

def build_model():

    model = models.resnet18(
        weights=models.ResNet18_Weights.DEFAULT
    )

    return model


# ============================================================
# MODULE 5: FREEZE LAYERS AND REPLACE CLASSIFIER
# ============================================================

def freeze_and_replace_classifier(model):

    # Freeze all pretrained parameters
    for param in model.parameters():

        param.requires_grad = False

    # Replace final fully connected layer
    model.fc = nn.Linear(512, 10)

    return model


# ============================================================
# MODULE 6: TRAINING SETUP
# ============================================================

def train_model(model, train_loader):

    criterion = nn.CrossEntropyLoss()

    optimizer = optim.Adam(
        model.fc.parameters(),
        lr=LR
    )

    # Keep pretrained BatchNorm layers in evaluation mode
    model.eval()

    # Training loop
    for epoch in range(EPOCHS):

        total_loss = 0

        for images, labels in train_loader:

            # Forward pass
            outputs = model(images)

            # Calculate loss
            loss = criterion(outputs, labels)

            # Clear previous gradients
            optimizer.zero_grad()

            # Backpropagation
            loss.backward()

            # Update FC layer weights
            optimizer.step()

            total_loss += loss.item()

        print(
            "Epoch:", epoch + 1,
            "Loss:", total_loss / len(train_loader)
        )


# ============================================================
# MODULE 7: EVALUATE THE MODEL
# ============================================================

def evaluate_model(model, test_loader):

    model.eval()

    correct = 0
    total = 0

    with torch.no_grad():

        for images, labels in test_loader:

            outputs = model(images)

            # Get predicted class
            _, predicted = torch.max(outputs, 1)

            total += labels.size(0)

            correct += (predicted == labels).sum().item()

    accuracy = 100 * correct / total

    print("\nTest Accuracy:", accuracy, "%")


# ============================================================
# MODULE 8: MAIN FUNCTION
# ============================================================

def main():

    # Load dataset
    train_loader, test_loader = load_data()

    print("Training samples:", len(train_loader.dataset))
    print("Testing samples:", len(test_loader.dataset))

    # Build pretrained ResNet-18
    model = build_model()

    print("\nResNet-18 Model Loaded")

    # Freeze pretrained layers and replace classifier
    model = freeze_and_replace_classifier(model)

    # Train the new FC layer
    train_model(model, train_loader)

    # Evaluate the model
    evaluate_model(model, test_loader)


# ============================================================
# MODULE 9: PROGRAM EXECUTION
# ============================================================

if __name__ == "__main__":

    main()


# ============================================================
# END OF PROGRAM
# ============================================================
