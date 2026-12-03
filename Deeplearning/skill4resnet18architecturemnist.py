
# ============================================================
# RESNET-18 WITH MNIST DATASET
# Architecture Preparation and Forward-Pass Verification
# ============================================================


# MODULE 1: IMPORTS AND CONFIGURATION

import torch
import torch.nn as nn

from torchvision import datasets, transforms, models
from torch.utils.data import DataLoader, Subset

import matplotlib.pyplot as plt


BATCH_SIZE = 32
IMAGE_SIZE = 64
NUM_CLASSES = 10


# ============================================================
# MODULE 2: LOAD MNIST AND SELECT SAMPLES
# ============================================================

train_data = datasets.MNIST(
    root='./data',
    train=True,
    download=True
)

test_data = datasets.MNIST(
    root='./data',
    train=False,
    download=True
)

# Select a small subset of images
train_data = Subset(train_data, range(800))
test_data = Subset(test_data, range(200))

print("Training samples:", len(train_data))
print("Testing samples:", len(test_data))


# ============================================================
# MODULE 3: VISUALIZE SAMPLE IMAGES
# ============================================================

fig, axes = plt.subplots(2, 5, figsize=(10, 5))

for i, ax in enumerate(axes.flat):

    image, label = train_data[i]

    ax.imshow(image, cmap='gray')
    ax.set_title('Label: ' + str(label))
    ax.axis('off')

plt.tight_layout()
plt.show()


# ============================================================
# MODULE 4: PREPROCESSING AND AUGMENTATION
# ============================================================

train_transform = transforms.Compose([

    transforms.Resize((IMAGE_SIZE, IMAGE_SIZE)),

    transforms.RandomRotation(10),

    transforms.ToTensor(),

    transforms.Normalize((0.1307,), (0.3081,))
])


test_transform = transforms.Compose([

    transforms.Resize((IMAGE_SIZE, IMAGE_SIZE)),

    transforms.ToTensor(),

    transforms.Normalize((0.1307,), (0.3081,))
])


# Attach separate transformations to the datasets
train_data.dataset.transform = train_transform
test_data.dataset.transform = test_transform


# ============================================================
# MODULE 5: CREATE DATALOADERS
# ============================================================

train_loader = DataLoader(
    train_data,
    batch_size=BATCH_SIZE,
    shuffle=True
)

test_loader = DataLoader(
    test_data,
    batch_size=BATCH_SIZE,
    shuffle=False
)


# Inspect one training batch
images, labels = next(iter(train_loader))

print("\nImage batch shape:", images.shape)
print("Label batch shape:", labels.shape)


# ============================================================
# MODULE 6: LOAD AND ADAPT RESNET-18
# ============================================================

model = models.resnet18(weights=None)


# Modify the first convolutional layer
# Original ResNet-18 expects 3-channel RGB images.
# MNIST contains 1-channel grayscale images.

model.conv1 = nn.Conv2d(
    in_channels=1,
    out_channels=64,
    kernel_size=7,
    stride=2,
    padding=3,
    bias=False
)


# Modify the final fully connected layer
# MNIST contains 10 classes (digits 0 to 9).

model.fc = nn.Linear(512, NUM_CLASSES)


print("\nResNet-18 Model Architecture:")
print(model)


# ============================================================
# MODULE 7: COUNT MODEL PARAMETERS
# ============================================================

total_params = sum(
    p.numel() for p in model.parameters()
)

trainable_params = sum(
    p.numel() for p in model.parameters()
    if p.requires_grad
)


print("\nTotal Parameters:", total_params)

print("Trainable Parameters:", trainable_params)


# ============================================================
# MODULE 8: VERIFY WITH A FORWARD PASS
# ============================================================

model.eval()

images, labels = next(iter(train_loader))


with torch.no_grad():

    output = model(images)


print("\nForward Pass Verification")

print("Input Shape:", images.shape)

print("Output Shape:", output.shape)


# ============================================================
# END OF PROGRAM
# ============================================================

print("\nResNet-18 MNIST architecture verification completed!")
