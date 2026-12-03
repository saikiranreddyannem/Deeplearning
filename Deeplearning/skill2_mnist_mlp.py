
# ============================================================
# SKILL 2: MNIST MLP
# Forward Propagation, Backpropagation and Gradient Verification
# ============================================================


# MODULE 1: IMPORT LIBRARIES

import torch
import torch.nn.functional as F
from torch.utils.data import DataLoader
from torchvision import datasets, transforms
import matplotlib.pyplot as plt


# MODULE 2: CONFIGURATION

INPUT_SIZE = 784
HIDDEN_SIZE = 128
OUTPUT_SIZE = 10
BATCH_SIZE = 32

print("\n========== CONFIGURATION ==========")

print("Input neurons  :", INPUT_SIZE)
print("Hidden neurons :", HIDDEN_SIZE)
print("Output neurons :", OUTPUT_SIZE)
print("Batch size     :", BATCH_SIZE)


# MODULE 3: LOAD THE MNIST DATASET

print("\n========== LOADING MNIST DATASET ==========")

transform = transforms.ToTensor()

train_dataset = datasets.MNIST(
    root="./data",
    train=True,
    download=True,
    transform=transform
)

train_loader = DataLoader(
    train_dataset,
    batch_size=BATCH_SIZE,
    shuffle=True
)

images, labels = next(iter(train_loader))

print("Images shape:", images.shape)
print("Labels shape:", labels.shape)


# MODULE 4: FLATTEN THE IMAGES

print("\n========== FLATTENING IMAGES ==========")

X = images.reshape(-1, INPUT_SIZE)

print("Input shape :", X.shape)
print("Label shape :", labels.shape)


# MODULE 5: INITIALIZE NETWORK PARAMETERS

print("\n========== INITIALIZING PARAMETERS ==========")

W1 = torch.empty(
    HIDDEN_SIZE,
    INPUT_SIZE,
    requires_grad=True
)

b1 = torch.zeros(
    HIDDEN_SIZE,
    requires_grad=True
)

W2 = torch.empty(
    OUTPUT_SIZE,
    HIDDEN_SIZE,
    requires_grad=True
)

b2 = torch.zeros(
    OUTPUT_SIZE,
    requires_grad=True
)

torch.nn.init.kaiming_uniform_(W1)

torch.nn.init.kaiming_uniform_(
    W2,
    nonlinearity="linear"
)

print("W1 shape:", W1.shape)
print("b1 shape:", b1.shape)
print("W2 shape:", W2.shape)
print("b2 shape:", b2.shape)


# MODULE 6: FORWARD PROPAGATION - HIDDEN LAYER

print("\n========== FORWARD PROPAGATION: HIDDEN LAYER ==========")

Z1 = X @ W1.T + b1

H1 = F.relu(Z1)

print("Z1 shape:", Z1.shape)
print("H1 shape:", H1.shape)


# MODULE 7: FORWARD PROPAGATION - OUTPUT LAYER

print("\n========== FORWARD PROPAGATION: OUTPUT LAYER ==========")

Z2 = H1 @ W2.T + b2

probabilities = F.softmax(Z2, dim=1)

print("Z2 shape:", Z2.shape)

print("\nProbabilities of first two images:")

print(probabilities[:2])


# MODULE 8: CROSS-ENTROPY LOSS

print("\n========== CROSS ENTROPY LOSS ==========")

loss = F.cross_entropy(Z2, labels)

print("Cross Entropy Loss:", loss.item())


# MODULE 9: MANUAL BACKPROPAGATION - OUTPUT LAYER

print("\n========== MANUAL BACKPROPAGATION: OUTPUT LAYER ==========")

B = X.shape[0]

one_hot = F.one_hot(
    labels,
    OUTPUT_SIZE
).float()

dZ2 = (probabilities - one_hot) / B

dW2 = dZ2.T @ H1

db2 = dZ2.sum(dim=0)

print("dZ2 shape:", dZ2.shape)
print("dW2 shape:", dW2.shape)
print("db2 shape:", db2.shape)


# MODULE 10: MANUAL BACKPROPAGATION - HIDDEN LAYER

print("\n========== MANUAL BACKPROPAGATION: HIDDEN LAYER ==========")

dH1 = dZ2 @ W2

dZ1 = dH1 * (Z1 > 0).float()

dW1 = dZ1.T @ X

db1 = dZ1.sum(dim=0)

print("dH1 shape:", dH1.shape)
print("dZ1 shape:", dZ1.shape)
print("dW1 shape:", dW1.shape)
print("db1 shape:", db1.shape)


# MODULE 11: PYTORCH AUTOGRAD

print("\n========== PYTORCH AUTOGRAD ==========")

loss.backward()

auto_dW1 = W1.grad
auto_db1 = b1.grad
auto_dW2 = W2.grad
auto_db2 = b2.grad

print("Autograd gradients calculated successfully!")


# MODULE 12: VERIFY THE GRADIENTS

print("\n========== GRADIENT VERIFICATION ==========")

print(
    "W1 gradient difference:",
    (dW1 - auto_dW1).abs().max().item()
)

print(
    "b1 gradient difference:",
    (db1 - auto_db1).abs().max().item()
)

print(
    "W2 gradient difference:",
    (dW2 - auto_dW2).abs().max().item()
)

print(
    "b2 gradient difference:",
    (db2 - auto_db2).abs().max().item()
)


# MODULE 13: PREDICTIONS

print("\n========== PREDICTIONS ==========")

predictions = torch.argmax(
    probabilities,
    dim=1
)

for i in range(2):

    print("\nImage:", i + 1)

    print("Actual:", labels[i].item())

    print("Predicted:", predictions[i].item())

    print("\nClass Probabilities:")

    for digit in range(OUTPUT_SIZE):

        print(
            digit,
            probabilities[i, digit].item()
        )


# MODULE 14: DISPLAY SAMPLE IMAGES

print("\n========== DISPLAYING MNIST IMAGES ==========")

fig, axes = plt.subplots(
    1,
    2,
    figsize=(6, 3)
)

for i, ax in enumerate(axes):

    ax.imshow(
        images[i].squeeze(),
        cmap="gray"
    )

    ax.set_title(
        f"Actual: {labels[i].item()}"
    )

    ax.axis("off")

plt.tight_layout()

plt.show()


# MODULE 15: FINAL EXECUTION STATUS

print("\n========== FINAL EXECUTION STATUS ==========")

print("Forward Propagation       : Completed")

print("Cross Entropy Loss        : Completed")

print("Manual Backpropagation    : Completed")

print("PyTorch Autograd          : Completed")

print("Gradient Verification     : Completed")

print("\nNo weight updates performed.")

print("\nProgram execution completed!")
