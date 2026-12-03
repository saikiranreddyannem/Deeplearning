"""
Skill1b_MNIST_MLP.py

MNIST Dataset Exploration and MLP Preparation
Tasks 1-6 from the supplied PPT.

This program explores MNIST, visualizes samples, performs sampling and
normalization, and estimates MLP parameter counts. It does NOT train an MLP.
"""

import numpy as np
import matplotlib.pyplot as plt

SEED = 42
NUM_CLASSES = 10


# ---------------------------------------------------------------------
# Step 1: Load the MNIST dataset
# ---------------------------------------------------------------------
def load_mnist():
    from tensorflow.keras.datasets import mnist

    (x_train, y_train), (x_test, y_test) = mnist.load_data()
    return x_train, y_train, x_test, y_test


# ---------------------------------------------------------------------
# Step 2: Random and balanced sampling
# ---------------------------------------------------------------------
def random_subset(x, y, fraction, seed=SEED):
    """Select a random fraction of the dataset."""
    rng = np.random.default_rng(seed)
    n = int(len(x) * fraction)
    idx = rng.choice(len(x), size=n, replace=False)
    return x[idx], y[idx]


def balanced_subset(x, y, fraction, seed=SEED):
    """Select the same number of samples from each digit class."""
    rng = np.random.default_rng(seed)

    per_class = int(fraction * len(x) / NUM_CLASSES)
    per_class = min(per_class, int(np.bincount(y).min()))

    idx = []
    for digit in range(NUM_CLASSES):
        digit_idx = np.where(y == digit)[0]
        selected = rng.choice(digit_idx, size=per_class, replace=False)
        idx.extend(selected)

    idx = rng.permutation(idx)
    return x[idx], y[idx]


# ---------------------------------------------------------------------
# Task 1: Display five examples of each digit
# ---------------------------------------------------------------------
def task1_show_examples(x, y, per_class=5):
    fig, axes = plt.subplots(
        NUM_CLASSES, per_class, figsize=(10, 15)
    )

    for digit in range(NUM_CLASSES):
        samples = np.where(y == digit)[0][:per_class]

        for col, index in enumerate(samples):
            ax = axes[digit, col]
            ax.imshow(x[index], cmap="gray")
            ax.set_xticks([])
            ax.set_yticks([])

            if col == 0:
                ax.set_ylabel(
                    f"Digit {digit}",
                    rotation=0,
                    labelpad=30,
                    va="center"
                )

    fig.suptitle("Five examples of each digit", fontsize=16)
    plt.tight_layout()
    plt.show()


# ---------------------------------------------------------------------
# Task 2: Compare class frequencies
# ---------------------------------------------------------------------
def task2_compare_class_frequency(y_full, y_small):
    full_counts = np.bincount(y_full, minlength=NUM_CLASSES)
    small_counts = np.bincount(y_small, minlength=NUM_CLASSES)

    fig, axes = plt.subplots(1, 2, figsize=(11, 4))

    chart_data = [
        (axes[0], full_counts, f"Full dataset ({len(y_full)})"),
        (axes[1], small_counts, f"10% dataset ({len(y_small)})")
    ]

    for ax, counts, title in chart_data:
        ax.bar(range(NUM_CLASSES), counts)
        ax.set_xticks(range(NUM_CLASSES))
        ax.set_xlabel("Digit")
        ax.set_ylabel("Number of images")
        ax.set_title(title)

    plt.tight_layout()
    plt.show()


# ---------------------------------------------------------------------
# Task 3: Display a pixel-value heatmap for one image
# ---------------------------------------------------------------------
def task3_pixel_heatmap(x, y, index=0):
    img = x[index]

    fig, ax = plt.subplots(figsize=(8, 8))
    ax.imshow(img, cmap="hot")

    # Display the numerical value of every non-zero pixel.
    for row in range(28):
        for col in range(28):
            if img[row, col] > 0:
                ax.text(
                    col,
                    row,
                    str(img[row, col]),
                    ha="center",
                    va="center",
                    fontsize=5,
                    color="cyan"
                )

    ax.set_title(f"Pixel values (0-255) of digit {y[index]}")
    plt.tight_layout()
    plt.show()


# ---------------------------------------------------------------------
# Task 4: Normalize pixel values from 0-255 to 0-1
# ---------------------------------------------------------------------
def normalize(x):
    return x.astype("float32") / 255.0


def task4_normalization_ranges(x):
    x_norm = normalize(x)

    print("\nTASK 4: NORMALIZATION")
    print("Before normalization:")
    print("  Data type:", x.dtype)
    print("  Minimum pixel value:", x.min())
    print("  Maximum pixel value:", x.max())

    print("After normalization:")
    print("  Data type:", x_norm.dtype)
    print("  Minimum pixel value:", x_norm.min())
    print("  Maximum pixel value:", x_norm.max())

    return x_norm


# ---------------------------------------------------------------------
# Task 5: Create and inspect a balanced 20% subset
# ---------------------------------------------------------------------
def task5_balanced_subset(x, y, fraction=0.20):
    xb, yb = balanced_subset(x, y, fraction)

    print("\nTASK 5: BALANCED SUBSET")
    print("Original size:", len(x))
    print("New size:", len(xb))
    print("New image shape:", xb.shape)

    counts = np.bincount(yb, minlength=NUM_CLASSES)

    print("Number of images in each digit class:")
    for digit in range(NUM_CLASSES):
        print(f"Digit {digit}: {counts[digit]}")

    return xb, yb


# ---------------------------------------------------------------------
# Task 6: Count MLP trainable parameters
# ---------------------------------------------------------------------
def count_parameters(inputs=784, hidden=128, outputs=10):
    # Weights + biases in the input-to-hidden layer.
    layer1 = inputs * hidden + hidden

    # Weights + biases in the hidden-to-output layer.
    layer2 = hidden * outputs + outputs

    return layer1, layer2, layer1 + layer2


def task6_hidden_units_params():
    print("\nTASK 6: MLP PARAMETER COUNT")
    print("Architecture: 784 input features -> hidden layer -> 10 outputs")
    print("-" * 68)
    print(
        f"{'Hidden units':<15}"
        f"{'Layer 1':<15}"
        f"{'Layer 2':<15}"
        f"{'Total parameters':<20}"
    )
    print("-" * 68)

    for hidden in [64, 128, 256]:
        layer1, layer2, total = count_parameters(hidden=hidden)

        print(
            f"{hidden:<15}"
            f"{layer1:<15,}"
            f"{layer2:<15,}"
            f"{total:<20,}"
        )

    print("-" * 68)


# ---------------------------------------------------------------------
# Main function: Execute the complete workflow
# ---------------------------------------------------------------------
def main():
    # Load MNIST training and testing data.
    x_train, y_train, x_test, y_test = load_mnist()

    print("MNIST dataset loaded successfully!")
    print("Training images shape:", x_train.shape)
    print("Training labels shape:", y_train.shape)
    print("Testing images shape:", x_test.shape)
    print("Testing labels shape:", y_test.shape)

    # Create a random 10% subset for Task 2.
    x_small, y_small = random_subset(
        x_train, y_train, fraction=0.10
    )

    # Execute Tasks 1-6.
    print("\nTASK 1: DISPLAY DIGIT EXAMPLES")
    task1_show_examples(x_train, y_train)

    print("\nTASK 2: COMPARE CLASS FREQUENCIES")
    task2_compare_class_frequency(y_train, y_small)

    print("\nTASK 3: PIXEL-VALUE HEATMAP")
    task3_pixel_heatmap(x_train, y_train, index=0)

    x_train_normalized = task4_normalization_ranges(x_train)

    x_balanced, y_balanced = task5_balanced_subset(
        x_train, y_train, fraction=0.20
    )

    task6_hidden_units_params()

    print("\nProgram completed successfully.")
    print("Note: This program explores MNIST and estimates MLP size.")
    print("It does not define, compile, or train an MLP.")


if __name__ == "__main__":
    main()
