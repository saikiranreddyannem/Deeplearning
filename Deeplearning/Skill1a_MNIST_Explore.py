# Skill1a_MNIST_Explore.py
# MNIST Dataset Exploration: Load, Inspect, Visualize, Interpret

import numpy as np
import matplotlib.pyplot as plt
from torchvision import datasets


# 1. Load the MNIST dataset
def load_data(root="./data"):
    train_set = datasets.MNIST(
        root=root,
        train=True,
        download=True
    )

    test_set = datasets.MNIST(
        root=root,
        train=False,
        download=True
    )

    x_train = train_set.data.numpy()
    y_train = train_set.targets.numpy()

    x_test = test_set.data.numpy()
    y_test = test_set.targets.numpy()

    return (x_train, y_train), (x_test, y_test)


# 2. Display dataset information
def show_dataset_info(x_train, y_train, x_test, y_test):
    print("\n========== MNIST DATASET INFORMATION ==========")

    print(f"Train images : {x_train.shape}")
    print(f"Train labels : {y_train.shape}")
    print(f"Test images  : {x_test.shape}")
    print(f"Test labels  : {y_test.shape}")

    print(f"Total images : {len(x_train) + len(x_test)}")
    print(f"Image size   : {x_train.shape[1]} x {x_train.shape[2]}")
    print(f"Pixel range  : {x_train.min()} to {x_train.max()}")
    print(f"Labels       : {np.unique(y_train)}")


# 3. Display sample handwritten digits
def plot_samples(images, labels, n_rows=2, n_cols=5):
    plt.figure(figsize=(n_cols * 2, n_rows * 2.3))

    for i in range(n_rows * n_cols):
        plt.subplot(n_rows, n_cols, i + 1)
        plt.imshow(images[i], cmap="gray")
        plt.title(f"Label: {labels[i]}")
        plt.axis("off")

    plt.suptitle("Sample Handwritten Digits")
    plt.tight_layout()
    plt.show()


# 4. Compare digit-wise class counts
def plot_class_counts(y_train, y_test):
    train_digits, train_counts = np.unique(
        y_train, return_counts=True
    )
    test_digits, test_counts = np.unique(
        y_test, return_counts=True
    )

    fig, axes = plt.subplots(1, 2, figsize=(12, 5))

    # Training data class counts
    axes[0].bar(train_digits, train_counts, color="skyblue")
    axes[0].set_title("Training Data Class Counts")
    axes[0].set_xlabel("Digit")
    axes[0].set_ylabel("Count")
    axes[0].set_xticks(train_digits)

    for digit, count in zip(train_digits, train_counts):
        axes[0].text(
            digit, count, str(count),
            ha="center", va="bottom"
        )

    # Testing data class counts
    axes[1].bar(test_digits, test_counts, color="orange")
    axes[1].set_title("Testing Data Class Counts")
    axes[1].set_xlabel("Digit")
    axes[1].set_ylabel("Count")
    axes[1].set_xticks(test_digits)

    for digit, count in zip(test_digits, test_counts):
        axes[1].text(
            digit, count, str(count),
            ha="center", va="bottom"
        )

    plt.tight_layout()
    plt.show()


# 5. Display one image as a 28 x 28 numerical matrix
def print_image_matrix(image, label):
    print(f"\n========== PIXEL MATRIX (Label: {label}) ==========")

    np.set_printoptions(linewidth=250)
    print(image)


# 6. Visualize pixel intensities using a heatmap
def plot_pixel_heatmap(image, label):
    fig, axes = plt.subplots(1, 2, figsize=(10, 4))

    # Original grayscale image
    axes[0].imshow(image, cmap="gray")
    axes[0].set_title(f"Original Image: {label}")
    axes[0].axis("off")

    # Pixel intensity heatmap
    heat = axes[1].imshow(image, cmap="hot")
    axes[1].set_title("Pixel Heatmap (0-255)")
    axes[1].axis("off")

    fig.colorbar(heat, ax=axes[1])
    plt.tight_layout()
    plt.show()


# 7. Main function: executes all operations in order
def main():
    # Load dataset
    (x_train, y_train), (x_test, y_test) = load_data()

    # Display dataset details
    show_dataset_info(x_train, y_train, x_test, y_test)

    # Display sample digits
    plot_samples(x_train, y_train)

    # Compare class distributions
    plot_class_counts(y_train, y_test)

    # Select one image for matrix and heatmap
    idx = 0
    image = x_train[idx]
    label = y_train[idx]

    print_image_matrix(image, label)
    plot_pixel_heatmap(image, label)


# Execute main only when this file is run directly
if __name__ == "__main__":
    main()
