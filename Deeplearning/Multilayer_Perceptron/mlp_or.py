
import numpy as np
import matplotlib.pyplot as plt


# ==========================================================
# 1. OR GATE DATASET
# ==========================================================

X = np.array([
    [0, 0],
    [0, 1],
    [1, 0],
    [1, 1]
], dtype=float)

Y = np.array([
    [0],
    [1],
    [1],
    [1]
], dtype=float)


# ==========================================================
# 2. NETWORK CONFIGURATION
# ==========================================================

input_neurons = 2
hidden_neurons = 2
output_neurons = 1

learning_rate = 1.0
max_epochs = 20000

np.random.seed(42)


# ==========================================================
# 3. INITIALIZE WEIGHTS AND BIASES
# ==========================================================

W1 = np.random.normal(
    0, 0.5, (input_neurons, hidden_neurons)
)

b1 = np.zeros((1, hidden_neurons))

W2 = np.random.normal(
    0, 0.5, (hidden_neurons, output_neurons)
)

b2 = np.zeros((1, output_neurons))


# ==========================================================
# 4. SIGMOID ACTIVATION FUNCTION
# ==========================================================

def sigmoid(z):

    z = np.clip(z, -500, 500)

    return 1 / (1 + np.exp(-z))


# ==========================================================
# 5. BINARY CROSS-ENTROPY LOSS
# ==========================================================

def binary_cross_entropy(target, predicted):

    epsilon = 1e-12

    predicted = np.clip(
        predicted,
        epsilon,
        1 - epsilon
    )

    loss = -np.mean(
        target * np.log(predicted)
        +
        (1 - target) * np.log(1 - predicted)
    )

    return loss


# ==========================================================
# 6. FORWARD PROPAGATION
# ==========================================================

def forward_propagation(X):

    # Input layer to hidden layer
    Z1 = np.dot(X, W1) + b1

    A1 = sigmoid(Z1)

    # Hidden layer to output layer
    Z2 = np.dot(A1, W2) + b2

    A2 = sigmoid(Z2)

    return Z1, A1, Z2, A2


# ==========================================================
# 7. TRAIN THE MULTILAYER PERCEPTRON
# ==========================================================

print("MULTILAYER PERCEPTRON - OR GATE")
print("=" * 60)

m = X.shape[0]

for epoch in range(1, max_epochs + 1):

    # -------------------------------
    # FORWARD PROPAGATION
    # -------------------------------

    Z1, A1, Z2, A2 = forward_propagation(X)

    # Calculate loss
    loss = binary_cross_entropy(Y, A2)

    # -------------------------------
    # BACKPROPAGATION
    # -------------------------------

    # Output layer gradients
    dZ2 = A2 - Y

    dW2 = np.dot(A1.T, dZ2) / m

    db2 = np.sum(
        dZ2, axis=0, keepdims=True
    ) / m

    # Hidden layer gradients
    dZ1 = np.dot(dZ2, W2.T) * A1 * (1 - A1)

    dW1 = np.dot(X.T, dZ1) / m

    db1 = np.sum(
        dZ1, axis=0, keepdims=True
    ) / m

    # -------------------------------
    # UPDATE WEIGHTS AND BIASES
    # -------------------------------

    W2 -= learning_rate * dW2
    b2 -= learning_rate * db2

    W1 -= learning_rate * dW1
    b1 -= learning_rate * db1

    # Display training progress
    if epoch % 500 == 0:
        print(
            f"Epoch {epoch:5d} | "
            f"Loss: {loss:.6f}"
        )

    # Stop when the loss becomes sufficiently small
    if loss < 0.001:

        print(
            f"\nTraining converged at epoch {epoch}!"
        )

        print(f"Final training loss: {loss:.6f}")

        break


# ==========================================================
# 8. DISPLAY FINAL WEIGHTS AND BIASES
# ==========================================================

print("\nFINAL NETWORK PARAMETERS")
print("-" * 60)

print("\nInput-to-Hidden Weights (W1):")
print(W1)

print("\nHidden Layer Bias (b1):")
print(b1)

print("\nHidden-to-Output Weights (W2):")
print(W2)

print("\nOutput Layer Bias (b2):")
print(b2)


# ==========================================================
# 9. PREDICTIONS AND TRUTH TABLE
# ==========================================================

_, _, _, probabilities = forward_propagation(X)

predictions = (probabilities >= 0.5).astype(int)

print("\nOR GATE TRUTH TABLE")
print("-" * 60)

print(" A\t B\t Target\t Predicted\t Probability")

for i in range(len(X)):

    print(
        f" {int(X[i, 0])}\t"
        f" {int(X[i, 1])}\t"
        f"   {int(Y[i, 0])}\t"
        f"    {predictions[i, 0]}\t\t"
        f"{probabilities[i, 0]:.6f}"
    )


# ==========================================================
# 10. CALCULATE ACCURACY
# ==========================================================

accuracy = np.mean(predictions == Y) * 100

print("\nMODEL PERFORMANCE")
print("-" * 60)

print(
    "Correct Predictions:",
    np.sum(predictions == Y),
    "/",
    len(Y)
)

print(f"Accuracy: {accuracy:.2f}%")


# ==========================================================
# 11. DECISION BOUNDARY VISUALIZATION
# ==========================================================

plt.figure(figsize=(8, 6))

x_min, x_max = -0.5, 1.5
y_min, y_max = -0.5, 1.5

xx, yy = np.meshgrid(
    np.linspace(x_min, x_max, 200),
    np.linspace(y_min, y_max, 200)
)

grid_points = np.c_[
    xx.ravel(),
    yy.ravel()
]

# Predict outputs for all grid points
_, _, _, grid_probabilities = forward_propagation(
    grid_points
)

Z = (grid_probabilities >= 0.5).astype(int)

Z = Z.reshape(xx.shape)

# Plot classification regions
plt.contourf(
    xx, yy, Z,
    alpha=0.25,
    levels=[-0.5, 0.5, 1.5],
    cmap="coolwarm"
)

# Plot actual OR gate points
plt.scatter(
    X[:, 0],
    X[:, 1],
    c=Y.flatten(),
    cmap="coolwarm",
    edgecolors="black",
    s=150
)

# Plot probability decision boundary
plt.contour(
    xx, yy,
    grid_probabilities.reshape(xx.shape),
    levels=[0.5],
    colors="black",
    linestyles="dashed"
)

plt.xlabel("Input A")
plt.ylabel("Input B")

plt.title("Multilayer Perceptron - OR Gate")

plt.xticks([0, 1])
plt.yticks([0, 1])

plt.grid(True)

plt.tight_layout()
plt.show()
