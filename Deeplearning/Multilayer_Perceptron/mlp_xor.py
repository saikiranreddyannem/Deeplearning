
import numpy as np
import matplotlib.pyplot as plt

# ==========================================
# 1. XOR GATE DATASET
# ==========================================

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
    [0]
], dtype=float)


# ==========================================
# 2. NETWORK INITIALIZATION
# Architecture: 2 -> 3 -> 1
# ==========================================

np.random.seed(42)

# Input layer to hidden layer
W1 = np.random.randn(2, 3) * 0.5
b1 = np.zeros((1, 3))

# Hidden layer to output layer
W2 = np.random.randn(3, 1) * 0.5
b2 = np.zeros((1, 1))

learning_rate = 1.0
max_epochs = 20000

m = X.shape[0]


# ==========================================
# 3. SIGMOID ACTIVATION FUNCTION
# ==========================================

def sigmoid(z):
    z = np.clip(z, -500, 500)
    return 1 / (1 + np.exp(-z))


# ==========================================
# 4. BINARY CROSS-ENTROPY LOSS
# ==========================================

def calculate_loss(y_true, y_pred):

    epsilon = 1e-12

    y_pred = np.clip(
        y_pred,
        epsilon,
        1 - epsilon
    )

    loss = -np.mean(
        y_true * np.log(y_pred)
        + (1 - y_true) * np.log(1 - y_pred)
    )

    return loss


# ==========================================
# 5. FORWARD PROPAGATION
# ==========================================

def forward_propagation(X):

    # Hidden layer
    Z1 = np.dot(X, W1) + b1
    A1 = sigmoid(Z1)

    # Output layer
    Z2 = np.dot(A1, W2) + b2
    A2 = sigmoid(Z2)

    return Z1, A1, Z2, A2


# ==========================================
# 6. TRAINING USING BACKPROPAGATION
# ==========================================

for epoch in range(1, max_epochs + 1):

    # Forward propagation
    Z1, A1, Z2, A2 = forward_propagation(X)

    # Calculate loss
    loss = calculate_loss(Y, A2)

    # Backpropagation: output layer
    dZ2 = A2 - Y

    dW2 = np.dot(A1.T, dZ2) / m
    db2 = np.sum(dZ2, axis=0, keepdims=True) / m

    # Backpropagation: hidden layer
    dZ1 = np.dot(dZ2, W2.T) * A1 * (1 - A1)

    dW1 = np.dot(X.T, dZ1) / m
    db1 = np.sum(dZ1, axis=0, keepdims=True) / m

    # Update weights and biases
    W2 -= learning_rate * dW2
    b2 -= learning_rate * db2

    W1 -= learning_rate * dW1
    b1 -= learning_rate * db1

    # Display training progress
    if epoch % 500 == 0:
        print(
            f"Epoch {epoch}, Loss: {loss:.6f}"
        )

    # Stop when loss becomes sufficiently small
    if loss < 0.001:
        print(
            f"\nTraining completed at epoch {epoch}"
        )
        break


# ==========================================
# 7. FINAL PREDICTIONS
# ==========================================

_, _, _, predicted_probabilities = forward_propagation(X)

predictions = (predicted_probabilities >= 0.5).astype(int)

accuracy = np.mean(predictions == Y) * 100


# ==========================================
# 8. DISPLAY RESULTS
# ==========================================

print("\nXOR GATE - MLP RESULTS")
print("--------------------------------")

print("Input\tExpected\tPredicted")

for i in range(len(X)):
    print(
        f"{X[i].astype(int)}\t"
        f"{int(Y[i][0])}\t\t"
        f"{predictions[i][0]}"
    )

print("\nPredicted Probabilities:")
print(predicted_probabilities)

print("\nFinal Accuracy:", accuracy, "%")

print("\nFinal Weights and Biases:")
print("W1:\n", W1)
print("b1:\n", b1)
print("W2:\n", W2)
print("b2:\n", b2)


# ==========================================
# 9. DECISION BOUNDARY VISUALIZATION
# ==========================================

x1_min, x1_max = -0.5, 1.5
x2_min, x2_max = -0.5, 1.5

xx1, xx2 = np.meshgrid(
    np.linspace(x1_min, x1_max, 200),
    np.linspace(x2_min, x2_max, 200)
)

grid = np.c_[xx1.ravel(), xx2.ravel()]

_, _, _, grid_probabilities = forward_propagation(grid)

Z = grid_probabilities.reshape(xx1.shape)

plt.figure(figsize=(7, 5))

plt.contourf(
    xx1,
    xx2,
    Z,
    levels=[0, 0.5, 1],
    alpha=0.3
)

plt.contour(
    xx1,
    xx2,
    Z,
    levels=[0.5],
    colors="black"
)

plt.scatter(
    X[:, 0],
    X[:, 1],
    c=Y.ravel(),
    edgecolors="black",
    s=120
)

plt.xlabel("Input X1")
plt.ylabel("Input X2")
plt.title("MLP XOR Gate - Decision Boundary")

plt.xticks([0, 1])
plt.yticks([0, 1])
plt.grid(True)

plt.show()
