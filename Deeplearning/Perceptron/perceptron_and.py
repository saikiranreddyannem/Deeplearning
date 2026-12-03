
import numpy as np
import matplotlib.pyplot as plt


# ==========================================================
# 1. AND GATE DATASET
# ==========================================================

X = np.array([
    [0, 0],
    [0, 1],
    [1, 0],
    [1, 1]
])

target = np.array([0, 0, 0, 1])


# ==========================================================
# 2. INITIALIZE WEIGHTS, BIAS AND LEARNING RATE
# ==========================================================

weights = np.zeros(2)
bias = 0.0

learning_rate = 0.1
epochs = 20


# ==========================================================
# 3. BINARY STEP ACTIVATION FUNCTION
# ==========================================================

def step_activation(z):

    if z > 0:
        return 1
    else:
        return 0


# ==========================================================
# 4. PERCEPTRON PREDICTION FUNCTION
# ==========================================================

def predict(inputs, weights, bias):

    weighted_sum = np.dot(inputs, weights) + bias

    output = step_activation(weighted_sum)

    return output


# ==========================================================
# 5. TRAIN THE PERCEPTRON
# ==========================================================

print("PERCEPTRON LEARNING - AND GATE")
print("=" * 55)

for epoch in range(epochs):

    total_errors = 0

    for inputs, expected in zip(X, target):

        # Calculate predicted output
        predicted = predict(inputs, weights, bias)

        # Calculate prediction error
        error = expected - predicted

        # Update weights and bias
        weights += learning_rate * error * inputs
        bias += learning_rate * error

        if error != 0:
            total_errors += 1

    print(
        f"Epoch {epoch + 1:2d} | "
        f"Errors: {total_errors} | "
        f"Weights: {weights} | "
        f"Bias: {bias:.2f}"
    )

    # Stop training when all predictions are correct
    if total_errors == 0:
        print("\nTraining converged successfully!")
        break


# ==========================================================
# 6. DISPLAY FINAL WEIGHTS AND BIAS
# ==========================================================

print("\nFINAL MODEL PARAMETERS")
print("-" * 55)

print("Weight 1:", weights[0])
print("Weight 2:", weights[1])
print("Bias:", bias)


# ==========================================================
# 7. DISPLAY TRUTH TABLE AND PREDICTIONS
# ==========================================================

print("\nAND GATE TRUTH TABLE")
print("-" * 55)

print(" A\t B\t Target\t Predicted")

predictions = []

for inputs, expected in zip(X, target):

    predicted = predict(inputs, weights, bias)

    predictions.append(predicted)

    print(
        f" {inputs[0]}\t {inputs[1]}\t "
        f"   {expected}\t    {predicted}"
    )


# ==========================================================
# 8. CALCULATE ACCURACY
# ==========================================================

predictions = np.array(predictions)

accuracy = np.mean(predictions == target) * 100

print("\nMODEL PERFORMANCE")
print("-" * 55)

print(
    "Correct Predictions:",
    np.sum(predictions == target),
    "/",
    len(target)
)

print(f"Accuracy: {accuracy:.2f}%")


# ==========================================================
# 9. VISUALIZE DECISION BOUNDARY
# ==========================================================

plt.figure(figsize=(8, 6))

# Create coordinate grid
x_min, x_max = -0.5, 1.5
y_min, y_max = -0.5, 1.5

xx, yy = np.meshgrid(
    np.linspace(x_min, x_max, 200),
    np.linspace(y_min, y_max, 200)
)

# Calculate predictions for grid points
grid_points = np.c_[xx.ravel(), yy.ravel()]

Z = np.array([
    predict(point, weights, bias)
    for point in grid_points
])

Z = Z.reshape(xx.shape)

# Plot classification regions
plt.contourf(
    xx, yy, Z,
    alpha=0.25,
    levels=[-0.5, 0.5, 1.5],
    cmap="coolwarm"
)

# Plot original input points
plt.scatter(
    X[:, 0],
    X[:, 1],
    c=target,
    cmap="coolwarm",
    edgecolors="black",
    s=150
)

# Draw learned decision boundary
if weights[1] != 0:

    x_values = np.linspace(x_min, x_max, 200)

    y_values = (
        -weights[0] * x_values - bias
    ) / weights[1]

    plt.plot(
        x_values,
        y_values,
        "k--",
        label="Decision Boundary"
    )

elif weights[0] != 0:

    x_boundary = -bias / weights[0]

    plt.axvline(
        x_boundary,
        color="black",
        linestyle="--",
        label="Decision Boundary"
    )

plt.xlim(x_min, x_max)
plt.ylim(y_min, y_max)

plt.xlabel("Input A")
plt.ylabel("Input B")

plt.title("Single-Layer Perceptron - AND Gate")

plt.xticks([0, 1])
plt.yticks([0, 1])

plt.grid(True)
plt.legend()

plt.tight_layout()
plt.show()
