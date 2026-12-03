
import pandas as pd
import numpy as np
import torch
import torch.nn as nn
import matplotlib.pyplot as plt

from torch.utils.data import TensorDataset, DataLoader
from pathlib import Path


# ==========================================================
# 1. HYPERPARAMETERS
# ==========================================================

SEQ_LENGTH = 7
HIDDEN_SIZE = 16
EPOCHS = 20
BATCH_SIZE = 32
LEARNING_RATE = 0.001

torch.manual_seed(42)
np.random.seed(42)


# ==========================================================
# 2. LOAD DATASET
# ==========================================================

def load_dataset():

    csv_path = (
        Path(__file__).resolve().parent
        / "daily-min-temperatures.csv"
    )

    if not csv_path.exists():
        raise FileNotFoundError(
            f"Dataset not found: {csv_path}\n"
            "Place daily-min-temperatures.csv "
            "beside this Python file."
        )

    df = pd.read_csv(csv_path)

    if "Temp" not in df.columns:
        raise ValueError(
            f"CSV must contain a 'Temp' column. "
            f"Found: {list(df.columns)}"
        )

    data = df["Temp"].values.astype(np.float32)

    print("Dataset:")
    print(df.head())

    print("\nTotal records:", len(data))

    return data


# ==========================================================
# 3. SPLIT DATASET INTO TRAINING AND TESTING DATA
# ==========================================================

def split_data(data):

    split = int(len(data) * 0.8)

    train_data = data[:split]
    test_data = data[split:]

    return train_data, test_data


# ==========================================================
# 4. CREATE SEQUENCES
# ==========================================================

def create_sequences(data):

    X = []
    y = []

    for i in range(len(data) - SEQ_LENGTH):

        X.append(data[i:i + SEQ_LENGTH])

        y.append(data[i + SEQ_LENGTH])

    return (
        np.array(X, dtype=np.float32),
        np.array(y, dtype=np.float32)
    )


# ==========================================================
# 5. PREPARE DATA FOR GRU MODEL
# ==========================================================

def prepare_tensors(train_data, test_data):

    X_train, y_train = create_sequences(train_data)

    test_input = np.concatenate(
        (train_data[-SEQ_LENGTH:], test_data)
    )

    X_test, y_test = create_sequences(test_input)

    # Convert NumPy arrays into PyTorch tensors

    X_train = torch.tensor(
        X_train,
        dtype=torch.float32
    ).unsqueeze(-1)

    y_train = torch.tensor(
        y_train,
        dtype=torch.float32
    ).unsqueeze(-1)

    X_test = torch.tensor(
        X_test,
        dtype=torch.float32
    ).unsqueeze(-1)

    y_test = torch.tensor(
        y_test,
        dtype=torch.float32
    ).unsqueeze(-1)

    # Create training dataset and batches

    train_dataset = TensorDataset(
        X_train,
        y_train
    )

    train_loader = DataLoader(
        train_dataset,
        batch_size=BATCH_SIZE,
        shuffle=False
    )

    return train_loader, X_test, y_test


# ==========================================================
# 6. BUILD GRU MODEL
# ==========================================================

def build_gru():

    # GRU layer

    gru = nn.GRU(
        input_size=1,
        hidden_size=HIDDEN_SIZE,
        num_layers=1,
        batch_first=True
    )

    # Fully connected output layer

    fc = nn.Linear(
        HIDDEN_SIZE,
        1
    )

    # Adam optimizer

    optimizer = torch.optim.Adam(
        list(gru.parameters()) + list(fc.parameters()),
        lr=LEARNING_RATE
    )

    # Mean Squared Error loss

    criterion = nn.MSELoss()

    return gru, fc, optimizer, criterion


# ==========================================================
# 7. TRAIN GRU MODEL
# ==========================================================

def train_model(
    gru,
    fc,
    optimizer,
    criterion,
    train_loader
):

    for epoch in range(EPOCHS):

        gru.train()
        fc.train()

        total_loss = 0.0

        for X_batch, y_batch in train_loader:

            # Clear previous gradients

            optimizer.zero_grad()

            # Forward propagation through GRU

            output, h_n = gru(X_batch)

            # Select the final time-step output

            last_output = output[:, -1, :]

            # Generate temperature prediction

            prediction = fc(last_output)

            # Calculate loss

            loss = criterion(
                prediction,
                y_batch
            )

            # Backpropagation

            loss.backward()

            # Update model parameters

            optimizer.step()

            total_loss += loss.item()

        average_loss = total_loss / len(train_loader)

        print(
            f"Epoch {epoch + 1}/{EPOCHS}, "
            f"Loss: {average_loss:.4f}"
        )


# ==========================================================
# 8. EVALUATE AND VISUALIZE GRU MODEL
# ==========================================================

def evaluate_and_visualize(
    gru,
    fc,
    X_test,
    y_test
):

    gru.eval()
    fc.eval()

    with torch.no_grad():

        output, h_n = gru(X_test)

        last_output = output[:, -1, :]

        predictions = fc(last_output)

    # Convert tensors into NumPy arrays

    predictions = predictions.numpy().flatten()

    actual = y_test.numpy().flatten()

    # Calculate evaluation metrics

    mse = np.mean(
        (actual - predictions) ** 2
    )

    rmse = np.sqrt(mse)

    mae = np.mean(
        np.abs(actual - predictions)
    )

    print("\nGRU Model Performance:")

    print(f"MSE  : {mse:.4f}")

    print(f"RMSE : {rmse:.4f} °C")

    print(f"MAE  : {mae:.4f} °C")

    # Display sample predictions

    results = pd.DataFrame({

        "Actual Temperature": actual[:10],

        "Predicted Temperature": predictions[:10]

    })

    print("\nSample Predictions:")

    print(results.round(2).to_string(index=False))

    # Plot actual vs predicted temperatures

    plt.figure(figsize=(12, 5))

    plt.plot(
        actual,
        label="Actual Temperature"
    )

    plt.plot(
        predictions,
        label="Predicted Temperature"
    )

    plt.xlabel("Days")

    plt.ylabel("Minimum Temperature (°C)")

    plt.title("GRU - Temperature Prediction")

    plt.legend()

    plt.tight_layout()

    plt.show()

    return predictions, actual


# ==========================================================
# 9. PREDICT NEXT DAY TEMPERATURE
# ==========================================================

def predict_future_temperature(
    gru,
    fc,
    recent_data
):

    # Select the latest 7 temperature values

    input_data = torch.tensor(
        recent_data[-SEQ_LENGTH:],
        dtype=torch.float32
    ).unsqueeze(0).unsqueeze(-1)

    gru.eval()
    fc.eval()

    with torch.no_grad():

        output, h_n = gru(input_data)

        last_output = output[:, -1, :]

        prediction = fc(last_output)

    predicted_temp = prediction.item()

    print(
        "\nPredicted temperature for the next day: "
        f"{predicted_temp:.2f} °C"
    )

    return predicted_temp


# ==========================================================
# 10. MAIN FUNCTION
# ==========================================================

def main():

    # Load dataset

    data = load_dataset()

    # Split dataset

    train_data, test_data = split_data(data)

    print("\nTraining records:", len(train_data))

    print("Testing records :", len(test_data))

    # Prepare training and testing tensors

    train_loader, X_test, y_test = prepare_tensors(
        train_data,
        test_data
    )

    print("\nTraining batches:", len(train_loader))

    print("X_test shape:", tuple(X_test.shape))

    print("y_test shape:", tuple(y_test.shape))

    # Build GRU model

    gru, fc, optimizer, criterion = build_gru()

    print("\nGRU Model Architecture:")

    print(gru)

    print(fc)

    # Train model

    print("\nStarting GRU Training...\n")

    train_model(
        gru,
        fc,
        optimizer,
        criterion,
        train_loader
    )

    # Evaluate model

    evaluate_and_visualize(
        gru,
        fc,
        X_test,
        y_test
    )

    # Predict next-day temperature

    predict_future_temperature(
        gru,
        fc,
        data
    )


# ==========================================================
# 11. PROGRAM EXECUTION
# ==========================================================

if __name__ == "__main__":

    main()
