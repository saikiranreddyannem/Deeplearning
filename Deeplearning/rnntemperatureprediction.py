import pandas as pd
import numpy as np
import torch
import torch.nn as nn
import matplotlib.pyplot as plt
from torch.utils.data import TensorDataset, DataLoader


# ============================================================
# 1. CONFIGURATION
# ============================================================

SEQ_LENGTH = 7
HIDDEN_SIZE = 16
EPOCHS = 20
BATCH_SIZE = 32
LEARNING_RATE = 0.001

torch.manual_seed(42)
np.random.seed(42)


# ============================================================
# 2. LOAD DATASET
# ============================================================

def load_dataset():
    """
    Load daily minimum temperatures from the CSV file.
    The CSV must contain a column named 'Temp'.
    """
    df = pd.read_csv("daily-min-temperatures.csv")
    data = df["Temp"].values.astype(np.float32)

    print("Dataset:")
    print(df.head())
    print("\nTotal records:", len(data))

    return data


# ============================================================
# 3. SPLIT DATA CHRONOLOGICALLY
# ============================================================

def split_data(data):
    """
    Use the first 80% of observations for training
    and the final 20% for testing.
    """
    split = int(len(data) * 0.8)

    train_data = data[:split]
    test_data = data[split:]

    return train_data, test_data


# ============================================================
# 4. CREATE SLIDING-WINDOW SEQUENCES
# ============================================================

def create_sequences(data):
    """
    Use the previous 7 days to predict the next day's temperature.
    """
    X, y = [], []

    for i in range(len(data) - SEQ_LENGTH):
        X.append(data[i:i + SEQ_LENGTH])
        y.append(data[i + SEQ_LENGTH])

    return np.array(X, dtype=np.float32), np.array(y, dtype=np.float32)


# ============================================================
# 5. PREPARE TENSORS AND DATALOADER
# ============================================================

def prepare_tensors(train_data, test_data):
    # Create training sequences using training data only.
    X_train, y_train = create_sequences(train_data)

    # Add the final 7 training observations before the test data.
    # This allows the first test prediction to use the 7 days
    # immediately preceding the test period.
    test_input = np.concatenate(
        (train_data[-SEQ_LENGTH:], test_data)
    )

    X_test, y_test = create_sequences(test_input)

    # Convert NumPy arrays into PyTorch tensors.
    # Shape of X: (samples, sequence length, features)
    X_train = torch.tensor(
        X_train, dtype=torch.float32
    ).unsqueeze(-1)

    y_train = torch.tensor(
        y_train, dtype=torch.float32
    ).unsqueeze(-1)

    X_test = torch.tensor(
        X_test, dtype=torch.float32
    ).unsqueeze(-1)

    y_test = torch.tensor(
        y_test, dtype=torch.float32
    ).unsqueeze(-1)

    # Create Dataset and DataLoader.
    train_dataset = TensorDataset(X_train, y_train)

    train_loader = DataLoader(
        train_dataset,
        batch_size=BATCH_SIZE,
        shuffle=False
    )

    return train_loader, X_test, y_test


# ============================================================
# 6. BUILD THE SIMPLE RNN MODEL
# ============================================================

def build_rnn():
    # One recurrent layer with one input feature and 16 hidden units.
    rnn = nn.RNN(
        input_size=1,
        hidden_size=HIDDEN_SIZE,
        batch_first=True
    )

    # Fully connected layer: 16 hidden values -> 1 temperature.
    fc = nn.Linear(HIDDEN_SIZE, 1)

    optimizer = torch.optim.Adam(
        list(rnn.parameters()) + list(fc.parameters()),
        lr=LEARNING_RATE
    )

    criterion = nn.MSELoss()

    return rnn, fc, optimizer, criterion


# ============================================================
# 7. TRAIN THE MODEL
# ============================================================

def train_model(rnn, fc, optimizer, criterion, train_loader):
    for epoch in range(EPOCHS):
        rnn.train()
        fc.train()

        total_loss = 0.0

        for X_batch, y_batch in train_loader:
            optimizer.zero_grad()

            # Forward pass through the RNN.
            output, hidden = rnn(X_batch)

            # Select the output from the final time step.
            last_output = output[:, -1, :]

            # Predict the next day's temperature.
            prediction = fc(last_output)

            # Calculate prediction error.
            loss = criterion(prediction, y_batch)

            # Backpropagation and parameter update.
            loss.backward()
            optimizer.step()

            total_loss += loss.item()

        average_loss = total_loss / len(train_loader)

        print(
            f"Epoch {epoch + 1}/{EPOCHS}, "
            f"Loss: {average_loss:.4f}"
        )


# ============================================================
# 8. EVALUATE MODEL AND VISUALIZE RESULTS
# ============================================================

def evaluate_and_visualize(rnn, fc, X_test, y_test):
    rnn.eval()
    fc.eval()

    with torch.no_grad():
        output, hidden = rnn(X_test)
        last_output = output[:, -1, :]
        predictions = fc(last_output)

    predictions = predictions.numpy().flatten()
    actual = y_test.numpy().flatten()

    # Calculate performance metrics.
    mse = np.mean((actual - predictions) ** 2)
    rmse = np.sqrt(mse)
    mae = np.mean(np.abs(actual - predictions))

    print("\nModel Performance:")
    print(f"MSE  : {mse:.4f}")
    print(f"RMSE : {rmse:.4f} °C")
    print(f"MAE  : {mae:.4f} °C")

    # Display the first 10 actual and predicted values.
    results = pd.DataFrame({
        "Actual Temperature": actual[:10],
        "Predicted Temperature": predictions[:10]
    })

    print("\nSample Predictions:")
    print(results.round(2).to_string(index=False))

    # Plot actual and predicted temperatures.
    plt.figure(figsize=(12, 5))
    plt.plot(actual, label="Actual Temperature")
    plt.plot(predictions, label="Predicted Temperature")
    plt.xlabel("Days")
    plt.ylabel("Minimum Temperature (°C)")
    plt.title("Simple RNN - Temperature Prediction")
    plt.legend()
    plt.tight_layout()
    plt.show()

    return predictions, actual


# ============================================================
# 9. PREDICT THE NEXT DAY'S TEMPERATURE
# ============================================================

def predict_future_temperature(rnn, fc, recent_data):
    """
    Predict one day beyond the dataset using the latest 7
    observed temperatures.
    """
    input_data = torch.tensor(
        recent_data[-SEQ_LENGTH:],
        dtype=torch.float32
    ).unsqueeze(0).unsqueeze(-1)

    rnn.eval()
    fc.eval()

    with torch.no_grad():
        output, hidden = rnn(input_data)
        last_output = output[:, -1, :]
        prediction = fc(last_output)

    predicted_temp = prediction.item()

    print(
        f"\nPredicted temperature for the next day: "
        f"{predicted_temp:.2f} °C"
    )

    return predicted_temp


# ============================================================
# 10. MAIN FUNCTION
# ============================================================

def main():
    # Step 1: Load CSV dataset.
    data = load_dataset()

    # Step 2: Split data into training and testing sets.
    train_data, test_data = split_data(data)

    print("\nTraining records:", len(train_data))
    print("Testing records :", len(test_data))

    # Step 3 and 4: Create sequences and prepare tensors.
    train_loader, X_test, y_test = prepare_tensors(
        train_data, test_data
    )

    # Step 5: Build the RNN model.
    rnn, fc, optimizer, criterion = build_rnn()

    # Step 6: Train the model.
    train_model(
        rnn, fc, optimizer, criterion, train_loader
    )

    # Step 7: Evaluate and visualize model performance.
    evaluate_and_visualize(
        rnn, fc, X_test, y_test
    )

    # Step 8: Predict the next day beyond the dataset.
    predict_future_temperature(
        rnn, fc, data
    )


# ============================================================
# PROGRAM ENTRY POINT
# ============================================================

if __name__ == "__main__":
    main()
