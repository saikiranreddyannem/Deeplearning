
import csv
import json
import time
import random

from pathlib import Path
from datetime import datetime, timedelta

import numpy as np

import matplotlib
matplotlib.use("Agg")

import matplotlib.pyplot as plt
import matplotlib.dates as mdates

import torch
import torch.nn as nn

from torch.utils.data import TensorDataset, DataLoader


# ==========================================================
# 1. PROJECT PATH CONFIGURATION
# ==========================================================

BASE_DIR = Path(__file__).resolve().parent

DATASET_PATH = BASE_DIR / "daily-min-temperature.csv"

MODEL_DIR = BASE_DIR / "models"

RESULT_DIR = BASE_DIR / "results" / "rnn"

COMMON_IMAGE_DIR = (
    BASE_DIR.parent
    / "DeepLearning_Web"
    / "static"
    / "images"
    / "sequence"
)

IMAGE_DIR = COMMON_IMAGE_DIR / "rnn"

MODEL_DIR.mkdir(parents=True, exist_ok=True)
RESULT_DIR.mkdir(parents=True, exist_ok=True)
IMAGE_DIR.mkdir(parents=True, exist_ok=True)


# ==========================================================
# 2. MODEL CONFIGURATION
# ==========================================================

MODEL_NAME = "RNN"

INPUT_SIZE = 1
SEQUENCE_LENGTH = 30
FORECAST_HORIZON = 7

HIDDEN_SIZE = 32
NUM_LAYERS = 1

BATCH_SIZE = 32
EPOCHS = 50
LEARNING_RATE = 0.001

TRAIN_RATIO = 0.80

SEED = 42

DEVICE = torch.device("cpu")

random.seed(SEED)
np.random.seed(SEED)
torch.manual_seed(SEED)

torch.set_num_threads(2)


# ==========================================================
# 3. DATE PARSING
# ==========================================================

def parse_date(date_string):

    date_string = date_string.strip()

    supported_formats = [
        "%d-%m-%Y",
        "%Y-%m-%d"
    ]

    for date_format in supported_formats:

        try:

            return datetime.strptime(
                date_string,
                date_format
            )

        except ValueError:

            continue

    raise ValueError(
        f"Unsupported date format: {date_string}"
    )


# ==========================================================
# 4. LOAD DATASET WITHOUT PANDAS
# ==========================================================

def load_dataset():

    if not DATASET_PATH.is_file():

        raise FileNotFoundError(
            f"Dataset not found: {DATASET_PATH}"
        )

    records = []

    with open(
        DATASET_PATH,
        mode="r",
        encoding="utf-8-sig",
        newline=""
    ) as file:

        reader = csv.DictReader(file)

        if not reader.fieldnames:

            raise ValueError(
                "CSV file does not contain column headers."
            )

        columns = {
            name.strip().lower(): name
            for name in reader.fieldnames
        }

        date_column = columns.get("date")

        temperature_column = (
            columns.get("temp")
            or columns.get("temperature")
            or columns.get("daily minimum temperatures")
        )

        if date_column is None:

            raise ValueError(
                "Date column not found in dataset."
            )

        if temperature_column is None:

            raise ValueError(
                "Temperature column not found in dataset."
            )

        for row_number, row in enumerate(
            reader,
            start=2
        ):

            try:

                date = parse_date(
                    row[date_column]
                )

                temperature = float(
                    row[temperature_column].strip()
                )

                if not np.isfinite(temperature):

                    raise ValueError(
                        "Non-finite temperature value."
                    )

                records.append(
                    (date, temperature)
                )

            except (
                ValueError,
                TypeError,
                AttributeError
            ) as error:

                raise ValueError(
                    f"Invalid data at CSV row "
                    f"{row_number}: {row}"
                ) from error

    if not records:

        raise ValueError(
            "Dataset contains no temperature records."
        )

    # Ensure chronological ordering.

    records.sort(
        key=lambda record: record[0]
    )

    dates = [
        record[0]
        for record in records
    ]

    temperatures = np.array(
        [
            record[1]
            for record in records
        ],
        dtype=np.float32
    )

    # Check duplicate dates.

    duplicate_count = (
        len(dates) - len(set(dates))
    )

    if duplicate_count > 0:

        raise ValueError(
            f"Dataset contains "
            f"{duplicate_count} duplicate dates."
        )

    # Identify missing calendar dates.

    missing_dates = []

    for index in range(1, len(dates)):

        previous_date = dates[index - 1]

        current_date = dates[index]

        difference = (
            current_date - previous_date
        ).days

        if difference > 1:

            for day in range(1, difference):

                missing_date = (
                    previous_date
                    + timedelta(days=day)
                )

                missing_dates.append(
                    missing_date.strftime("%Y-%m-%d")
                )

    return dates, temperatures, missing_dates


# ==========================================================
# 5. NORMALIZATION FUNCTIONS
# ==========================================================

def normalize(values, minimum, maximum):

    return (
        (values - minimum)
        / (maximum - minimum)
    )


def denormalize(values, minimum, maximum):

    return (
        values * (maximum - minimum)
        + minimum
    )


# ==========================================================
# 6. CREATE TRAINING AND TESTING SEQUENCES
# ==========================================================

def create_sequences(
    values,
    dates,
    split_index
):

    X_train = []
    y_train = []

    X_test = []
    y_test = []

    test_indices = []

    total_window = (
        SEQUENCE_LENGTH
        + FORECAST_HORIZON
    )

    excluded_gap_windows = 0

    excluded_boundary_windows = 0

    for start in range(
        len(values) - total_window + 1
    ):

        input_end = (
            start + SEQUENCE_LENGTH
        )

        target_end = (
            input_end + FORECAST_HORIZON
        )

        # Verify that the complete window
        # contains consecutive calendar days.

        date_difference = (
            dates[target_end - 1]
            - dates[start]
        ).days

        if date_difference != total_window - 1:

            excluded_gap_windows += 1

            continue

        input_sequence = values[
            start:input_end
        ]

        target_sequence = values[
            input_end:target_end
        ]

        # All training targets must belong
        # to the training period.

        if target_end <= split_index:

            X_train.append(
                input_sequence
            )

            y_train.append(
                target_sequence
            )

        # All testing targets must belong
        # to the testing period.

        elif input_end >= split_index:

            X_test.append(
                input_sequence
            )

            y_test.append(
                target_sequence
            )

            test_indices.append(
                input_end
            )

        else:

            excluded_boundary_windows += 1

    if not X_train or not X_test:

        raise ValueError(
            "Insufficient valid training "
            "or testing sequences."
        )

    X_train = np.array(
        X_train,
        dtype=np.float32
    ).reshape(
        -1,
        SEQUENCE_LENGTH,
        INPUT_SIZE
    )

    y_train = np.array(
        y_train,
        dtype=np.float32
    )

    X_test = np.array(
        X_test,
        dtype=np.float32
    ).reshape(
        -1,
        SEQUENCE_LENGTH,
        INPUT_SIZE
    )

    y_test = np.array(
        y_test,
        dtype=np.float32
    )

    return (
        X_train,
        y_train,
        X_test,
        y_test,
        test_indices,
        excluded_gap_windows,
        excluded_boundary_windows
    )


# ==========================================================
# 7. RNN MODEL ARCHITECTURE
# ==========================================================

class TemperatureRNN(nn.Module):

    def __init__(
        self,
        input_size=INPUT_SIZE,
        hidden_size=HIDDEN_SIZE,
        num_layers=NUM_LAYERS,
        output_size=FORECAST_HORIZON
    ):

        super().__init__()

        self.rnn = nn.RNN(

            input_size=input_size,

            hidden_size=hidden_size,

            num_layers=num_layers,

            nonlinearity="tanh",

            batch_first=True
        )

        self.fc = nn.Linear(

            hidden_size,

            output_size
        )

    def forward(self, x):

        output, hidden = self.rnn(x)

        last_output = output[:, -1, :]

        predictions = self.fc(
            last_output
        )

        return predictions


# ==========================================================
# 8. MODEL TRAINING
# ==========================================================

def train_model(model, train_loader):

    criterion = nn.MSELoss()

    optimizer = torch.optim.Adam(

        model.parameters(),

        lr=LEARNING_RATE
    )

    training_losses = []

    start_time = time.perf_counter()

    print("\n" + "=" * 65)

    print("RNN MODEL TRAINING")

    print("=" * 65)

    for epoch in range(1, EPOCHS + 1):

        model.train()

        total_loss = 0.0

        total_samples = 0

        epoch_start = time.perf_counter()

        for inputs, targets in train_loader:

            inputs = inputs.to(DEVICE)

            targets = targets.to(DEVICE)

            # Reset gradients.

            optimizer.zero_grad()

            # Forward propagation.

            predictions = model(inputs)

            # Calculate loss.

            loss = criterion(
                predictions,
                targets
            )

            # Backpropagation through time.

            loss.backward()

            # Gradient clipping.

            nn.utils.clip_grad_norm_(

                model.parameters(),

                max_norm=1.0
            )

            # Update model parameters.

            optimizer.step()

            total_loss += (
                loss.item()
                * inputs.size(0)
            )

            total_samples += (
                inputs.size(0)
            )

        average_loss = (
            total_loss / total_samples
        )

        training_losses.append(
            float(average_loss)
        )

        epoch_time = (
            time.perf_counter()
            - epoch_start
        )

        print(

            f"Epoch [{epoch:02d}/{EPOCHS}] | "

            f"Loss: {average_loss:.6f} | "

            f"Time: {epoch_time:.2f}s"
        )

    training_time = (
        time.perf_counter()
        - start_time
    )

    return training_losses, training_time


# ==========================================================
# 9. MODEL PREDICTION
# ==========================================================

def predict(model, inputs):

    model.eval()

    inputs = torch.as_tensor(

        inputs,

        dtype=torch.float32,

        device=DEVICE
    )

    with torch.no_grad():

        predictions = model(inputs)

    return predictions.cpu().numpy()


# ==========================================================
# 10. EVALUATION METRICS
# ==========================================================

def calculate_metrics(actual, predicted):

    actual = np.asarray(
        actual,
        dtype=np.float64
    )

    predicted = np.asarray(
        predicted,
        dtype=np.float64
    )

    errors = actual - predicted

    # Mean Absolute Error.

    mae = np.mean(
        np.abs(errors)
    )

    # Mean Squared Error.

    mse = np.mean(
        errors ** 2
    )

    # Root Mean Squared Error.

    rmse = np.sqrt(mse)

    # Coefficient of Determination.

    ss_residual = np.sum(
        errors ** 2
    )

    ss_total = np.sum(
        (actual - np.mean(actual)) ** 2
    )

    if ss_total != 0:

        r2 = 1 - (
            ss_residual / ss_total
        )

    else:

        r2 = None

    return {

        "mae": float(mae),

        "mse": float(mse),

        "rmse": float(rmse),

        "r2": (
            float(r2)
            if r2 is not None
            else None
        )
    }


# ==========================================================
# 11. PERSISTENCE BASELINE
# ==========================================================

def calculate_baseline(
    X_test,
    actual_temperatures,
    minimum,
    maximum
):

    # Predict the most recent observed
    # temperature for all seven future days.

    last_observations = X_test[
        :, -1, 0
    ]

    baseline_normalized = np.repeat(

        last_observations[:, np.newaxis],

        FORECAST_HORIZON,

        axis=1
    )

    baseline_predictions = denormalize(

        baseline_normalized,

        minimum,

        maximum
    )

    baseline_metrics = calculate_metrics(

        actual_temperatures,

        baseline_predictions
    )

    return baseline_metrics


# ==========================================================
# 12. GRAPH CONFIGURATION
# ==========================================================

plt.rcParams.update({

    "figure.facecolor": "white",

    "axes.facecolor": "white",

    "axes.titlesize": 14,

    "axes.labelsize": 11,

    "xtick.labelsize": 10,

    "ytick.labelsize": 10,

    "legend.fontsize": 10,

    "axes.spines.top": False,

    "axes.spines.right": False
})


def save_graph(filename):

    plt.tight_layout()

    plt.savefig(

        IMAGE_DIR / filename,

        dpi=150,

        bbox_inches="tight",

        facecolor="white"
    )

    plt.close()


# ==========================================================
# 13. HISTORICAL TEMPERATURE GRAPH
# ==========================================================

def plot_historical_temperature(
    dates,
    temperatures
):

    plt.figure(
        figsize=(14, 5)
    )

    plt.plot(

        dates,

        temperatures,

        color="#2563eb",

        linewidth=0.8,

        label="Historical Temperature"
    )

    plt.title(
        "Daily Minimum Temperature Dataset"
    )

    plt.xlabel("Date")

    plt.ylabel("Temperature (°C)")

    plt.gca().xaxis.set_major_locator(
        mdates.YearLocator()
    )

    plt.gca().xaxis.set_major_formatter(
        mdates.DateFormatter("%Y")
    )

    plt.grid(alpha=0.25)

    plt.legend()

    plt.tight_layout()

    plt.savefig(

        COMMON_IMAGE_DIR
        / "historical_temperature.png",

        dpi=150,

        bbox_inches="tight",

        facecolor="white"
    )

    plt.close()


# ==========================================================
# 14. TRAINING LOSS GRAPH
# ==========================================================

def plot_training_loss(training_losses):

    epochs = range(
        1,
        len(training_losses) + 1
    )

    plt.figure(
        figsize=(10, 5)
    )

    plt.plot(

        epochs,

        training_losses,

        color="#2563eb",

        linewidth=2,

        label="Training Loss"
    )

    plt.scatter(

        len(training_losses),

        training_losses[-1],

        color="#dc2626",

        zorder=3,

        label="Final Loss"
    )

    plt.title("RNN Training Loss")

    plt.xlabel("Epoch")

    plt.ylabel(
        "Mean Squared Error (Normalized)"
    )

    plt.grid(alpha=0.25)

    plt.legend()

    save_graph(
        "training_loss.png"
    )


# ==========================================================
# 15. ACTUAL VS PREDICTED TEMPERATURE GRAPH
# ==========================================================

def plot_predictions(
    dates,
    actual,
    predicted
):

    plt.figure(
        figsize=(14, 5)
    )

    plt.plot(

        dates,

        actual,

        color="#2563eb",

        linewidth=1.2,

        label="Actual Temperature"
    )

    plt.plot(

        dates,

        predicted,

        color="#ea580c",

        linewidth=1.2,

        label="Predicted Temperature"
    )

    plt.title(

        "RNN - Actual vs Predicted Temperature "

        "(Day 1 Horizon)"
    )

    plt.xlabel("Date")

    plt.ylabel("Temperature (°C)")

    plt.gca().xaxis.set_major_locator(
        mdates.MonthLocator(interval=3)
    )

    plt.gca().xaxis.set_major_formatter(
        mdates.DateFormatter("%b %Y")
    )

    plt.xticks(rotation=30)

    plt.grid(alpha=0.25)

    plt.legend()

    save_graph(
        "actual_vs_predicted.png"
    )


# ==========================================================
# 16. PREDICTION ERROR GRAPH
# ==========================================================

def plot_prediction_error(
    dates,
    actual,
    predicted
):

    errors = actual - predicted

    plt.figure(
        figsize=(14, 5)
    )

    plt.plot(

        dates,

        errors,

        color="#dc2626",

        linewidth=1,

        label="Prediction Error"
    )

    plt.axhline(

        y=0,

        color="black",

        linestyle="--",

        linewidth=1
    )

    plt.title(

        "RNN Prediction Errors "

        "(Day 1 Horizon)"
    )

    plt.xlabel("Date")

    plt.ylabel(
        "Actual - Predicted (°C)"
    )

    plt.gca().xaxis.set_major_locator(
        mdates.MonthLocator(interval=3)
    )

    plt.gca().xaxis.set_major_formatter(
        mdates.DateFormatter("%b %Y")
    )

    plt.xticks(rotation=30)

    plt.grid(alpha=0.25)

    plt.legend()

    save_graph(
        "prediction_error.png"
    )


# ==========================================================
# 17. SEVEN-DAY FORECAST GRAPH
# ==========================================================

def plot_seven_day_forecast(
    forecast_dates,
    forecast
):

    plt.figure(
        figsize=(10, 5)
    )

    plt.plot(

        forecast_dates,

        forecast,

        color="#16a34a",

        marker="o",

        markersize=8,

        linewidth=2.5,

        label="Predicted Temperature"
    )

    for date, temperature in zip(
        forecast_dates,
        forecast
    ):

        plt.annotate(

            f"{temperature:.2f}°C",

            (date, temperature),

            textcoords="offset points",

            xytext=(0, 12),

            ha="center",

            fontsize=10
        )

    plt.gca().xaxis.set_major_formatter(
        mdates.DateFormatter("%d %b")
    )

    plt.xticks(forecast_dates)

    plt.title(

        "RNN - Next Seven Days "

        "Temperature Forecast"
    )

    plt.xlabel("Forecast Date")

    plt.ylabel(
        "Predicted Temperature (°C)"
    )

    plt.grid(alpha=0.25)

    plt.legend()

    plt.margins(y=0.25)

    save_graph(
        "seven_day_forecast.png"
    )


# ==========================================================
# 18. FORECAST HORIZON ERROR GRAPH
# ==========================================================

def plot_horizon_error(horizon_metrics):

    days = [

        item["day"]

        for item in horizon_metrics
    ]

    rmse_values = [

        item["rmse"]

        for item in horizon_metrics
    ]

    plt.figure(
        figsize=(10, 5)
    )

    bars = plt.bar(

        days,

        rmse_values,

        color="#7c3aed",

        width=0.6
    )

    plt.bar_label(

        bars,

        fmt="%.2f",

        padding=4
    )

    plt.title(

        "RNN - RMSE Across "

        "Seven Forecast Horizons"
    )

    plt.xlabel("Forecast Day")

    plt.ylabel("RMSE (°C)")

    plt.xticks(

        days,

        [
            f"Day {day}"
            for day in days
        ]
    )

    plt.grid(

        axis="y",

        alpha=0.25
    )

    plt.margins(y=0.20)

    save_graph(
        "horizon_error.png"
    )


# ==========================================================
# 19. MAIN PROGRAM
# ==========================================================

def main():

    print("=" * 65)

    print(
        "RNN - SEVEN-DAY TEMPERATURE PREDICTION"
    )

    print("=" * 65)

    print("Device:", DEVICE)

    # ------------------------------------------------------
    # Load dataset
    # ------------------------------------------------------

    (
        dates,
        temperatures,
        missing_dates
    ) = load_dataset()

    total_records = len(temperatures)

    split_index = int(

        total_records * TRAIN_RATIO
    )

    if (

        split_index
        < SEQUENCE_LENGTH + FORECAST_HORIZON

        or total_records - split_index
        < FORECAST_HORIZON
    ):

        raise ValueError(
            "Dataset is too small for forecasting."
        )

    # ------------------------------------------------------
    # Normalize using training data only
    # ------------------------------------------------------

    train_temperatures = temperatures[
        :split_index
    ]

    minimum = float(

        np.min(train_temperatures)
    )

    maximum = float(

        np.max(train_temperatures)
    )

    if maximum == minimum:

        raise ValueError(
            "Training temperatures have zero range."
        )

    normalized_temperatures = normalize(

        temperatures,

        minimum,

        maximum
    )

    # ------------------------------------------------------
    # Display dataset information
    # ------------------------------------------------------

    print("\nDATASET INFORMATION")

    print("-" * 65)

    print(
        "Dataset:",
        DATASET_PATH.name
    )

    print(
        "Total records:",
        total_records
    )

    print(
        "Start date:",
        dates[0].strftime("%d-%m-%Y")
    )

    print(
        "End date:",
        dates[-1].strftime("%d-%m-%Y")
    )

    print(
        "Training records:",
        split_index
    )

    print(
        "Testing records:",
        total_records - split_index
    )

    print(
        "Training period:",
        dates[0].strftime("%d-%m-%Y"),
        "to",
        dates[split_index - 1].strftime("%d-%m-%Y")
    )

    print(
        "Testing period:",
        dates[split_index].strftime("%d-%m-%Y"),
        "to",
        dates[-1].strftime("%d-%m-%Y")
    )

    print(

        f"Minimum temperature: "

        f"{np.min(temperatures):.2f}°C"
    )

    print(

        f"Maximum temperature: "

        f"{np.max(temperatures):.2f}°C"
    )

    print(

        f"Average temperature: "

        f"{np.mean(temperatures):.2f}°C"
    )

    print(
        "Missing calendar dates:",
        len(missing_dates)
    )

    if missing_dates:

        for missing_date in missing_dates:

            print(" -", missing_date)

        print(

            "Windows crossing missing dates "

            "will be excluded."
        )

    # ------------------------------------------------------
    # Create input and output sequences
    # ------------------------------------------------------

    (
        X_train,
        y_train,
        X_test,
        y_test,
        test_indices,
        excluded_gap_windows,
        excluded_boundary_windows
    ) = create_sequences(

        normalized_temperatures,

        dates,

        split_index
    )

    print("\nSEQUENCE INFORMATION")

    print("-" * 65)

    print(
        "Input sequence length:",
        SEQUENCE_LENGTH
    )

    print(
        "Forecast horizon:",
        FORECAST_HORIZON
    )

    print(
        "X_train shape:",
        X_train.shape
    )

    print(
        "y_train shape:",
        y_train.shape
    )

    print(
        "X_test shape:",
        X_test.shape
    )

    print(
        "y_test shape:",
        y_test.shape
    )

    print(
        "Excluded gap windows:",
        excluded_gap_windows
    )

    print(
        "Excluded split-boundary windows:",
        excluded_boundary_windows
    )

    # ------------------------------------------------------
    # Create PyTorch DataLoader
    # ------------------------------------------------------

    train_dataset = TensorDataset(

        torch.tensor(

            X_train,

            dtype=torch.float32
        ),

        torch.tensor(

            y_train,

            dtype=torch.float32
        )
    )

    train_loader = DataLoader(

        train_dataset,

        batch_size=BATCH_SIZE,

        shuffle=True,

        num_workers=0,

        generator=torch.Generator().manual_seed(
            SEED
        )
    )

    # ------------------------------------------------------
    # Initialize RNN
    # ------------------------------------------------------

    model = TemperatureRNN().to(DEVICE)

    total_parameters = sum(

        parameter.numel()

        for parameter in model.parameters()
    )

    print("\nMODEL ARCHITECTURE")

    print("-" * 65)

    print(model)

    print(
        "Total parameters:",
        total_parameters
    )

    print("\nTRAINING CONFIGURATION")

    print("-" * 65)

    print("Epochs:", EPOCHS)

    print("Batch size:", BATCH_SIZE)

    print(
        "Learning rate:",
        LEARNING_RATE
    )

    print("Optimizer: Adam")

    print("Loss function: MSE")

    print("Activation: Tanh")

    # ------------------------------------------------------
    # Train RNN
    # ------------------------------------------------------

    (
        training_losses,
        training_time
    ) = train_model(

        model,

        train_loader
    )

    # ------------------------------------------------------
    # Generate test predictions
    # ------------------------------------------------------

    predicted_normalized = predict(

        model,

        X_test
    )

    actual_temperatures = denormalize(

        y_test,

        minimum,

        maximum
    )

    predicted_temperatures = denormalize(

        predicted_normalized,

        minimum,

        maximum
    )

    # ------------------------------------------------------
    # Calculate overall evaluation metrics
    # ------------------------------------------------------

    metrics = calculate_metrics(

        actual_temperatures,

        predicted_temperatures
    )

    # ------------------------------------------------------
    # Calculate baseline metrics
    # ------------------------------------------------------

    baseline_metrics = calculate_baseline(

        X_test,

        actual_temperatures,

        minimum,

        maximum
    )

    # ------------------------------------------------------
    # Calculate individual forecast horizon metrics
    # ------------------------------------------------------

    horizon_metrics = []

    for day in range(FORECAST_HORIZON):

        day_metrics = calculate_metrics(

            actual_temperatures[:, day],

            predicted_temperatures[:, day]
        )

        horizon_metrics.append({

            "day": day + 1,

            **day_metrics
        })

    # ------------------------------------------------------
    # Generate next seven days forecast
    # ------------------------------------------------------

    final_window_difference = (

        dates[-1]

        - dates[-SEQUENCE_LENGTH]
    ).days

    if (
        final_window_difference
        != SEQUENCE_LENGTH - 1
    ):

        raise ValueError(

            "The final 30 observations "

            "are not consecutive days."
        )

    last_sequence = normalized_temperatures[
        -SEQUENCE_LENGTH:
    ]

    last_sequence = last_sequence.reshape(

        1,

        SEQUENCE_LENGTH,

        INPUT_SIZE
    )

    forecast_normalized = predict(

        model,

        last_sequence
    )[0]

    forecast = denormalize(

        forecast_normalized,

        minimum,

        maximum
    )

    forecast_dates = [

        dates[-1] + timedelta(days=day)

        for day in range(

            1,

            FORECAST_HORIZON + 1
        )
    ]

    forecast_results = []

    for day, (date, temperature) in enumerate(

        zip(
            forecast_dates,
            forecast
        ),

        start=1
    ):

        forecast_results.append({

            "day": day,

            "date": date.strftime(
                "%Y-%m-%d"
            ),

            "temperature": round(

                float(temperature),

                4
            )
        })

    # ------------------------------------------------------
    # Prepare test prediction records
    # ------------------------------------------------------

    test_dates = [

        dates[index]

        for index in test_indices
    ]

    prediction_results = []

    for index, target_start in enumerate(
        test_indices
    ):

        actual_values = actual_temperatures[
            index
        ]

        predicted_values = predicted_temperatures[
            index
        ]

        errors = (
            actual_values - predicted_values
        )

        prediction_results.append({

            "forecast_origin": dates[
                target_start - 1
            ].strftime("%Y-%m-%d"),

            "dates": [

                dates[
                    target_start + day
                ].strftime("%Y-%m-%d")

                for day in range(
                    FORECAST_HORIZON
                )
            ],

            "actual": [

                float(value)

                for value in actual_values
            ],

            "predicted": [

                float(value)

                for value in predicted_values
            ],

            "errors": [

                float(value)

                for value in errors
            ]
        })

    # ------------------------------------------------------
    # Display model evaluation
    # ------------------------------------------------------

    print("\n" + "=" * 65)

    print("RNN MODEL EVALUATION")

    print("=" * 65)

    print(
        f"MAE:  {metrics['mae']:.4f} °C"
    )

    print(
        f"MSE:  {metrics['mse']:.4f} °C²"
    )

    print(
        f"RMSE: {metrics['rmse']:.4f} °C"
    )

    if metrics["r2"] is not None:

        print(
            f"R²:   {metrics['r2']:.4f}"
        )

    else:

        print("R²: Undefined")

    print(

        f"Training time: "

        f"{training_time:.2f} seconds"
    )

    print(

        f"Final training loss: "

        f"{training_losses[-1]:.6f}"
    )

    print(
        "Total parameters:",
        total_parameters
    )

    # ------------------------------------------------------
    # Display baseline comparison
    # ------------------------------------------------------

    print("\nPERSISTENCE BASELINE COMPARISON")

    print("-" * 65)

    print(

        f"Baseline MAE:  "

        f"{baseline_metrics['mae']:.4f} °C"
    )

    print(

        f"Baseline RMSE: "

        f"{baseline_metrics['rmse']:.4f} °C"
    )

    print(

        f"RNN RMSE:      "

        f"{metrics['rmse']:.4f} °C"
    )

    if metrics["rmse"] < baseline_metrics["rmse"]:

        print(
            "RNN performs better than "
            "the persistence baseline."
        )

    elif metrics["rmse"] > baseline_metrics["rmse"]:

        print(
            "Persistence baseline performs "
            "better than RNN."
        )

    else:

        print(
            "RNN and baseline have equal RMSE."
        )

    # ------------------------------------------------------
    # Display horizon-wise evaluation
    # ------------------------------------------------------

    print("\nFORECAST HORIZON EVALUATION")

    print("=" * 65)

    print(

        f"{'Day':<10}"

        f"{'MAE':>12}"

        f"{'MSE':>12}"

        f"{'RMSE':>12}"

        f"{'R2':>12}"
    )

    print("-" * 65)

    for item in horizon_metrics:

        r2_text = (

            f"{item['r2']:.4f}"

            if item["r2"] is not None

            else "N/A"
        )

        print(

            f"{item['day']:<10}"

            f"{item['mae']:>12.4f}"

            f"{item['mse']:>12.4f}"

            f"{item['rmse']:>12.4f}"

            f"{r2_text:>12}"
        )

    # ------------------------------------------------------
    # Display next seven days forecast
    # ------------------------------------------------------

    print("\nNEXT SEVEN DAYS TEMPERATURE FORECAST")

    print("=" * 65)

    print(

        f"{'Day':<10}"

        f"{'Date':<20}"

        f"{'Temperature':>18}"
    )

    print("-" * 65)

    for item in forecast_results:

        display_date = datetime.strptime(

            item["date"],

            "%Y-%m-%d"
        ).strftime("%d-%m-%Y")

        print(

            f"{item['day']:<10}"

            f"{display_date:<20}"

            f"{item['temperature']:>15.2f} °C"
        )

    # ------------------------------------------------------
    # Generate graphs
    # ------------------------------------------------------

    print("\nGENERATING GRAPHS")

    print("-" * 65)

    plot_historical_temperature(

        dates,

        temperatures
    )

    print(
        "Historical temperature graph saved."
    )

    plot_training_loss(

        training_losses
    )

    print(
        "Training loss graph saved."
    )

    plot_predictions(

        test_dates,

        actual_temperatures[:, 0],

        predicted_temperatures[:, 0]
    )

    print(
        "Actual vs predicted graph saved."
    )

    plot_prediction_error(

        test_dates,

        actual_temperatures[:, 0],

        predicted_temperatures[:, 0]
    )

    print(
        "Prediction error graph saved."
    )

    plot_seven_day_forecast(

        forecast_dates,

        forecast
    )

    print(
        "Seven-day forecast graph saved."
    )

    plot_horizon_error(

        horizon_metrics
    )

    print(
        "Forecast horizon error graph saved."
    )

    # ------------------------------------------------------
    # Save trained RNN model
    # ------------------------------------------------------

    model_path = MODEL_DIR / "rnn.pth"

    torch.save({

        "model_name": MODEL_NAME,

        "model_state_dict": model.state_dict(),

        "input_size": INPUT_SIZE,

        "hidden_size": HIDDEN_SIZE,

        "num_layers": NUM_LAYERS,

        "sequence_length": SEQUENCE_LENGTH,

        "forecast_horizon": FORECAST_HORIZON,

        "minimum": minimum,

        "maximum": maximum

    }, model_path)

    # ------------------------------------------------------
    # Prepare JSON results for Flask
    # ------------------------------------------------------

    results = {

        "model": MODEL_NAME,

        "description": (

            "Recurrent Neural Network for "

            "seven-day minimum temperature "

            "forecasting using historical "

            "temperature observations."
        ),

        "dataset": {

            "name": "Daily Minimum Temperature",

            "filename": DATASET_PATH.name,

            "date_format": "DD-MM-YYYY",

            "total_records": total_records,

            "start_date": dates[0].strftime(
                "%Y-%m-%d"
            ),

            "end_date": dates[-1].strftime(
                "%Y-%m-%d"
            ),

            "minimum_temperature": float(
                np.min(temperatures)
            ),

            "maximum_temperature": float(
                np.max(temperatures)
            ),

            "average_temperature": float(
                np.mean(temperatures)
            ),

            "missing_dates_count": len(
                missing_dates
            ),

            "missing_dates": missing_dates,

            "training_records": split_index,

            "testing_records": (
                total_records - split_index
            ),

            "training_start_date": dates[
                0
            ].strftime("%Y-%m-%d"),

            "training_end_date": dates[
                split_index - 1
            ].strftime("%Y-%m-%d"),

            "testing_start_date": dates[
                split_index
            ].strftime("%Y-%m-%d"),

            "testing_end_date": dates[
                -1
            ].strftime("%Y-%m-%d"),

            "training_sequences": len(
                X_train
            ),

            "testing_sequences": len(
                X_test
            ),

            "excluded_gap_windows":
                excluded_gap_windows,

            "excluded_boundary_windows":
                excluded_boundary_windows
        },

        "configuration": {

            "input_size": INPUT_SIZE,

            "sequence_length": SEQUENCE_LENGTH,

            "forecast_horizon": FORECAST_HORIZON,

            "hidden_size": HIDDEN_SIZE,

            "num_layers": NUM_LAYERS,

            "output_size": FORECAST_HORIZON,

            "epochs": EPOCHS,

            "batch_size": BATCH_SIZE,

            "learning_rate": LEARNING_RATE,

            "optimizer": "Adam",

            "activation": "Tanh",

            "loss_function": "Mean Squared Error",

            "normalization": "Min-Max",

            "train_ratio": TRAIN_RATIO,

            "test_ratio": round(
                1 - TRAIN_RATIO,
                2
            ),

            "seed": SEED,

            "device": str(DEVICE),

            "forecasting_method":
                "Direct Multi-Step Forecasting"
        },

        "architecture": str(model),

        "total_parameters": total_parameters,

        "training_time": float(
            training_time
        ),

        "training_losses": training_losses,

        "final_training_loss": float(
            training_losses[-1]
        ),

        "metrics": metrics,

        "baseline_metrics": baseline_metrics,

        "horizon_metrics": horizon_metrics,

        "forecast": forecast_results,

        "test_predictions": prediction_results,

        "graphs": {

            "historical_temperature":
                "images/sequence/historical_temperature.png",

            "training_loss":
                "images/sequence/rnn/training_loss.png",

            "actual_vs_predicted":
                "images/sequence/rnn/actual_vs_predicted.png",

            "prediction_error":
                "images/sequence/rnn/prediction_error.png",

            "seven_day_forecast":
                "images/sequence/rnn/seven_day_forecast.png",

            "horizon_error":
                "images/sequence/rnn/horizon_error.png"
        }
    }

    # ------------------------------------------------------
    # Save JSON results
    # ------------------------------------------------------

    result_path = RESULT_DIR / "results.json"

    with open(

        result_path,

        mode="w",

        encoding="utf-8"

    ) as file:

        json.dump(

            results,

            file,

            indent=4,

            allow_nan=False
        )

    # ------------------------------------------------------
    # Final execution summary
    # ------------------------------------------------------

    print("\n" + "=" * 65)

    print(
        "RNN IMPLEMENTATION COMPLETED SUCCESSFULLY"
    )

    print("=" * 65)

    print(
        "Model saved:",
        model_path
    )

    print(
        "Results saved:",
        result_path
    )

    print(
        "Graphs saved:",
        IMAGE_DIR
    )

    print(
        "Historical graph saved:",
        COMMON_IMAGE_DIR
        / "historical_temperature.png"
    )

    print("=" * 65)


# ==========================================================
# 20. EXECUTE PROGRAM
# ==========================================================

if __name__ == "__main__":

    main()
