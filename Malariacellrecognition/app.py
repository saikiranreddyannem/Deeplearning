
import io
import json
import math
import re
import subprocess
import sys
import threading
import time
import uuid

from pathlib import Path

from flask import (
    has_request_context,
    Flask,
    render_template,
    send_from_directory,
    abort,
    request,
    jsonify,
    url_for
)

from werkzeug.utils import secure_filename


# ==========================================================
# 1. FLASK APPLICATION CONFIGURATION
# ==========================================================

app = Flask(__name__)

app.config["MAX_CONTENT_LENGTH"] = 10 * 1024 * 1024

PROJECT_ROOT = Path(__file__).resolve().parent

if __package__:
    from .nlp_web import nlp
else:
    from nlp_web import nlp
app.register_blueprint(nlp)

SRC_DIR = PROJECT_ROOT / "src"
TEMPLATES_DIR = PROJECT_ROOT / "templates"

RESULTS_DIR = PROJECT_ROOT / "results"

DATASET_RESULTS_DIR = RESULTS_DIR / "dataset"
PREPROCESSING_RESULTS_DIR = RESULTS_DIR / "preprocessing"
EVALUATION_RESULTS_DIR = RESULTS_DIR / "evaluation"
COMPARISON_RESULTS_DIR = RESULTS_DIR / "comparison"
TRAINING_RESULTS_DIR = RESULTS_DIR / "training"

MODELS_DIR = PROJECT_ROOT / "models"

UPLOAD_FOLDER = PROJECT_ROOT / "static" / "uploads"

ALLOWED_IMAGE_EXTENSIONS = {
    "jpg",
    "jpeg",
    "png"
}

CLASS_NAMES = {
    0: "Parasitized",
    1: "Uninfected"
}

CLASS_TO_INDEX = {
    "Parasitized": 0,
    "Uninfected": 1
}

DATASET_SUMMARY_FILE = (
    DATASET_RESULTS_DIR / "dataset_summary.json"
)

PREPROCESSING_SUMMARY_FILE = (
    PREPROCESSING_RESULTS_DIR / "preprocessing_summary.json"
)

COMPARISON_SUMMARY_FILE = (
    COMPARISON_RESULTS_DIR / "model_comparison_summary.json"
)

DATASET_SPLIT_FILE = (
    PREPROCESSING_RESULTS_DIR / "dataset_split.json"
)

NORMALIZATION_STATS_FILE = (
    PREPROCESSING_RESULTS_DIR / "normalization_stats.json"
)


# ==========================================================
# 2. MODEL CONFIGURATION
# ==========================================================

MODEL_NAMES = {
    "ann": "ANN",
    "cnn": "Custom CNN",
    "resnet18": "ResNet18"
}

MODEL_IMAGE_SIZES = {
    "ann": 64,
    "cnn": 128,
    "resnet18": 160
}

TRAINING_SCRIPTS = {
    "ann": SRC_DIR / "train_ann.py",
    "cnn": SRC_DIR / "train_cnn.py",
    "resnet18": SRC_DIR / "train_resnet.py"
}

MODEL_DIRECTORIES = {
    "ann": MODELS_DIR / "ann",
    "cnn": MODELS_DIR / "cnn",
    "resnet18": MODELS_DIR / "resnet18"
}

MODEL_CHECKPOINTS = {
    "ann": MODEL_DIRECTORIES["ann"] / "best_model.pth",
    "cnn": MODEL_DIRECTORIES["cnn"] / "best_model.pth",
    "resnet18": MODEL_DIRECTORIES["resnet18"] / "best_model.pth"
}

MODEL_HISTORY_FILES = {
    "ann": TRAINING_RESULTS_DIR / "ann" / "training_history.json",
    "cnn": TRAINING_RESULTS_DIR / "cnn" / "training_history.json",
    "resnet18": TRAINING_RESULTS_DIR / "resnet18" / "training_history.json"
}

MODEL_LOG_FILES = {
    "ann": TRAINING_RESULTS_DIR / "ann" / "training.log",
    "cnn": TRAINING_RESULTS_DIR / "cnn" / "training.log",
    "resnet18": TRAINING_RESULTS_DIR / "resnet18" / "training.log"
}


# Stage 11: register modern architectures without changing legacy paths.
MODERN_MODELS = {"efficientnet": "EfficientNet-B0", "convnext": "ConvNeXt-Tiny"}
for key, name in MODERN_MODELS.items():
    MODEL_NAMES[key] = name
    MODEL_IMAGE_SIZES[key] = 128
    TRAINING_SCRIPTS[key] = SRC_DIR / f"train_{key}.py"
    MODEL_DIRECTORIES[key] = MODELS_DIR / key
    MODEL_CHECKPOINTS[key] = MODEL_DIRECTORIES[key] / "best_model.pth"
    MODEL_HISTORY_FILES[key] = TRAINING_RESULTS_DIR / key / "training_history.json"
    MODEL_LOG_FILES[key] = TRAINING_RESULTS_DIR / key / "training.log"

FIVE_MODELS_DIR = COMPARISON_RESULTS_DIR / "five_models"
COMMON_TEST_DIR = EVALUATION_RESULTS_DIR / "common_test"

# ==========================================================
# 3. DEFAULT DATASET INFORMATION
# ==========================================================

DEFAULT_DATASET_INFO = {
    "total_images": 27558,
    "parasitized_images": 13779,
    "uninfected_images": 13779,
    "num_classes": 2,
    "corrupted_images": 0,
    "duplicate_images": 0,
    "image_format": "PNG",
    "image_mode": "RGB",
    "min_width": 46,
    "max_width": 394,
    "avg_width": 132.49,
    "min_height": 40,
    "max_height": 385,
    "avg_height": 132.98
}


# ==========================================================
# 4. DEFAULT PREPROCESSING INFORMATION
# ==========================================================

DEFAULT_PREPROCESSING_INFO = {
    "total_images": 27558,
    "unique_images": 27558,
    "duplicate_images": 0,
    "corrupted_images": 0,
    "conflicting_duplicates": 0,

    "train_images": 19290,
    "validation_images": 4134,
    "test_images": 4134,

    "train_percentage": 70,
    "validation_percentage": 15,
    "test_percentage": 15,

    "train_parasitized": 9645,
    "train_uninfected": 9645,

    "validation_parasitized": 2067,
    "validation_uninfected": 2067,

    "test_parasitized": 2067,
    "test_uninfected": 2067,

    "augmentation": "Not applied"
}


# ==========================================================
# 5. DEFAULT MODEL PERFORMANCE
# ==========================================================

DEFAULT_MODEL_INFO = {
    "ann": {
        "accuracy": 70.80,
        "precision": 70.94,
        "recall": 70.80,
        "f1_score": 70.76,
        "roc_auc": 79.22
    },

    "cnn": {
        "accuracy": 95.82,
        "precision": 95.83,
        "recall": 95.82,
        "f1_score": 95.81,
        "roc_auc": 98.94
    },

    "resnet18": {
        "accuracy": 96.25,
        "precision": 96.28,
        "recall": 96.25,
        "f1_score": 96.25,
        "roc_auc": 99.22
    }
}


# ==========================================================
# 6. CREATE REQUIRED RESULT DIRECTORIES
# ==========================================================

REQUIRED_DIRECTORIES = [
    RESULTS_DIR,
    DATASET_RESULTS_DIR,
    PREPROCESSING_RESULTS_DIR,
    EVALUATION_RESULTS_DIR,
    COMPARISON_RESULTS_DIR,
    TRAINING_RESULTS_DIR,

    TRAINING_RESULTS_DIR / "ann",
    TRAINING_RESULTS_DIR / "cnn",
    TRAINING_RESULTS_DIR / "resnet18",

    MODELS_DIR,
    MODEL_DIRECTORIES["ann"],
    MODEL_DIRECTORIES["cnn"],
    MODEL_DIRECTORIES["resnet18"],

    UPLOAD_FOLDER
]

for key in MODERN_MODELS:
    DEFAULT_MODEL_INFO[key] = dict.fromkeys(DEFAULT_MODEL_INFO["ann"], None)
    REQUIRED_DIRECTORIES.extend([MODEL_DIRECTORIES[key], TRAINING_RESULTS_DIR / key])

for directory in REQUIRED_DIRECTORIES:
    directory.mkdir(parents=True, exist_ok=True)


# ==========================================================
# 7. TRAINING PROCESS MANAGEMENT
# ==========================================================

training_lock = threading.Lock()

training_job = {
    "process": None,
    "model": None,
    "log_file": None,
    "start_time": None,
    "stop_requested": False
}


# ==========================================================
# 8. GENERAL HELPER FUNCTIONS
# ==========================================================

def load_json_file(file_path, default=None):
    """
    Load a JSON file safely.
    """

    if default is None:
        default = {}

    file_path = Path(file_path)

    if not file_path.exists():
        return default

    try:
        with file_path.open("r", encoding="utf-8") as file:
            return json.load(file)

    except (json.JSONDecodeError, OSError, TypeError):
        return default


def save_json_file(file_path, data):
    """
    Save Python data into a JSON file.
    """

    file_path = Path(file_path)
    file_path.parent.mkdir(parents=True, exist_ok=True)

    try:
        with file_path.open("w", encoding="utf-8") as file:
            json.dump(data, file, indent=4)

        return True

    except (OSError, TypeError, ValueError):
        return False


def safe_int(value, default=0):
    """
    Safely convert a value into an integer.
    """

    try:
        if value is None:
            return default

        return int(float(value))

    except (ValueError, TypeError, OverflowError):
        return default


def safe_float(value, default=0.0):
    """
    Safely convert a value into a float.
    """

    try:
        if value is None:
            return default

        return float(value)

    except (ValueError, TypeError, OverflowError):
        return default


def normalize_metric(value):
    """
    Convert fractional metrics into percentages.
    """

    value = safe_float(value, 0.0)

    if 0 <= value <= 1:
        return value * 100

    return value


def find_value(data, possible_keys):
    """
    Recursively search dictionaries and lists for a key.
    """

    if isinstance(data, dict):

        for key in possible_keys:
            if key in data:
                return data[key]

        for value in data.values():
            result = find_value(value, possible_keys)

            if result is not None:
                return result

    elif isinstance(data, list):

        for item in data:
            result = find_value(item, possible_keys)

            if result is not None:
                return result

    return None


def first_available_value(data, keys, default=None):
    """
    Return the first available matching key.
    """

    value = find_value(data, keys)

    if value is None:
        return default

    return value


def normalize_model_name(model_name):
    """
    Normalize model names received from URLs or APIs.
    """

    model_name = str(model_name).strip().lower()

    aliases = {
        "ann": "ann",
        "artificial_neural_network": "ann",
        "artificial-neural-network": "ann",

        "cnn": "cnn",
        "custom_cnn": "cnn",
        "custom-cnn": "cnn",

        "resnet": "resnet18",
        "resnet18": "resnet18",
        "resnet-18": "resnet18",
        "efficientnet": "efficientnet", "efficientnet-b0": "efficientnet",
        "efficientnet_b0": "efficientnet", "convnext": "convnext",
        "convnext-tiny": "convnext", "convnext_tiny": "convnext"
    }

    return aliases.get(model_name)


# ==========================================================
# 9. DATASET INFORMATION
# ==========================================================

def get_dataset_information():
    """
    Read dataset information from dataset_summary.json.
    """

    information = DEFAULT_DATASET_INFO.copy()

    saved_information = load_json_file(
        DATASET_SUMMARY_FILE,
        {}
    )

    if isinstance(saved_information, dict):

        for key in information:

            if key in saved_information:
                information[key] = saved_information[key]

    information["total_images"] = safe_int(
        first_available_value(
            saved_information,
            ["total_images", "total", "total_count"],
            information["total_images"]
        ),
        information["total_images"]
    )

    information["parasitized_images"] = safe_int(
        first_available_value(
            saved_information,
            [
                "parasitized_images",
                "parasitized",
                "infected_images",
                "infected"
            ],
            information["parasitized_images"]
        ),
        information["parasitized_images"]
    )

    information["uninfected_images"] = safe_int(
        first_available_value(
            saved_information,
            [
                "uninfected_images",
                "uninfected",
                "healthy_images",
                "healthy"
            ],
            information["uninfected_images"]
        ),
        information["uninfected_images"]
    )

    # Aliases expected by index.html.
    information["parasitized"] = information["parasitized_images"]
    information["uninfected"] = information["uninfected_images"]

    information["num_classes"] = safe_int(
        information.get("num_classes"),
        2
    )

    return information


# ==========================================================
# 10. PREPROCESSING INFORMATION
# ==========================================================

def get_preprocessing_information():
    """
    Load preprocessing information from:
    1. preprocessing_summary.json
    2. dataset_split.json

    The actual split counts are obtained from the lengths
    of the train, validation and test lists.
    """

    information = DEFAULT_PREPROCESSING_INFO.copy()

    # ------------------------------------------------------
    # 1. LOAD PREPROCESSING SUMMARY
    # ------------------------------------------------------

    saved_information = load_json_file(
        PREPROCESSING_SUMMARY_FILE,
        {}
    )

    if isinstance(saved_information, dict):

        # Read dataset cleaning statistics.
        information["duplicate_images"] = safe_int(
            saved_information.get("duplicate_images_removed"),
            information["duplicate_images"]
        )

        information["corrupted_images"] = safe_int(
            saved_information.get("corrupted_images"),
            information["corrupted_images"]
        )

        information["conflicting_duplicates"] = safe_int(
            saved_information.get("conflicting_duplicate_groups"),
            information["conflicting_duplicates"]
        )

        # --------------------------------------------------
        # 2. READ NESTED SPLIT STATISTICS
        # --------------------------------------------------

        split_statistics = saved_information.get(
            "split_statistics", {}
        )

        if isinstance(split_statistics, dict):

            split_mapping = {
                "train": "train",
                "validation": "validation",
                "test": "test"
            }

            for split_name, prefix in split_mapping.items():

                split_data = split_statistics.get(
                    split_name, {}
                )

                if not isinstance(split_data, dict):
                    continue

                # Total images in each split.
                total = safe_int(
                    split_data.get("total_images"),
                    information[f"{prefix}_images"]
                )

                information[f"{prefix}_images"] = total

                # Class-wise image counts.
                information[f"{prefix}_parasitized"] = safe_int(
                    split_data.get("Parasitized"),
                    information[f"{prefix}_parasitized"]
                )

                information[f"{prefix}_uninfected"] = safe_int(
                    split_data.get("Uninfected"),
                    information[f"{prefix}_uninfected"]
                )

    # ------------------------------------------------------
    # 3. READ ACTUAL DATASET SPLIT LISTS
    # ------------------------------------------------------

    dataset_splits = load_json_file(
        DATASET_SPLIT_FILE,
        {}
    )

    if isinstance(dataset_splits, dict):

        split_mapping = {
            "train": "train",
            "validation": "validation",
            "test": "test"
        }

        for split_name, prefix in split_mapping.items():

            split_images = dataset_splits.get(split_name)

            if isinstance(split_images, list):

                # Actual number of images in the split.
                information[f"{prefix}_images"] = len(
                    split_images
                )

    # ------------------------------------------------------
    # 4. CALCULATE TOTAL AND SPLIT PERCENTAGES
    # ------------------------------------------------------

    train_count = information["train_images"]
    validation_count = information["validation_images"]
    test_count = information["test_images"]

    total_images = (
        train_count + validation_count + test_count
    )

    information["total_images"] = total_images

    if total_images > 0:

        information["train_percentage"] = round(
            (train_count / total_images) * 100, 2
        )

        information["validation_percentage"] = round(
            (validation_count / total_images) * 100, 2
        )

        information["test_percentage"] = round(
            (test_count / total_images) * 100, 2
        )

    return information



# ==========================================================
# 11. MODEL PERFORMANCE INFORMATION
# ==========================================================

def extract_model_metrics(model_data, defaults):
    """
    Extract evaluation metrics from a model's JSON data.
    """

    if not isinstance(model_data, dict):
        model_data = {}

    metrics = {}

    metric_aliases = {
        "accuracy": [
            "accuracy",
            "test_accuracy"
        ],

        "precision": [
            "precision",
            "test_precision"
        ],

        "recall": [
            "recall",
            "test_recall"
        ],

        "f1_score": [
            "f1_score",
            "f1",
            "f1-score"
        ],

        "roc_auc": [
            "roc_auc",
            "roc_auc_score",
            "auc"
        ]
    }

    for metric_name, aliases in metric_aliases.items():

        value = first_available_value(
            model_data,
            aliases
        )

        if value is None:
            value = defaults[metric_name]

        metrics[metric_name] = (
            None if value is None else
            safe_float(value) if model_data.get("metric_unit") == "percentage" or value == defaults.get(metric_name) else
            normalize_metric(value)
        )

    return metrics


def get_common_comparison():
    data = load_json_file(FIVE_MODELS_DIR / "model_comparison_summary.json", {})
    if not isinstance(data, dict) or data.get("common_test_images") != 1376:
        return {}
    rows = data.get("models", [])
    if not isinstance(rows, list) or len(rows) != len(MODEL_NAMES):
        return {}
    if not all(isinstance(row, dict) and row.get("test_images") == 1376
               and isinstance(row.get("accuracy"), (int, float)) for row in rows):
        return {}
    if {row.get("model_key") for row in rows} != set(MODEL_NAMES):
        return {}
    return data


def get_model_information():
    common = get_common_comparison()
    if common:
        return {row["model_key"]: {**row, "evaluation_basis": "common_test"}
                for row in common["models"]}
    legacy = load_json_file(COMPARISON_SUMMARY_FILE, {})
    legacy = legacy.get("models", legacy) if isinstance(legacy, dict) else {}
    result = {}
    for key, name in MODEL_NAMES.items():
        raw = get_evaluation_artifacts(key)["metrics"]
        if not raw and isinstance(legacy, dict):
            raw = legacy.get(key, legacy.get(name, {}))
        if key in MODERN_MODELS and isinstance(raw, dict):
            raw = {**raw, "metric_unit": raw.get("metric_unit", "percentage")}
        result[key] = {**extract_model_metrics(raw, DEFAULT_MODEL_INFO[key]),
                       "evaluation_basis": "original_test",
                       "test_images": 1376 if key in MODERN_MODELS else 4134}
    return result


def select_best_model(info):
    # Never rank mixed test sets as if they were a common benchmark.
    candidates = [k for k, v in info.items() if v.get("accuracy") is not None
                  and (v.get("evaluation_basis") == "common_test" or k not in MODERN_MODELS)]
    return max(candidates, key=lambda k: (info[k]["accuracy"],
               info[k].get("f1_score") or 0, info[k].get("roc_auc") or 0)) if candidates else "resnet18"


def get_dashboard_models(model_information):
    """
    Convert model metrics into the list expected by index.html.
    """

    models = []

    for model_key, model_name in MODEL_NAMES.items():

        metrics = model_information.get(
            model_key,
            DEFAULT_MODEL_INFO[model_key]
        )

        models.append({
            "key": model_key,
            "name": model_name,
            "available": metrics.get("accuracy") is not None,
            "evaluation_basis": metrics.get("evaluation_basis"),
            "test_images": metrics.get("test_images"),

            "accuracy": metrics.get("accuracy"),

            "precision": metrics.get("precision"),

            "recall": metrics.get("recall"),

            "f1_score": metrics.get("f1_score"),

            "roc_auc": metrics.get("roc_auc")
        })

    return models


# ==========================================================
# 12. MODEL TRAINING HISTORY
# ==========================================================

def get_training_history_details(model_name):
    """
    Return the saved model configuration and normalized epoch history.

    ANN/CNN store metrics as parallel arrays. ResNet18 stores one dictionary
    per epoch and may additionally include phase and epoch duration.
    """
    model_name = normalize_model_name(model_name)

    if model_name is None:
        return {"config": {}, "epochs": []}

    data = load_json_file(MODEL_HISTORY_FILES[model_name], {})
    if not isinstance(data, dict):
        return {"config": {}, "epochs": []}

    config = {
        "image_size": safe_int(
            data.get("image_size"),
            MODEL_IMAGE_SIZES[model_name]
        ),
        "batch_size": safe_int(data.get("batch_size"), 0) or None,
        "learning_rate": (data.get("learning_rate", [None])[0] if isinstance(data.get("learning_rate"), list) and data["learning_rate"] else data.get("learning_rate")),
        "min_epochs": data.get("min_epochs", data.get("minimum_epochs")),
        "max_epochs": data.get("max_epochs", data.get("maximum_epochs")),
        "target_accuracy": data.get("target_accuracy"),
        "target_achieved": data.get("target_achieved"),
        "best_epoch": data.get("best_epoch"),
        "stop_reason": data.get("stop_reason"),
        "optimizer": data.get("optimizer"),
        "loss_function": data.get("loss_function"),
        "device": data.get("device"),
    }

    epochs = []

    # ANN and CNN use parallel metric arrays.
    if isinstance(data.get("train_loss"), list):
        train_loss = data.get("train_loss", [])
        train_accuracy = data.get("train_accuracy", [])
        validation_loss = data.get(
            "validation_loss", data.get("val_loss", [])
        )
        validation_accuracy = data.get(
            "validation_accuracy", data.get("val_accuracy", [])
        )

        total = max(
            len(train_loss),
            len(train_accuracy),
            len(validation_loss),
            len(validation_accuracy)
        )

        for index in range(total):
            epochs.append({
                "epoch": index + 1,
                "phase": data.get("phase", [])[index] if isinstance(data.get("phase"), list) and index < len(data["phase"]) else "Standard training",
                "train_loss": (
                    safe_float(train_loss[index])
                    if index < len(train_loss) else None
                ),
                "train_accuracy": (
                    (safe_float(train_accuracy[index]) if model_name in MODERN_MODELS else normalize_metric(train_accuracy[index]))
                    if index < len(train_accuracy) else None
                ),
                "validation_loss": (
                    safe_float(validation_loss[index])
                    if index < len(validation_loss) else None
                ),
                "validation_accuracy": (
                    (safe_float(validation_accuracy[index]) if model_name in MODERN_MODELS else normalize_metric(validation_accuracy[index]))
                    if index < len(validation_accuracy) else None
                ),
                "epoch_time_seconds": data.get("epoch_time_seconds", [])[index] if isinstance(data.get("epoch_time_seconds"), list) and index < len(data["epoch_time_seconds"]) else None
            })

        config["epochs"] = safe_int(data.get("epochs"), total) or total
        return {"config": config, "epochs": epochs}

    # ResNet18 stores one dictionary per epoch.
    epochs_data = data.get("epochs", [])
    if isinstance(epochs_data, list):
        for index, item in enumerate(epochs_data):
            if not isinstance(item, dict):
                continue

            phase = item.get("phase")
            if not phase:
                phase = (
                    "Frozen backbone"
                    if index < safe_int(data.get("frozen_epochs"), 0)
                    else "Fine-tuning"
                )

            epoch_time = item.get(
                "epoch_time_seconds",
                item.get("time_seconds", item.get("duration_seconds"))
            )

            epochs.append({
                "epoch": safe_int(item.get("epoch"), index + 1),
                "phase": phase,
                "train_loss": safe_float(item.get("train_loss")),
                "train_accuracy": normalize_metric(
                    item.get("train_accuracy")
                ),
                "validation_loss": safe_float(
                    item.get("val_loss", item.get("validation_loss"))
                ),
                "validation_accuracy": normalize_metric(
                    item.get("val_accuracy", item.get("validation_accuracy"))
                ),
                "epoch_time_seconds": (
                    safe_float(epoch_time) if epoch_time is not None else None
                )
            })

    config["epochs"] = safe_int(
        data.get("total_epochs"),
        len(epochs)
    ) or len(epochs)
    config["frozen_epochs"] = safe_int(data.get("frozen_epochs"), 0)
    config["fine_tune_learning_rate"] = data.get("fine_tune_learning_rate")
    config["fc_learning_rate"] = data.get("fc_learning_rate")

    if model_name == "resnet18" and config["learning_rate"] is None:
        config["learning_rate"] = config["fine_tune_learning_rate"]

    return {"config": config, "epochs": epochs}


def get_training_history(model_name):
    """Backward-compatible helper for the server-rendered training page."""
    return get_training_history_details(model_name)["epochs"]


# ==========================================================
# 13. EVALUATION ARTIFACT HELPERS
# ==========================================================

def evaluation_model_directory(model_name):
    """
    Return the evaluation directory for a model.
    """

    return EVALUATION_RESULTS_DIR / model_name


def load_first_existing_json(directory, filenames):
    """
    Load the first existing JSON file from a directory.
    """

    for filename in filenames:

        file_path = directory / filename

        if file_path.exists():
            return load_json_file(file_path, {})

    return {}


def get_evaluation_artifacts(model_name):
    """
    Load available evaluation artifacts.

    This function only reads existing result files.
    It does not generate evaluation results.
    """

    directory = evaluation_model_directory(model_name)

    return {
        "metrics": load_first_existing_json(
            directory,
            [
                "evaluation_metrics.json",
                "metrics.json",
                "results.json"
            ]
        ),

        "confusion_matrix": load_first_existing_json(
            directory,
            [
                "confusion_matrix.json",
                "confusion_matrix_data.json"
            ]
        ),

        "classification_report": load_first_existing_json(
            directory,
            [
                "classification_report.json",
                "classification_report_data.json"
            ]
        ),

        "roc_curve": load_first_existing_json(
            directory,
            [
                "roc_curve.json",
                "roc_data.json"
            ]
        )
    }


def extract_confusion_matrix(data):
    """
    Extract a 2x2 confusion matrix.
    """

    if not isinstance(data, dict):
        return None

    matrix = data.get(
        "confusion_matrix",
        data.get("matrix")
    )

    if not isinstance(matrix, list) or len(matrix) != 2:
        return None

    try:
        if len(matrix[0]) != 2 or len(matrix[1]) != 2:
            return None

        return [
            [safe_int(matrix[0][0]), safe_int(matrix[0][1])],
            [safe_int(matrix[1][0]), safe_int(matrix[1][1])]
        ]

    except (TypeError, IndexError):
        return None


def extract_classification_report(data):
    """
    Extract the classification report.
    """

    if not isinstance(data, dict):
        return None

    report = data.get(
        "classification_report",
        data.get("report", data)
    )

    if not isinstance(report, dict):
        return None

    return report


def extract_roc_curve(data):
    """
    Extract false-positive and true-positive rates.
    """

    if not isinstance(data, dict):
        return None

    fpr = data.get("fpr")
    tpr = data.get("tpr")

    if not isinstance(fpr, list) or not isinstance(tpr, list):
        return None

    if len(fpr) != len(tpr):
        return None

    return {
        "fpr": fpr,
        "tpr": tpr
    }


def extract_evaluation_metrics(data, defaults):
    """
    Extract evaluation metrics.
    """

    if not isinstance(data, dict):
        data = {}

    return extract_model_metrics(data, defaults)


def get_evaluation_dataset_information():
    """
    Return dataset split information for evaluation pages.
    """

    preprocessing = get_preprocessing_information()

    return {
        "total_images": preprocessing["total_images"],
        "train_images": preprocessing["train_images"],
        "validation_images": preprocessing["validation_images"],
        "test_images": preprocessing["test_images"]
    }


def get_model_evaluation_information(model_name):
    """
    Collect all available evaluation information for one model.
    """

    common = request.args.get("basis") == "common" if has_request_context() else False
    artifacts = get_evaluation_artifacts(model_name)
    if common:
        directory = COMMON_TEST_DIR / model_name
        raw = load_json_file(directory / "metrics.json", {})
        artifacts = {"metrics": raw, "confusion_matrix": raw,
                     "classification_report": {"classification_report": raw.get("classification_report")} if raw else {},
                     "roc_curve": load_json_file(directory / "curves.json", {})}
    raw = artifacts["metrics"]
    if model_name in MODERN_MODELS or common:
        artifacts["metrics"] = {**raw, "metric_unit": "percentage"} if raw else {}

    metrics = extract_evaluation_metrics(
        artifacts["metrics"],
        dict.fromkeys(DEFAULT_MODEL_INFO[model_name], None) if common else DEFAULT_MODEL_INFO[model_name]
    )

    confusion_matrix = extract_confusion_matrix(
        artifacts["confusion_matrix"] or artifacts["metrics"]
    )

    classification_report = extract_classification_report(
        artifacts["classification_report"] or {"classification_report": artifacts["metrics"].get("classification_report")}
    )

    roc_curve = extract_roc_curve(
        artifacts["roc_curve"]
    )

    return {
        "available": bool(
            artifacts["metrics"]
            or artifacts["confusion_matrix"]
            or artifacts["classification_report"]
            or artifacts["roc_curve"]
        ),

        "model": model_name,
        "model_name": MODEL_NAMES[model_name],

        "metrics": metrics,

        "accuracy": metrics["accuracy"],
        "precision": metrics["precision"],
        "recall": metrics["recall"],
        "f1_score": metrics["f1_score"],
        "roc_auc": metrics["roc_auc"],

        "confusion_matrix": confusion_matrix,
        "classification_report": classification_report,
        "roc_curve": roc_curve,

        "evaluation_basis": "common_test" if common else "original_test",
        "dataset": {**get_evaluation_dataset_information(),
                    "train_images": 2754 if model_name in MODERN_MODELS else 19290,
                    "validation_images": 1376 if model_name in MODERN_MODELS else 4134,
                    "test_images": 1376 if common or model_name in MODERN_MODELS else 4134}
    }


# ==========================================================
# 14. TRAINING LOG HELPERS
# ==========================================================

def read_training_log(model_name):
    """
    Read the current training log.
    """

    log_file = MODEL_LOG_FILES[model_name]

    if not log_file.exists():
        return ""

    try:
        return log_file.read_text(
            encoding="utf-8",
            errors="replace"
        )

    except OSError:
        return ""


def get_training_status_information():
    """
    Return the current training process information.
    """

    with training_lock:

        process = training_job["process"]
        model_name = training_job["model"]
        start_time = training_job["start_time"]
        stop_requested = training_job["stop_requested"]

    if process is None:

        return {
            "running": False,
            "status": "idle",
            "model": None,
            "model_name": None,
            "epoch": 0,
            "total_epochs": 0,
            "progress": 0,
            "elapsed_time": 0,
            "log": ""
        }

    return_code = process.poll()

    if model_name not in MODEL_NAMES:
        model_name = None

    if model_name is None:
        log_text = ""
    else:
        log_text = read_training_log(model_name)

    epoch_matches = re.findall(
        r"Epoch\s+(\d+)\s*/\s*(\d+)",
        log_text,
        flags=re.IGNORECASE
    )

    current_epoch = 0
    total_epochs = 0

    if epoch_matches:

        current_epoch = safe_int(epoch_matches[-1][0])
        total_epochs = safe_int(epoch_matches[-1][1])

    elapsed_time = 0

    if start_time is not None:
        elapsed_time = round(time.time() - start_time, 2)

    if return_code is None:
        status = "stopping" if stop_requested else "running"

    elif return_code == 0:
        status = "completed"

    else:
        status = "failed"

    progress = 0

    if total_epochs > 0:
        progress = round(
            (current_epoch / total_epochs) * 100,
            2
        )

    if status == "completed":
        progress = 100

    return {
        "running": return_code is None,
        "status": status,

        "model": model_name,
        "model_name": (
            MODEL_NAMES.get(model_name)
            if model_name else None
        ),

        "epoch": current_epoch,
        "total_epochs": total_epochs,
        "progress": progress,

        "elapsed_time": elapsed_time,

        "stop_requested": stop_requested,

        "log": log_text[-12000:]
    }


# ==========================================================
# 15. PREDICTION HELPERS
# ==========================================================

def allowed_image_file(filename):
    """
    Check whether the uploaded filename has an allowed extension.
    """

    if "." not in filename:
        return False

    extension = filename.rsplit(".", 1)[1].lower()

    return extension in ALLOWED_IMAGE_EXTENSIONS


def get_normalization_statistics():
    """
    Load the training-set normalization statistics.

    ANN and CNN must use the same training-set statistics
    that were used during their training.
    """

    if not NORMALIZATION_STATS_FILE.exists():

        raise FileNotFoundError(
            "Normalization statistics were not found at "
            "results/preprocessing/normalization_stats.json. "
            "Please ensure preprocessing has generated this file."
        )

    statistics = load_json_file(
        NORMALIZATION_STATS_FILE,
        None
    )

    if not isinstance(statistics, dict):

        raise ValueError(
            "The normalization statistics JSON file is invalid."
        )

    mean = first_available_value(
        statistics,
        ["mean", "channel_mean", "image_mean"]
    )

    std = first_available_value(
        statistics,
        ["std", "standard_deviation", "channel_std", "image_std"]
    )

    if not isinstance(mean, (list, tuple)):
        raise ValueError(
            "The normalization file does not contain a valid mean list."
        )

    if not isinstance(std, (list, tuple)):
        raise ValueError(
            "The normalization file does not contain a valid standard deviation list."
        )

    if len(mean) != 3 or len(std) != 3:

        raise ValueError(
            "Normalization mean and standard deviation must each "
            "contain exactly three RGB values."
        )

    mean = [safe_float(value, float("nan")) for value in mean]
    std = [safe_float(value, float("nan")) for value in std]

    if not all(math.isfinite(value) for value in mean + std):

        raise ValueError(
            "Normalization statistics contain invalid numeric values."
        )

    if any(value <= 0 for value in std):

        raise ValueError(
            "Normalization standard deviation values must be greater than zero."
        )

    return mean, std


def get_model_normalization(model_name):
    """
    Return the normalization values used by each model.
    """

    if model_name in {"resnet18", *MODERN_MODELS}:

        # ImageNet normalization used by ResNet18.
        return (
            [0.485, 0.456, 0.406],
            [0.229, 0.224, 0.225]
        )

    # ANN and CNN use statistics calculated from the
    # training dataset during preprocessing.
    return get_normalization_statistics()


def load_prediction_model(model_name):
    """
    Load the selected model architecture and trained checkpoint.

    PyTorch is imported here rather than at application startup.
    """

    try:
        import torch

    except Exception as error:

        raise RuntimeError(
            "PyTorch could not be imported. The prediction feature "
            "requires a working PyTorch installation. "
            f"Original error: {error}"
        ) from error

    checkpoint_path = MODEL_CHECKPOINTS[model_name]

    if not checkpoint_path.exists():

        raise FileNotFoundError(
            f"The trained {MODEL_NAMES[model_name]} checkpoint "
            f"was not found: {checkpoint_path.relative_to(PROJECT_ROOT)}. "
            "Please train the model before using prediction."
        )

    # Import the existing project model definitions.
    try:

        if model_name == "ann":

            from src.ann_model import MalariaANN

            model = MalariaANN()

        elif model_name == "cnn":

            from src.cnn_model import MalariaCNN

            model = MalariaCNN()

        elif model_name == "resnet18":

            from src.resnet_model import MalariaResNet18

            model = MalariaResNet18(
                num_classes=2,
                pretrained=False,
                freeze_backbone=False
            )

        elif model_name == "efficientnet":
            from src.efficientnet_model import build_efficientnet_model
            model = build_efficientnet_model(pretrained=False, freeze_backbone=True, device="cpu")
        elif model_name == "convnext":
            from src.convnext_model import build_convnext_model
            model = build_convnext_model(pretrained=False, freeze_backbone=True, device="cpu")
        else:
            raise ValueError("Unsupported model selected.")

    except Exception as error:

        raise RuntimeError(
            f"Could not initialize the {MODEL_NAMES[model_name]} architecture. "
            f"Check the model definition in src/. Original error: {error}"
        ) from error

    # Load checkpoint on CPU.
    try:

        try:
            checkpoint = torch.load(
                checkpoint_path,
                map_location="cpu",
                weights_only=True
            )

        except TypeError:
            # Compatibility with PyTorch versions that do not
            # support the weights_only parameter.
            checkpoint = torch.load(
                checkpoint_path,
                map_location="cpu"
            )

    except Exception as error:

        raise RuntimeError(
            f"Could not load the {MODEL_NAMES[model_name]} checkpoint. "
            f"Original error: {error}"
        ) from error

    # ANN and CNN save checkpoint dictionaries.
    # ResNet18 may save a plain state dictionary.
    if isinstance(checkpoint, dict):

        if "model_state_dict" in checkpoint:

            state_dict = checkpoint["model_state_dict"]

        elif "state_dict" in checkpoint:

            state_dict = checkpoint["state_dict"]

        else:

            state_dict = checkpoint

    else:

        raise ValueError(
            "The model checkpoint does not contain a valid state dictionary."
        )

    # Remove DataParallel prefixes if present.
    if isinstance(state_dict, dict):

        cleaned_state_dict = {}

        for key, value in state_dict.items():

            if key.startswith("module."):
                key = key[7:]

            cleaned_state_dict[key] = value

        state_dict = cleaned_state_dict

    try:

        model.load_state_dict(state_dict)

    except Exception as error:

        raise RuntimeError(
            f"The saved checkpoint does not match the current "
            f"{MODEL_NAMES[model_name]} architecture. "
            f"Original error: {error}"
        ) from error

    model.eval()

    return model, torch


def preprocess_uploaded_image(image_bytes, model_name, torch):
    """
    Convert the uploaded image into the model's input tensor.

    This uses the same image dimensions and normalization
    configuration as the training pipeline.
    """

    import numpy as np
    from PIL import Image, ImageOps

    image_size = MODEL_IMAGE_SIZES[model_name]

    try:

        image = Image.open(io.BytesIO(image_bytes))

        image = ImageOps.exif_transpose(image)

        image = image.convert("RGB")

        image = image.resize(
            (image_size, image_size),
            Image.Resampling.BILINEAR
        )

    except Exception as error:

        raise ValueError(
            f"The uploaded file could not be read as an image: {error}"
        ) from error

    # Convert image pixels into a float tensor in the range [0, 1].
    image_array = np.asarray(
        image,
        dtype=np.float32
    ) / 255.0

    # Convert HWC to CHW.
    image_tensor = torch.from_numpy(
        image_array.transpose(2, 0, 1).copy()
    )

    # Apply model-specific normalization.
    mean, std = get_model_normalization(model_name)

    mean_tensor = torch.tensor(
        mean,
        dtype=torch.float32
    ).view(3, 1, 1)

    std_tensor = torch.tensor(
        std,
        dtype=torch.float32
    ).view(3, 1, 1)

    image_tensor = (
        image_tensor - mean_tensor
    ) / std_tensor

    # Add batch dimension.
    image_tensor = image_tensor.unsqueeze(0)

    return image_tensor


def predict_cell_image(image_bytes, model_name):
    """
    Perform malaria cell image classification.
    """

    model, torch = load_prediction_model(model_name)

    input_tensor = preprocess_uploaded_image(
        image_bytes,
        model_name,
        torch
    )

    try:

        with torch.inference_mode():

            outputs = model(input_tensor)

            # Support models that return multiple outputs.
            if isinstance(outputs, (tuple, list)):
                outputs = outputs[0]

            if not isinstance(outputs, torch.Tensor):

                raise ValueError(
                    "The model did not return a valid prediction tensor."
                )

            if outputs.ndim != 2 or outputs.shape[0] != 1:

                raise ValueError(
                    "The model returned an unexpected output shape."
                )

            if outputs.shape[1] != 2:

                raise ValueError(
                    "The model must return two class scores."
                )

            probabilities = torch.softmax(
                outputs,
                dim=1
            )[0]

            probabilities = probabilities.cpu().tolist()

    except Exception as error:

        raise RuntimeError(
            f"Prediction failed for {MODEL_NAMES[model_name]}. "
            f"Original error: {error}"
        ) from error

    parasitized_probability = float(probabilities[0]) * 100
    uninfected_probability = float(probabilities[1]) * 100

    predicted_index = int(
        probabilities.index(max(probabilities))
    )

    predicted_class = CLASS_NAMES[predicted_index]

    confidence = max(
        parasitized_probability,
        uninfected_probability
    )

    return {
        "predicted_class": predicted_class,

        "predicted_index": predicted_index,

        "confidence": round(confidence, 2),

        "parasitized_probability": round(
            parasitized_probability,
            2
        ),

        "uninfected_probability": round(
            uninfected_probability,
            2
        ),

        "model": model_name,

        "model_name": MODEL_NAMES[model_name],

        "image_size": MODEL_IMAGE_SIZES[model_name]
    }


# ==========================================================
# 16. DASHBOARD ROUTE
# ==========================================================

@app.route("/")
def dashboard():

    dataset_info = get_dataset_information()

    preprocessing_info = get_preprocessing_information()

    model_info = get_model_information()

    dataset = {
        **dataset_info,

        "total_images": safe_int(
            dataset_info.get("total_images"),
            27558
        ),

        "parasitized": safe_int(
            dataset_info.get("parasitized"),
            13779
        ),

        "uninfected": safe_int(
            dataset_info.get("uninfected"),
            13779
        )
    }

    models = get_dashboard_models(model_info)

    best_model = select_best_model(model_info)

    return render_template(
        "index.html",

        dataset=dataset,
        dataset_info=dataset_info,

        modern_preprocessing=load_json_file(PREPROCESSING_RESULTS_DIR / "modern_models_dataset_summary.json", {}),
        preprocessing_info=preprocessing_info,

        model_info=model_info,
        models=models,

        comparison_basis="common_test" if get_common_comparison() else "legacy_only_ranking",
        comparison_summary=get_common_comparison(),
        best_model=best_model,

        best_model_name=MODEL_NAMES[best_model],

        best_model_accuracy=model_info[best_model]["accuracy"]
    )


# ==========================================================
# 17. DATASET EXPLORATION ROUTE
# ==========================================================

@app.route("/dataset-exploration")
def dataset_exploration():

    dataset_info = get_dataset_information()

    return render_template(
        "dataset.html",
        dataset=dataset_info,
        dataset_info=dataset_info
    )


# ==========================================================
# 18. PREPROCESSING ROUTE
# ==========================================================

@app.route("/preprocessing")
def preprocessing():

    dataset_info = get_dataset_information()

    preprocessing_info = get_preprocessing_information()

    return render_template(
        "preprocessing.html",

        dataset=dataset_info,
        dataset_info=dataset_info,

        preprocessing=preprocessing_info,
        modern_preprocessing=load_json_file(PREPROCESSING_RESULTS_DIR / "modern_models_dataset_summary.json", {}),
        preprocessing_info=preprocessing_info
    )


# ==========================================================
# 19. MODEL ARCHITECTURE ROUTE
# ==========================================================

@app.route("/model-architecture")
def model_architecture():

    return render_template(
        "architecture.html",

        models=MODEL_NAMES,

        model_names=MODEL_NAMES,

        architecture_summaries={key: load_json_file(RESULTS_DIR / "architecture" / key / "architecture_summary.json", {}) for key in MODEL_NAMES},
        model_info=get_model_information()
    )


# ==========================================================
# 20. MODEL TRAINING PAGE
# ==========================================================

@app.route("/model-training")
def model_training():

    model_info = get_model_information()

    training_status = get_training_status_information()

    histories = {
        model: get_training_history(model)
        for model in MODEL_NAMES
    }

    return render_template(
        "model_training.html",

        models=MODEL_NAMES,
        model_names=MODEL_NAMES,

        model_info=model_info,

        histories=histories,

        training_status=training_status
    )


# ==========================================================
# 21. MODEL EVALUATION PAGE
# ==========================================================

@app.route("/model-evaluation")
def model_evaluation():

    model_info = get_model_information()

    return render_template(
        "model_evaluation.html",

        models=MODEL_NAMES,
        model_names=MODEL_NAMES,

        model_info=model_info,

        evaluation_dataset=get_evaluation_dataset_information()
    )


# ==========================================================
# 22. MODEL COMPARISON PAGE
# ==========================================================

@app.route("/model-comparison")
def model_comparison():

    model_info = get_model_information()

    models = get_dashboard_models(model_info)

    best_model = select_best_model(model_info)

    return render_template(
        "model_comparison.html",

        models=models,

        model_info=model_info,

        comparison_basis="common_test" if get_common_comparison() else "legacy_only_ranking",
        comparison_summary=get_common_comparison(),
        best_model=best_model,

        best_model_name=MODEL_NAMES[best_model],

        best_model_accuracy=model_info[best_model]["accuracy"]
    )


# ==========================================================
# 23. PREDICTION PAGE
# ==========================================================

@app.route("/prediction", methods=["GET", "POST"])
def prediction():

    result = None
    error = None

    uploaded_image = None
    uploaded_filename = None

    selected_model = "resnet18"

    if request.method == "POST":

        selected_model = normalize_model_name(
            request.form.get("model", "resnet18")
        )

        if selected_model is None:

            error = "Please select a valid model."

            selected_model = "resnet18"

        else:

            uploaded_file = request.files.get("image")

            if uploaded_file is None or not uploaded_file.filename:

                error = "Please select an image before generating a prediction."

            elif not allowed_image_file(uploaded_file.filename):

                error = "Invalid image format. Please upload JPG, JPEG or PNG."

            else:

                try:

                    image_bytes = uploaded_file.read()

                    if not image_bytes:

                        raise ValueError(
                            "The uploaded image is empty."
                        )

                    if len(image_bytes) > 10 * 1024 * 1024:

                        raise ValueError(
                            "The uploaded image exceeds the 10 MB limit."
                        )

                    # Validate that the uploaded file is a readable image.
                    from PIL import Image, ImageOps

                    try:

                        with Image.open(io.BytesIO(image_bytes)) as test_image:
                            test_image.verify()

                    except Exception as image_error:

                        raise ValueError(
                            "The uploaded file is not a valid image."
                        ) from image_error

                    # Generate a safe unique filename.
                    original_filename = secure_filename(
                        uploaded_file.filename
                    )

                    extension = (
                        original_filename.rsplit(".", 1)[1].lower()
                    )

                    unique_filename = (
                        f"{uuid.uuid4().hex}.{extension}"
                    )

                    saved_image_path = (
                        UPLOAD_FOLDER / unique_filename
                    )

                    saved_image_path.write_bytes(image_bytes)

                    uploaded_image = url_for(
                        "static",
                        filename=f"uploads/{unique_filename}"
                    )

                    uploaded_filename = original_filename

                    result = predict_cell_image(
                        image_bytes,
                        selected_model
                    )

                except Exception as prediction_error:

                    error = str(prediction_error)

    return render_template(
        "prediction.html",

        result=result,

        error=error,

        models=MODEL_NAMES,
        model_names=MODEL_NAMES,
        selected_model=selected_model,

        uploaded_image=uploaded_image,

        uploaded_filename=uploaded_filename
    )


# ==========================================================
# 24. TRAINING HISTORY API
# ==========================================================

@app.route("/api/model-training/history/<model>")
def model_training_history(model):

    model_name = normalize_model_name(model)

    if model_name is None:

        return jsonify({
            "success": False,
            "error": "Invalid model name."
        }), 400

    details = get_training_history_details(model_name)

    return jsonify({
        "success": True,
        "model": model_name,
        "model_name": MODEL_NAMES[model_name],
        "config": details["config"],
        "epochs": details["epochs"],
        # Keep "history" for compatibility with older frontend code.
        "history": details["epochs"]
    })


# ==========================================================
# 25. START MODEL TRAINING API
# ==========================================================

@app.route("/api/model-training/start", methods=["POST"])
def start_model_training():

    data = request.get_json(silent=True) or {}

    model_name = normalize_model_name(
        data.get("model", "")
    )

    if model_name is None:

        return jsonify({
            "success": False,
            "error": "Invalid model selected."
        }), 400

    training_script = TRAINING_SCRIPTS[model_name]
    if model_name == "resnet18" and not training_script.exists():
        training_script = SRC_DIR / "train_resnet18.py"

    if not training_script.exists():

        return jsonify({
            "success": False,

            "error": (
                f"Training script not found: "
                f"{training_script.relative_to(PROJECT_ROOT)}"
            )
        }), 404

    with training_lock:

        current_process = training_job["process"]

        if (
            current_process is not None
            and current_process.poll() is None
        ):

            return jsonify({
                "success": False,
                "error": "Another model is already training."
            }), 409

        log_file = MODEL_LOG_FILES[model_name]

        log_file.parent.mkdir(
            parents=True,
            exist_ok=True
        )

        try:

            log_handle = log_file.open(
                "w",
                encoding="utf-8"
            )

            process = subprocess.Popen(
                [
                    sys.executable,
                    "-u",
                    str(training_script)
                ],

                cwd=str(PROJECT_ROOT),

                stdout=log_handle,
                stderr=subprocess.STDOUT,

                text=True,

                creationflags=(
                    subprocess.CREATE_NO_WINDOW
                    if sys.platform == "win32"
                    else 0
                )
            )

            process._training_log_handle = log_handle

            training_job["process"] = process
            training_job["model"] = model_name
            training_job["log_file"] = log_file
            training_job["start_time"] = time.time()
            training_job["stop_requested"] = False

        except OSError as error:

            return jsonify({
                "success": False,
                "error": str(error)
            }), 500

    return jsonify({
        "success": True,

        "message": (
            f"{MODEL_NAMES[model_name]} training started."
        ),

        "model": model_name
    })


# ==========================================================
# 26. TRAINING STATUS API
# ==========================================================

@app.route("/api/model-training/status")
def model_training_status():

    return jsonify(
        get_training_status_information()
    )


# ==========================================================
# 27. STOP MODEL TRAINING API
# ==========================================================

@app.route("/api/model-training/stop", methods=["POST"])
def stop_model_training():

    with training_lock:

        process = training_job["process"]

        if process is None or process.poll() is not None:

            return jsonify({
                "success": False,
                "error": "No active training process."
            }), 400

        training_job["stop_requested"] = True

        try:

            process.terminate()

        except OSError as error:

            return jsonify({
                "success": False,
                "error": str(error)
            }), 500

    return jsonify({
        "success": True,
        "message": "Training stop request sent."
    })


# ==========================================================
# 28. MODEL EVALUATION API
# ==========================================================

@app.route("/api/model-evaluation/<model>")
def model_evaluation_api(model):

    model_name = normalize_model_name(model)

    if model_name is None:

        return jsonify({
            "success": False,
            "error": "Invalid model name."
        }), 400

    evaluation_information = get_model_evaluation_information(
        model_name
    )

    return jsonify(evaluation_information)


# ==========================================================
# 29. DATASET IMAGE ASSET ROUTE
# ==========================================================

@app.route("/dataset-asset/<filename>")
def dataset_asset(filename):

    allowed_files = {
        "class_distribution.png",
        "image_dimensions.png",
        "image_formats.png",
        "sample_images.png",
        "dataset_distribution.png"
    }

    if filename not in allowed_files:
        abort(404)

    return send_from_directory(
        DATASET_RESULTS_DIR,
        filename
    )


# ==========================================================
# 30. MODEL COMPARISON CHART ROUTE
# ==========================================================

@app.route("/comparison-chart/<filename>")
def comparison_chart(filename):

    allowed_files = {
        "model_accuracy_comparison.png",
        "model_metrics_comparison.png",
        "model_comparison.png",
        "accuracy_comparison.png",
        "precision_recall_comparison.png"
    }

    if filename not in allowed_files:
        abort(404)

    return send_from_directory(
        COMPARISON_RESULTS_DIR,
        filename
    )


@app.context_processor
def model_context():
    return {"registered_models": MODEL_NAMES,
            "checkpoint_availability": {key: path.is_file() for key, path in MODEL_CHECKPOINTS.items()}}


@app.route("/api/model-comparison")
def five_model_comparison_api():
    data = get_common_comparison()
    return jsonify({"available": bool(data), "comparison": data,
                    "models": get_model_information()})


@app.route("/api/model-architecture/<model>")
def architecture_api(model):
    key = normalize_model_name(model)
    if key is None:
        abort(404)
    data = load_json_file(RESULTS_DIR / "architecture" / key / "architecture_summary.json", {})
    return jsonify({"model": key, "available": bool(data), "architecture": data})


@app.route("/five-model-chart/<filename>")
def five_model_chart(filename):
    if not filename.lower().endswith(".png"):
        abort(404)
    return send_from_directory(FIVE_MODELS_DIR, filename)


@app.route("/model-result-chart/<section>/<model>/<filename>")
def model_result_chart(section, model, filename):
    key = normalize_model_name(model)
    roots = {"training": TRAINING_RESULTS_DIR, "evaluation": EVALUATION_RESULTS_DIR,
             "architecture": RESULTS_DIR / "architecture"}
    if key is None or section not in roots or not filename.lower().endswith(".png"):
        abort(404)
    return send_from_directory(roots[section] / key, filename)


# ==========================================================
# 31. HEALTH CHECK ROUTE
# ==========================================================

@app.route("/health")
def health():

    return jsonify({
        "status": "healthy",

        "application": "Malaria Cell Recognition System",

        "python_version": sys.version,

        "project_directory": str(PROJECT_ROOT),

        "models": list(MODEL_NAMES.keys()),

        "prediction_enabled": True
    })


# ==========================================================
# 32. FILE SIZE ERROR HANDLER
# ==========================================================

@app.errorhandler(413)
def file_too_large(error):

    if request.path == "/prediction":

        return render_template(
            "prediction.html",

            result=None,

            error="The uploaded image exceeds the maximum allowed size of 10 MB.",

            selected_model=normalize_model_name(
                request.form.get("model", "resnet18")
            ) or "resnet18",

            uploaded_image=None,

            uploaded_filename=None
        ), 413

    return jsonify({
        "success": False,
        "error": "Uploaded file is too large."
    }), 413


# ==========================================================
# 33. APPLICATION ENTRY POINT
# ==========================================================

if __name__ == "__main__":

    print("=" * 60)
    print("       MALARIA CELL RECOGNITION SYSTEM")
    print("=" * 60)

    print(f"Project directory: {PROJECT_ROOT}")

    print("Starting Flask application...")

    print("Open your browser at:")
    print("http://127.0.0.1:5000")

    print("Prediction page:")
    print("http://127.0.0.1:5000/prediction")

    print("=" * 60)

    app.run(
        host="127.0.0.1",
        port=5000,
        debug=True,
        use_reloader=False
    )
