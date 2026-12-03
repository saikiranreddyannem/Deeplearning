
from pathlib import Path
from model_runner import run_model

# test_runner.py is inside Deeplearning/DeepLearning_Web
WEB_DIR = Path(__file__).resolve().parent
DEEPLearning_DIR = WEB_DIR.parent

script_path = (
    DEEPLearning_DIR
    / "Perceptron"
    / "perceptron_or.py"
)

plot_path = (
    WEB_DIR
    / "static"
    / "images"
    / "perceptron_or_decision_boundary.png"
)

print("Python program:", script_path)
print("Plot destination:", plot_path)

result = run_model(
    script_path=script_path,
    plot_path=plot_path,
    model_type="perceptron"
)

print("\nMODEL EXECUTION SUCCESSFUL")
print("---------------------------")
print("Accuracy:", result["accuracy"])
print("Epochs:", result["epochs_completed"])
print("Graph available:", result["plot_available"])
print("Graph path:", plot_path)

print("\nPredictions:")
for row in result["rows"]:
    print(row)
