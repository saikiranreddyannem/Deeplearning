import pandas as pd

print("Pandas imported successfully!")
print("Pandas version:", pd.__version__)

data = {
    "Model": ["ANN", "CNN", "ResNet18"],
    "Accuracy": [85, 92, 95]
}

df = pd.DataFrame(data)

print(df)