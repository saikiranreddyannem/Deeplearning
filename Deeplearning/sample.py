import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

print("NumPy version:", np.__version__)
print("Pandas version:", pd.__version__)
print("Matplotlib version:", plt.matplotlib.__version__)

# NumPy test
arr = np.array([10, 20, 30, 40, 50])
print("\nNumPy array:", arr)
print("Mean:", np.mean(arr))

# Pandas test
data = {
    "Name": ["A", "B", "C"],
    "Marks": [85, 90, 95]
}

df = pd.DataFrame(data)
print("\nPandas DataFrame:")
print(df)

# Matplotlib test
plt.plot([1, 2, 3, 4], [10, 20, 30, 40])
plt.title("Basic Visualization Test")
plt.xlabel("X-axis")
plt.ylabel("Y-axis")
plt.show()

print("\nAll basic libraries tested successfully!")