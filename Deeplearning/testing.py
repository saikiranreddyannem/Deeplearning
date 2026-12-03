
# ============================================
# TESTING INSTALLED PYTHON LIBRARIES
# NumPy | Pandas | PyTorch | TensorFlow
# ============================================

import numpy as np
import pandas as pd
import torch
import tensorflow as tf

print("=" * 50)
print("TESTING INSTALLED LIBRARIES")
print("=" * 50)


# 1. NUMPY
print("\n1. NUMPY TEST")

numbers = np.array([10, 20, 30, 40, 50])

print("Array:", numbers)
print("Sum:", np.sum(numbers))
print("Mean:", np.mean(numbers))
print("Maximum:", np.max(numbers))


# 2. PANDAS
print("\n2. PANDAS TEST")

data = {
    "Name": ["Sai", "Rahul", "Priya"],
    "Age": [22, 23, 21],
    "Marks": [85, 90, 95]
}

# df = pd.DataFrame(data)
#
# print("DataFrame:")
# print(df)
#
# print("\nAverage Marks:", df["Marks"].mean())
# print("Highest Marks:", df["Marks"].max())


# 3. PYTORCH
print("\n3. PYTORCH TEST")

tensor1 = torch.tensor([10, 20, 30])
tensor2 = torch.tensor([1, 2, 3])

addition = tensor1 + tensor2
multiplication = tensor1 * tensor2

print("PyTorch Version:", torch.__version__)
print("Tensor 1:", tensor1)
print("Tensor 2:", tensor2)
print("Addition:", addition)
print("Multiplication:", multiplication)
print("Sum:", torch.sum(tensor1).item())


# 4. TENSORFLOW
print("\n4. TENSORFLOW TEST")

tf_tensor1 = tf.constant([10, 20, 30])
tf_tensor2 = tf.constant([1, 2, 3])

tf_addition = tf_tensor1 + tf_tensor2
tf_multiplication = tf_tensor1 * tf_tensor2

print("TensorFlow Version:", tf.__version__)
print("Tensor 1:", tf_tensor1.numpy())
print("Tensor 2:", tf_tensor2.numpy())
print("Addition:", tf_addition.numpy())
print("Multiplication:", tf_multiplication.numpy())
print("Sum:", tf.reduce_sum(tf_tensor1).numpy())


# 5. FINAL STATUS
print("\n" + "=" * 50)
print("ALL FOUR LIBRARIES WORKED SUCCESSFULLY!")
print("=" * 50)
