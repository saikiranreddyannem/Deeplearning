import torch

# 1. Device configuration (uses GPU if available, otherwise CPU)
device = "cuda" if torch.cuda.is_available() else "cpu"
print(f"Using device: {device}")

# 2. Creating tensors
x = torch.tensor([[1.0, 2.0], [3.0, 4.0]], device=device)
y = torch.ones((2, 2), device=device)

# 3. Basic operations
addition = x + y
matrix_mul = torch.matmul(x, y)

print("Matrix Multiplication:\n", matrix_mul)

