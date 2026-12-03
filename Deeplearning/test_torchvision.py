import torch
import torchvision

print("PyTorch version:", torch.__version__)
print("Torchvision version:", torchvision.__version__)

# Check CPU execution
print("CUDA available:", torch.cuda.is_available())

# Perform tensor computation
a = torch.tensor([1, 2, 3])
b = torch.tensor([4, 5, 6])

print("Addition:", a + b)
print("Execution device:", (a + b).device)

print("\nPyTorch and Torchvision working successfully!")