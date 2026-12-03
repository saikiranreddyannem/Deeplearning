import torch

print("PyTorch Version:", torch.__version__)
print("CPU Available:", torch.backends.cpu.get_cpu_capability())

# Create a tensor
a = torch.tensor([10, 20, 30])
b = torch.tensor([1, 2, 3])

# Addition
result = a + b

print("Tensor A:", a)
print("Tensor B:", b)
print("Addition:", result)

# Check device
print("Device:", result.device)

print("\nPyTorch working successfully!")