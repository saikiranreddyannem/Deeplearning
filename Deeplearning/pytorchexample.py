import torch
import numpy as np

"""data = [[1, 2],[3, 4]]
print(data)
x_data = torch.tensor(data)
print(x_data)

np_array = np.array(data)
print(np_array)
x_np = torch.from_numpy(np_array)
print(x_np)

tensor = torch.rand(3,4)

print(tensor)
print(f"Shape of tensor: {tensor.shape}")
print(f"Datatype of tensor: {tensor.dtype}")
print(f"Device tensor is stored on: {tensor.device}")

#tensor = tensor.to("cuda")

tensor = torch.rand(4, 4)
print(tensor)
print(f"First row: {tensor[0]}")
print(f"First column: {tensor[:, 0]}")
print(f"Last column: {tensor[..., -1]}")
tensor[:,2] = 0
print(tensor)

a = torch.tensor([1, 2, 3])
b = torch.tensor([4, 5, 6])
c = a + b  # Result: tensor([5, 7, 9])
print(c)

a = torch.tensor([[1, 2], [3, 4]])
b = torch.tensor([[5, 6], [7, 8]])
c = a * b  # Element-wise multiplication
print(c)

a = torch.tensor([[1, 2], [3, 4]])
b = torch.tensor([[5, 6], [7, 8]])
c = torch.matmul(a, b)  # Matrix multiplication
print(c)"""

tensor = torch.rand(3,4)
z1 = tensor * tensor
print(z1)

z2 = tensor.mul(tensor)
print(z2)
