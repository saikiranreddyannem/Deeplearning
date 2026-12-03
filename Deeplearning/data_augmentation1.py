import os
import torch
import torchvision.transforms as transforms
from torchvision.utils import save_image
from PIL import Image
import matplotlib.pyplot as plt

# 1. IMAGE PATH
image_path = r"ironman.jpg"

# 2. OUTPUT FOLDER
output_folder = "rotation_images"
os.makedirs(output_folder, exist_ok=True)

# 3. LOAD ORIGINAL IMAGE
image = Image.open(image_path).convert("RGB")

# 4. APPLY ONLY ROTATION
augmentation = transforms.Compose([
    transforms.Resize((224, 224)),
    transforms.RandomRotation(degrees=50),
    transforms.ToTensor()
])

# 5. GENERATE AUGMENTED IMAGES
num_images = 7
augmented_images = []

for i in range(num_images):

    augmented_image = augmentation(image)
    augmented_images.append(augmented_image)

    save_path = os.path.join(
        output_folder,
        f"rotation_{i+1}.jpg"
    )

    save_image(augmented_image, save_path)

    print("Saved:", save_path)

# 6. DISPLAY ORIGINAL IMAGE
plt.figure(figsize=(15, 8))

plt.subplot(3, 4, 1)
plt.imshow(image.resize((224, 224)))
plt.title("Original Image")
plt.axis("off")

# 7. DISPLAY ROTATED IMAGES
for i, img in enumerate(augmented_images):

    plt.subplot(3, 4, i + 2)
    plt.imshow(img.permute(1, 2, 0))
    plt.title(f"Rotation {i+1}")
    plt.axis("off")

plt.tight_layout()
plt.show()

print("Rotation Data Augmentation Completed!")