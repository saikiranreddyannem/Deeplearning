import os

dataset_path = r"C:\Users\saiki\Desktop\Malariacellrecognition\cell_images"

for category in ["Parasitized", "Uninfected"]:

    folder = os.path.join(dataset_path, category)

    images = [
        f for f in os.listdir(folder)
        if f.lower().endswith((".png", ".jpg", ".jpeg"))
    ]

    print(category, ":", len(images), "images")