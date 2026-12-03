
import os
import hashlib

base_path = r"C:\Users\saiki\Desktop\Malariacellrecognition\cell_images"

folders = [
    os.path.join(base_path, "cell_images"),
    base_path
]

def get_file_hash(file_path):
    sha256 = hashlib.sha256()

    with open(file_path, "rb") as f:
        for chunk in iter(lambda: f.read(4096), b""):
            sha256.update(chunk)

    return sha256.hexdigest()


for class_name in ["Parasitized", "Uninfected"]:

    print(f"\nChecking {class_name}")

    folder1 = os.path.join(folders[0], class_name)
    folder2 = os.path.join(folders[1], class_name)

    files1 = sorted(os.listdir(folder1))
    files2 = sorted(os.listdir(folder2))

    print("Copy 1:", len(files1))
    print("Copy 2:", len(files2))

    if files1 != files2:
        print("Filenames differ")
        continue

    identical = True

    for filename in files1:
        hash1 = get_file_hash(os.path.join(folder1, filename))
        hash2 = get_file_hash(os.path.join(folder2, filename))

        if hash1 != hash2:
            identical = False
            print("Different image:", filename)
            break

    if identical:
        print("Both folders contain identical images.")
    else:
        print("The folders contain different image content.")
