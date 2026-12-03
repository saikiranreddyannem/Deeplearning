
import cv2
import numpy as np
import matplotlib.pyplot as plt
import tensorflow as tf

# ==========================================
# 1. LOAD JPG IMAGE
# ==========================================

image_path = "ironman.jpg"

image = cv2.imread(image_path)

if image is None:
    raise FileNotFoundError(
        "Image not found! Check the image path."
    )

# Convert BGR to RGB
image = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)

# Resize image
image = cv2.resize(image, (256, 256))

# ==========================================
# 2. IMAGE AUGMENTATION FUNCTIONS
# ==========================================

# Rotation
def rotate_image(img, angle=30):
    h, w = img.shape[:2]
    center = (w // 2, h // 2)

    matrix = cv2.getRotationMatrix2D(
        center, angle, 1.0
    )

    return cv2.warpAffine(
        img, matrix, (w, h)
    )


# Horizontal Flip
def horizontal_flip(img):
    return cv2.flip(img, 1)


# Vertical Flip
def vertical_flip(img):
    return cv2.flip(img, 0)


# Zoom
def zoom_image(img, zoom_factor=1.3):
    h, w = img.shape[:2]

    new_w = int(w / zoom_factor)
    new_h = int(h / zoom_factor)

    x = (w - new_w) // 2
    y = (h - new_h) // 2

    cropped = img[
        y:y + new_h,
        x:x + new_w
    ]

    return cv2.resize(cropped, (w, h))


# Brightness Adjustment
def adjust_brightness(img, value=50):
    return cv2.convertScaleAbs(
        img, alpha=1.0, beta=value
    )


# Contrast Adjustment
def adjust_contrast(img, alpha=1.5):
    return cv2.convertScaleAbs(
        img, alpha=alpha, beta=0
    )


# Hue Adjustment
def adjust_hue(img, value=20):
    hsv = cv2.cvtColor(
        img, cv2.COLOR_RGB2HSV
    )

    hsv = hsv.astype(np.int16)

    hsv[:, :, 0] = (
        hsv[:, :, 0] + value
    ) % 180

    hsv = hsv.astype(np.uint8)

    return cv2.cvtColor(
        hsv, cv2.COLOR_HSV2RGB
    )


# Saturation Adjustment
def adjust_saturation(img, value=1.8):
    hsv = cv2.cvtColor(
        img, cv2.COLOR_RGB2HSV
    )

    hsv[:, :, 1] = np.clip(
        hsv[:, :, 1].astype(np.float32) * value,
        0, 255
    ).astype(np.uint8)

    return cv2.cvtColor(
        hsv, cv2.COLOR_HSV2RGB
    )


# Color Jitter
def color_jitter(img):
    result = img.astype(np.float32)

    # Random brightness
    brightness = np.random.uniform(-30, 30)
    result += brightness

    # Random contrast
    contrast = np.random.uniform(0.7, 1.5)
    mean = np.mean(result, axis=(0, 1), keepdims=True)
    result = (result - mean) * contrast + mean

    # Random saturation
    result = np.clip(result, 0, 255).astype(np.uint8)

    hsv = cv2.cvtColor(
        result, cv2.COLOR_RGB2HSV
    ).astype(np.float32)

    saturation = np.random.uniform(0.5, 1.8)
    hsv[:, :, 1] *= saturation

    hsv[:, :, 1] = np.clip(
        hsv[:, :, 1], 0, 255
    )

    # Random hue
    hue = np.random.uniform(-15, 15)
    hsv[:, :, 0] = (
        hsv[:, :, 0] + hue
    ) % 180

    hsv = hsv.astype(np.uint8)

    return cv2.cvtColor(
        hsv, cv2.COLOR_HSV2RGB
    )


# Width Shift
def width_shift(img, shift=40):
    matrix = np.float32([
        [1, 0, shift],
        [0, 1, 0]
    ])

    h, w = img.shape[:2]

    return cv2.warpAffine(
        img, matrix, (w, h)
    )


# Height Shift
def height_shift(img, shift=40):
    matrix = np.float32([
        [1, 0, 0],
        [0, 1, shift]
    ])

    h, w = img.shape[:2]

    return cv2.warpAffine(
        img, matrix, (w, h)
    )


# Shearing
def shear_image(img, shear=0.2):
    h, w = img.shape[:2]

    matrix = np.float32([
        [1, shear, 0],
        [0, 1, 0]
    ])

    return cv2.warpAffine(
        img, matrix, (w, h)
    )


# ==========================================
# 3. APPLY DATA AUGMENTATION
# ==========================================

augmented_images = [
    ("Original Image", image),

    ("Rotation", rotate_image(image, 30)),

    ("Horizontal Flip", horizontal_flip(image)),

    ("Vertical Flip", vertical_flip(image)),

    ("Zoom", zoom_image(image, 1.3)),

    ("Brightness", adjust_brightness(image, 50)),

    ("Contrast", adjust_contrast(image, 1.5)),

    ("Hue", adjust_hue(image, 20)),

    ("Saturation", adjust_saturation(image, 1.8)),

    ("Color Jitter", color_jitter(image)),

    ("Width Shift", width_shift(image, 40)),

    ("Height Shift", height_shift(image, 40)),

    ("Shearing", shear_image(image, 0.2))
]


# ==========================================
# 4. DISPLAY ORIGINAL AND AUGMENTED IMAGES
# ==========================================

plt.figure(figsize=(16, 18))

for i, (title, img) in enumerate(augmented_images):

    plt.subplot(4, 4, i + 1)

    plt.imshow(img)

    plt.title(title, fontsize=11)

    plt.axis("off")

plt.suptitle(
    "DEEP LEARNING - IMAGE DATA AUGMENTATION",
    fontsize=18,
    fontweight="bold"
)

plt.tight_layout()

plt.show()


# ==========================================
# 5. SAVE AUGMENTED IMAGES
# ==========================================

for i, (title, img) in enumerate(augmented_images):

    filename = (
        title.lower().replace(" ", "_") + ".jpg"
    )

    # Convert RGB to BGR before saving
    img_bgr = cv2.cvtColor(
        img, cv2.COLOR_RGB2BGR
    )

    cv2.imwrite(
        filename, img_bgr
    )

print("\nData Augmentation Completed Successfully!")

print("All augmented images have been saved.")
