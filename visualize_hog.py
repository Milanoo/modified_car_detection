
import cv2
import matplotlib.pyplot as plt

from pathlib import Path
from skimage.feature import hog
from skimage import exposure


# Select one car image
IMAGE_PATH = Path("dataset/car")

extensions = {".jpg", ".jpeg", ".png", ".bmp", ".webp"}

images = [
    p for p in IMAGE_PATH.rglob("*")
    if p.is_file() and p.suffix.lower() in extensions
]

if not images:
    raise ValueError("No car images found.")

image_path = images[0]

print("Selected image:", image_path)


# ----------------------------------
# 1. Load original image
# ----------------------------------

image = cv2.imread(str(image_path))

if image is None:
    raise ValueError("Cannot read image.")

# OpenCV uses BGR; Matplotlib expects RGB
image_rgb = cv2.cvtColor(
    image,
    cv2.COLOR_BGR2RGB
)


# ----------------------------------
# 2. Resize image
# ----------------------------------

resized = cv2.resize(image, (128, 128))


# ----------------------------------
# 3. Convert to grayscale
# ----------------------------------

gray = cv2.cvtColor(
    resized,
    cv2.COLOR_BGR2GRAY
)


# ----------------------------------
# 4. Extract HOG features
# ----------------------------------

features, hog_image = hog(
    gray,
    orientations=9,
    pixels_per_cell=(8, 8),
    cells_per_block=(2, 2),
    block_norm="L2-Hys",
    visualize=True,
    feature_vector=True
)

# Improve visualization contrast
hog_image = exposure.rescale_intensity(
    hog_image,
    in_range=(0, 10)
)


# ----------------------------------
# 5. Display intermediate results
# ----------------------------------

plt.figure(figsize=(14, 5))

plt.subplot(1, 3, 1)
plt.imshow(image_rgb)
plt.title("1. Original Image")
plt.axis("off")

plt.subplot(1, 3, 2)
plt.imshow(gray, cmap="gray")
plt.title("2. Grayscale Image")
plt.axis("off")

plt.subplot(1, 3, 3)
plt.imshow(hog_image, cmap="gray")
plt.title("3. HOG Visualization")
plt.axis("off")

plt.tight_layout()
plt.show()


# ----------------------------------
# 6. Display feature information
# ----------------------------------

print("\nHOG FEATURE INFORMATION")
print("--------------------------")

print("Image size:", gray.shape)
print("Feature vector size:", features.shape)
print("First 20 values:")
print(features[:20])
