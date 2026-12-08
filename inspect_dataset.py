
from pathlib import Path
from PIL import Image
import matplotlib.pyplot as plt

# Dataset location
CAR_FOLDER = Path("dataset/car")

# Supported image formats
EXTENSIONS = {
    ".jpg", ".jpeg", ".png", ".bmp", ".webp"
}


def get_images(folder):

    return [
        path
        for path in folder.rglob("*")
        if path.is_file()
        and path.suffix.lower() in EXTENSIONS
    ]


# ----------------------------------
# 1. Count images
# ----------------------------------

print("DATASET INSPECTION")
print("--------------------------")

if not CAR_FOLDER.exists():
    raise FileNotFoundError(
        "dataset/car folder does not exist."
    )

total_images = 0

for folder in sorted(CAR_FOLDER.iterdir()):

    if folder.is_dir():

        images = get_images(folder)

        print(
            f"{folder.name}: {len(images)} images"
        )

        total_images += len(images)

print("--------------------------")
print("Total car images:", total_images)


# ----------------------------------
# 2. Display sample images
# ----------------------------------

all_images = get_images(CAR_FOLDER)

if not all_images:
    raise ValueError("No images found.")

sample_images = all_images[:12]

plt.figure(figsize=(12, 8))

for index, image_path in enumerate(sample_images):

    image = Image.open(image_path).convert("RGB")

    plt.subplot(3, 4, index + 1)

    plt.imshow(image)

    plt.title(image_path.parent.name)

    plt.axis("off")

plt.suptitle("Sample Car Images from Kaggle Dataset")

plt.tight_layout()

plt.show()
