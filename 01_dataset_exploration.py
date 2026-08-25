# ============================================================
# COVID-19 CHEST X-RAY DATASET EXPLORATION
# ============================================================


# ------------------------------------------------------------
# 1. IMPORT LIBRARIES
# ------------------------------------------------------------

import os
import random
import matplotlib.pyplot as plt
from PIL import Image


# ------------------------------------------------------------
# 2. DATASET PATH
# ------------------------------------------------------------

DATASET_PATH = "Covid19-dataset"


# ------------------------------------------------------------
# 3. DEFINE THE CLASSES
# ------------------------------------------------------------

CLASSES = [
    "Covid",
    "Normal",
    "Viral Pneumonia"
]


# ------------------------------------------------------------
# 4. COUNT IMAGES IN EACH CLASS
# ------------------------------------------------------------

def count_images(folder_path):

    if not os.path.exists(folder_path):
        return 0

    return len([
        file for file in os.listdir(folder_path)
        if file.lower().endswith((".png", ".jpg", ".jpeg"))
    ])


# ------------------------------------------------------------
# 5. DISPLAY DATASET INFORMATION
# ------------------------------------------------------------

print("=" * 60)
print("COVID-19 CHEST X-RAY DATASET EXPLORATION")
print("=" * 60)


# ------------------------------------------------------------
# TRAIN DATASET
# ------------------------------------------------------------

print("\nTRAIN DATASET")
print("-" * 40)

train_counts = []

for class_name in CLASSES:

    class_path = os.path.join(
        DATASET_PATH,
        "train",
        class_name
    )

    image_count = count_images(class_path)

    train_counts.append(image_count)

    print(f"{class_name:<20}: {image_count} images")


# ------------------------------------------------------------
# TEST DATASET
# ------------------------------------------------------------

print("\nTEST DATASET")
print("-" * 40)

test_counts = []

for class_name in CLASSES:

    class_path = os.path.join(
        DATASET_PATH,
        "test",
        class_name
    )

    image_count = count_images(class_path)

    test_counts.append(image_count)

    print(f"{class_name:<20}: {image_count} images")


print("\n" + "=" * 60)
print("DATASET EXPLORATION COMPLETED")
print("=" * 60)


# ------------------------------------------------------------
# 6. DISPLAY 5 SAMPLE X-RAY IMAGES
# ------------------------------------------------------------

print("\nDisplaying sample X-ray images...")


# Collect all training images
image_paths = []

for class_name in CLASSES:

    class_path = os.path.join(
        DATASET_PATH,
        "train",
        class_name
    )

    if os.path.exists(class_path):

        images = [
            os.path.join(class_path, file)
            for file in os.listdir(class_path)
            if file.lower().endswith((".png", ".jpg", ".jpeg"))
        ]

        image_paths.extend(images)


# Randomly select 5 images
sample_images = random.sample(
    image_paths,
    min(5, len(image_paths))
)


# Create figure for sample images
plt.figure(figsize=(15, 5))


for i, image_path in enumerate(sample_images):

    image = Image.open(image_path)

    plt.subplot(1, 5, i + 1)

    plt.imshow(image, cmap="gray")

    class_name = os.path.basename(
        os.path.dirname(image_path)
    )

    plt.title(class_name)

    plt.axis("off")


plt.tight_layout()


# ------------------------------------------------------------
# 7. CLASS DISTRIBUTION GRAPH
# ------------------------------------------------------------

# Calculate total images from Train + Test
total_counts = []

for i in range(len(CLASSES)):

    total = train_counts[i] + test_counts[i]

    total_counts.append(total)


# Create class distribution graph
plt.figure(figsize=(8, 5))

plt.bar(
    CLASSES,
    total_counts
)

plt.xlabel("Class")
plt.ylabel("Total Number of Images")

plt.title(
    "COVID-19 Chest X-ray Dataset - Class Distribution"
)

plt.tight_layout()


# ------------------------------------------------------------
# 8. SHOW ALL GRAPHS
# ------------------------------------------------------------

plt.show()
