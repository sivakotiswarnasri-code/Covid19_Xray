import os
import numpy as np
from PIL import Image
from tensorflow.keras.preprocessing.image import ImageDataGenerator


# ============================================================
# COVID-19 CHEST X-RAY DATA PREPROCESSING
# ============================================================

DATASET_PATH = "Covid19-dataset"

TRAIN_PATH = os.path.join(DATASET_PATH, "train")
TEST_PATH = os.path.join(DATASET_PATH, "test")

IMG_SIZE = (224, 224)
BATCH_SIZE = 16


# ============================================================
# 1. DATA AUGMENTATION FOR TRAINING DATA
# ============================================================

train_datagen = ImageDataGenerator(
    rescale=1.0 / 255,
    rotation_range=10,
    width_shift_range=0.10,
    height_shift_range=0.10,
    zoom_range=0.10,
    horizontal_flip=True
)


# ============================================================
# 2. PREPROCESSING FOR TEST DATA
# ============================================================

test_datagen = ImageDataGenerator(
    rescale=1.0 / 255
)


# ============================================================
# 3. LOAD TRAINING DATA
# ============================================================

train_generator = train_datagen.flow_from_directory(
    TRAIN_PATH,
    target_size=IMG_SIZE,
    batch_size=BATCH_SIZE,
    class_mode="categorical",
    shuffle=True
)


# ============================================================
# 4. LOAD TEST DATA
# ============================================================

test_generator = test_datagen.flow_from_directory(
    TEST_PATH,
    target_size=IMG_SIZE,
    batch_size=BATCH_SIZE,
    class_mode="categorical",
    shuffle=False
)


# ============================================================
# 5. DISPLAY INFORMATION
# ============================================================

print("\n============================================================")
print("DATA PREPROCESSING COMPLETED")
print("============================================================")

print("\nImage size       :", IMG_SIZE)
print("Batch size       :", BATCH_SIZE)

print("\nClass mapping:")
print(train_generator.class_indices)

print("\nTraining images  :", train_generator.samples)
print("Testing images   :", test_generator.samples)

print("\nTraining batches :", len(train_generator))
print("Testing batches  :", len(test_generator))

print("\n============================================================")
print("DATA IS READY FOR MODEL TRAINING")
print("============================================================")


# ============================================================
# 6. CHECK ONE BATCH
# ============================================================

images, labels = next(train_generator)

print("\nSample batch:")
print("Image shape      :", images.shape)
print("Label shape      :", labels.shape)
print("Pixel minimum    :", images.min())
print("Pixel maximum    :", images.max())

print("\nPreprocessing script finished successfully.")