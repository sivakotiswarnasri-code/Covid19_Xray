import os
import numpy as np
import matplotlib.pyplot as plt

from sklearn.utils.class_weight import compute_class_weight

import tensorflow as tf
from tensorflow.keras.applications import MobileNetV2
from tensorflow.keras.layers import GlobalAveragePooling2D, Dense, Dropout
from tensorflow.keras.models import Model
from tensorflow.keras.optimizers import Adam
from tensorflow.keras.callbacks import EarlyStopping, ModelCheckpoint
from tensorflow.keras.preprocessing.image import ImageDataGenerator


# ============================================================
# COVID-19 CHEST X-RAY CLASSIFICATION
# MODEL TRAINING
# ============================================================

print("============================================================")
print("COVID-19 CHEST X-RAY MODEL TRAINING")
print("============================================================")


# ============================================================
# 1. SETTINGS
# ============================================================

DATASET_PATH = "Covid19-dataset"

TRAIN_PATH = os.path.join(DATASET_PATH, "train")
TEST_PATH = os.path.join(DATASET_PATH, "test")

IMG_SIZE = (224, 224)
BATCH_SIZE = 16
EPOCHS = 20

MODEL_PATH = "best_covid19_model.keras"


# ============================================================
# 2. DATA PREPROCESSING
# ============================================================

train_datagen = ImageDataGenerator(
    rescale=1.0 / 255,
    rotation_range=10,
    width_shift_range=0.10,
    height_shift_range=0.10,
    zoom_range=0.10,
    horizontal_flip=True
)

test_datagen = ImageDataGenerator(
    rescale=1.0 / 255
)


train_generator = train_datagen.flow_from_directory(
    TRAIN_PATH,
    target_size=IMG_SIZE,
    batch_size=BATCH_SIZE,
    class_mode="categorical",
    shuffle=True
)

test_generator = test_datagen.flow_from_directory(
    TEST_PATH,
    target_size=IMG_SIZE,
    batch_size=BATCH_SIZE,
    class_mode="categorical",
    shuffle=False
)


# ============================================================
# 3. DISPLAY CLASS INFORMATION
# ============================================================

print("\nClass mapping:")
print(train_generator.class_indices)

print("\nTraining images:", train_generator.samples)
print("Testing images :", test_generator.samples)


# ============================================================
# 4. CALCULATE CLASS WEIGHTS
# ============================================================

classes = train_generator.classes

class_weights_array = compute_class_weight(
    class_weight="balanced",
    classes=np.unique(classes),
    y=classes
)

class_weights = dict(
    enumerate(class_weights_array)
)

print("\nClass weights:")
for class_index, weight in class_weights.items():
    print(f"Class {class_index}: {weight:.4f}")


# ============================================================
# 5. LOAD MOBILENETV2
# ============================================================

print("\n============================================================")
print("Loading MobileNetV2...")
print("============================================================")

base_model = MobileNetV2(
    weights="imagenet",
    include_top=False,
    input_shape=(224, 224, 3)
)


# ============================================================
# 6. FREEZE BASE MODEL
# ============================================================

base_model.trainable = False


# ============================================================
# 7. ADD CLASSIFICATION LAYERS
# ============================================================

x = base_model.output

x = GlobalAveragePooling2D()(x)

x = Dense(
    128,
    activation="relu"
)(x)

x = Dropout(0.5)(x)

output = Dense(
    3,
    activation="softmax"
)(x)


model = Model(
    inputs=base_model.input,
    outputs=output
)


# ============================================================
# 8. COMPILE MODEL
# ============================================================

model.compile(
    optimizer=Adam(learning_rate=0.0001),
    loss="categorical_crossentropy",
    metrics=["accuracy"]
)


# ============================================================
# 9. DISPLAY MODEL
# ============================================================

print("\n============================================================")
print("MODEL SUMMARY")
print("============================================================")

model.summary()


# ============================================================
# 10. CALLBACKS
# ============================================================

early_stopping = EarlyStopping(
    monitor="val_loss",
    patience=5,
    restore_best_weights=True
)

model_checkpoint = ModelCheckpoint(
    MODEL_PATH,
    monitor="val_accuracy",
    save_best_only=True,
    verbose=1
)


# ============================================================
# 11. TRAIN MODEL
# ============================================================

print("\n============================================================")
print("STARTING MODEL TRAINING")
print("============================================================")

history = model.fit(
    train_generator,
    epochs=EPOCHS,
    validation_data=test_generator,
    class_weight=class_weights,
    callbacks=[
        early_stopping,
        model_checkpoint
    ]
)


# ============================================================
# 12. EVALUATE MODEL
# ============================================================

print("\n============================================================")
print("EVALUATING MODEL")
print("============================================================")

test_loss, test_accuracy = model.evaluate(
    test_generator
)

print("\nTest Loss     :", test_loss)
print("Test Accuracy :", test_accuracy)


# ============================================================
# 13. SAVE FINAL MODEL
# ============================================================

model.save("covid19_final_model.keras")

print("\nFinal model saved as:")
print("covid19_final_model.keras")

print("\nBest model saved as:")
print(MODEL_PATH)


# ============================================================
# 14. PLOT TRAINING ACCURACY
# ============================================================

plt.figure(figsize=(8, 5))

plt.plot(
    history.history["accuracy"],
    label="Training Accuracy"
)

plt.plot(
    history.history["val_accuracy"],
    label="Validation Accuracy"
)

plt.title("Training and Validation Accuracy")
plt.xlabel("Epoch")
plt.ylabel("Accuracy")
plt.legend()

plt.tight_layout()
plt.savefig("training_accuracy.png")

plt.show()


# ============================================================
# 15. PLOT TRAINING LOSS
# ============================================================

plt.figure(figsize=(8, 5))

plt.plot(
    history.history["loss"],
    label="Training Loss"
)

plt.plot(
    history.history["val_loss"],
    label="Validation Loss"
)

plt.title("Training and Validation Loss")
plt.xlabel("Epoch")
plt.ylabel("Loss")
plt.legend()
plt.grid(True)

plt.tight_layout()

plt.savefig(
    "training_loss.png",
    dpi=300,
    bbox_inches="tight"
)

plt.show()

print("\nTraining loss graph saved as: training_loss.png")

# ============================================================
# COMPLETED
# ============================================================

print("\n============================================================")
print("MODEL TRAINING COMPLETED")
print("============================================================")