import os

# Use a non-interactive backend so plt.show() does not cause problems
import matplotlib
matplotlib.use("Agg")

import numpy as np
import matplotlib.pyplot as plt
import tensorflow as tf

from sklearn.metrics import (
    classification_report,
    confusion_matrix,
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
)

from tensorflow.keras.preprocessing.image import ImageDataGenerator


# ============================================================
# COVID-19 CHEST X-RAY MODEL EVALUATION
# ============================================================

print("=" * 60)
print("COVID-19 CHEST X-RAY MODEL EVALUATION")
print("=" * 60)


# ------------------------------------------------------------
# 1. Paths
# ------------------------------------------------------------

TEST_DIR = "Covid19-dataset/test"
MODEL_PATH = "best_covid19_model.keras"


# ------------------------------------------------------------
# 2. Parameters
# ------------------------------------------------------------

IMAGE_SIZE = (224, 224)
BATCH_SIZE = 16

CLASS_NAMES = [
    "Covid",
    "Normal",
    "Viral Pneumonia"
]


# ------------------------------------------------------------
# 3. Check required files
# ------------------------------------------------------------

print("\nChecking files...")

if not os.path.exists(TEST_DIR):
    print("\nERROR: Test dataset not found!")
    print("Expected:", TEST_DIR)
    exit()

if not os.path.exists(MODEL_PATH):
    print("\nERROR: Model file not found!")
    print("Expected:", MODEL_PATH)
    exit()

print("Test dataset found.")
print("Model file found.")


# ------------------------------------------------------------
# 4. Create test data generator
# ------------------------------------------------------------

print("\n" + "=" * 60)
print("LOADING TEST DATA")
print("=" * 60)

test_datagen = ImageDataGenerator(
    rescale=1.0 / 255.0
)

test_generator = test_datagen.flow_from_directory(
    TEST_DIR,
    target_size=IMAGE_SIZE,
    batch_size=BATCH_SIZE,
    class_mode="categorical",
    shuffle=False
)

print("\nClass mapping:")
print(test_generator.class_indices)

print("\nTesting images:", test_generator.samples)


# ------------------------------------------------------------
# 5. Load trained model
# ------------------------------------------------------------

print("\n" + "=" * 60)
print("LOADING BEST MODEL")
print("=" * 60)

model = tf.keras.models.load_model(MODEL_PATH)

print("Model loaded successfully.")


# ------------------------------------------------------------
# 6. Evaluate model
# ------------------------------------------------------------

print("\n" + "=" * 60)
print("MODEL EVALUATION")
print("=" * 60)

test_loss, test_accuracy = model.evaluate(
    test_generator,
    verbose=1
)

print("\nTest Loss     :", test_loss)
print("Test Accuracy :", test_accuracy)


# ------------------------------------------------------------
# 7. Generate predictions
# ------------------------------------------------------------

print("\n" + "=" * 60)
print("GENERATING PREDICTIONS")
print("=" * 60)

predictions = model.predict(
    test_generator,
    verbose=1
)

# Convert probabilities to predicted class
y_pred = np.argmax(predictions, axis=1)

# Actual class
y_true = test_generator.classes


# ------------------------------------------------------------
# 8. Calculate performance metrics
# ------------------------------------------------------------

accuracy = accuracy_score(
    y_true,
    y_pred
)

precision = precision_score(
    y_true,
    y_pred,
    average="weighted",
    zero_division=0
)

recall = recall_score(
    y_true,
    y_pred,
    average="weighted",
    zero_division=0
)

f1 = f1_score(
    y_true,
    y_pred,
    average="weighted",
    zero_division=0
)


print("\n" + "=" * 60)
print("PERFORMANCE METRICS")
print("=" * 60)

print(f"\nAccuracy  : {accuracy:.4f}")
print(f"Precision : {precision:.4f}")
print(f"Recall    : {recall:.4f}")
print(f"F1-Score  : {f1:.4f}")


# ------------------------------------------------------------
# 9. Classification report
# ------------------------------------------------------------

print("\n" + "=" * 60)
print("CLASSIFICATION REPORT")
print("=" * 60)

report = classification_report(
    y_true,
    y_pred,
    target_names=CLASS_NAMES,
    zero_division=0
)

print("\n")
print(report)


# Save report
with open(
    "classification_report.txt",
    "w"
) as file:

    file.write("COVID-19 CHEST X-RAY CLASSIFICATION REPORT\n")
    file.write("=" * 60 + "\n\n")
    file.write(report)

print("Classification report saved as:")
print("classification_report.txt")


# ------------------------------------------------------------
# 10. Confusion Matrix
# ------------------------------------------------------------

print("\n" + "=" * 60)
print("CONFUSION MATRIX")
print("=" * 60)

cm = confusion_matrix(
    y_true,
    y_pred
)

print("\n")
print(cm)


# ------------------------------------------------------------
# 11. Plot Confusion Matrix
# ------------------------------------------------------------

plt.figure(figsize=(8, 6))

plt.imshow(
    cm,
    interpolation="nearest",
    cmap="Blues"
)

plt.title("COVID-19 Chest X-ray Confusion Matrix")

plt.colorbar()

tick_marks = np.arange(len(CLASS_NAMES))

plt.xticks(
    tick_marks,
    CLASS_NAMES,
    rotation=45,
    ha="right"
)

plt.yticks(
    tick_marks,
    CLASS_NAMES
)

# Add numbers inside cells
threshold = cm.max() / 2.0

for i in range(cm.shape[0]):
    for j in range(cm.shape[1]):

        plt.text(
            j,
            i,
            format(cm[i, j], "d"),
            ha="center",
            va="center",
            color="white" if cm[i, j] > threshold else "black"
        )

plt.xlabel("Predicted Class")
plt.ylabel("Actual Class")

plt.tight_layout()

plt.savefig(
    "confusion_matrix.png",
    dpi=300,
    bbox_inches="tight"
)

plt.close()

print("\nConfusion matrix saved as:")
print("confusion_matrix.png")


# ------------------------------------------------------------
# 12. Training History
# ------------------------------------------------------------

print("\n" + "=" * 60)
print("TRAINING HISTORY")
print("=" * 60)

HISTORY_FILE = "training_history.npy"


if os.path.exists(HISTORY_FILE):

    print("Training history found.")

    history = np.load(
        HISTORY_FILE,
        allow_pickle=True
    ).item()


    # --------------------------------------------------------
    # Accuracy graph
    # --------------------------------------------------------

    plt.figure(figsize=(8, 6))

    plt.plot(
        history["accuracy"],
        label="Training Accuracy"
    )

    plt.plot(
        history["val_accuracy"],
        label="Validation Accuracy"
    )

    plt.title(
        "Training and Validation Accuracy"
    )

    plt.xlabel("Epoch")
    plt.ylabel("Accuracy")

    plt.legend()
    plt.grid(True)

    plt.tight_layout()

    plt.savefig(
        "accuracy_graph.png",
        dpi=300,
        bbox_inches="tight"
    )

    plt.close()

    print("Accuracy graph saved as:")
    print("accuracy_graph.png")


    # --------------------------------------------------------
    # Loss graph
    # --------------------------------------------------------

    plt.figure(figsize=(8, 6))

    plt.plot(
        history["loss"],
        label="Training Loss"
    )

    plt.plot(
        history["val_loss"],
        label="Validation Loss"
    )

    plt.title(
        "Training and Validation Loss"
    )

    plt.xlabel("Epoch")
    plt.ylabel("Loss")

    plt.legend()
    plt.grid(True)

    plt.tight_layout()

    plt.savefig(
        "loss_graph.png",
        dpi=300,
        bbox_inches="tight"
    )

    plt.close()

    print("Loss graph saved as:")
    print("loss_graph.png")


else:

    print("\nTraining history file not found.")
    print("Accuracy and loss graphs cannot be generated")
    print("from this evaluation script.")


# ------------------------------------------------------------
# 13. Save numerical metrics
# ------------------------------------------------------------

with open(
    "evaluation_metrics.txt",
    "w"
) as file:

    file.write("COVID-19 CHEST X-RAY MODEL EVALUATION\n")
    file.write("=" * 60 + "\n\n")

    file.write(f"Test Loss     : {test_loss:.4f}\n")
    file.write(f"Test Accuracy : {test_accuracy:.4f}\n\n")

    file.write(f"Accuracy      : {accuracy:.4f}\n")
    file.write(f"Precision     : {precision:.4f}\n")
    file.write(f"Recall        : {recall:.4f}\n")
    file.write(f"F1-Score      : {f1:.4f}\n")

print("\nEvaluation metrics saved as:")
print("evaluation_metrics.txt")


# ------------------------------------------------------------
# 14. Final message
# ------------------------------------------------------------

print("\n" + "=" * 60)
print("MODEL EVALUATION COMPLETED")
print("=" * 60)

print("\nGenerated files:")

print("1. classification_report.txt")
print("2. confusion_matrix.png")
print("3. evaluation_metrics.txt")

if os.path.exists(HISTORY_FILE):
    print("4. accuracy_graph.png")
    print("5. loss_graph.png")

print("\nEvaluation completed successfully!")