import os
import numpy as np
import tensorflow as tf
import matplotlib.pyplot as plt

from tensorflow.keras.preprocessing.image import ImageDataGenerator

from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    classification_report,
    confusion_matrix,
    ConfusionMatrixDisplay
)


# ============================================================
# COVID-19 CHEST X-RAY
# FINAL MODEL EVALUATION
# ============================================================

print("=" * 70)
print("COVID-19 CHEST X-RAY - FINAL MODEL EVALUATION")
print("=" * 70)


# ------------------------------------------------------------
# 1. Paths
# ------------------------------------------------------------

MODEL_PATH = "best_covid19_model.keras"

DATASET_PATH = "Covid19-dataset"

TEST_PATH = os.path.join(
    DATASET_PATH,
    "test"
)


# ------------------------------------------------------------
# 2. Class names
# ------------------------------------------------------------

CLASS_NAMES = [
    "Covid",
    "Normal",
    "Viral Pneumonia"
]


# ------------------------------------------------------------
# 3. Image size
# ------------------------------------------------------------

IMAGE_SIZE = (224, 224)


# ------------------------------------------------------------
# 4. Batch size
# ------------------------------------------------------------

BATCH_SIZE = 32


# ============================================================
# 5. CHECK FILES AND FOLDERS
# ============================================================

print("\nChecking files and folders...")


if not os.path.exists(MODEL_PATH):

    print("\nERROR: Model file not found!")

    print(
        "Expected:",
        os.path.abspath(MODEL_PATH)
    )

    exit()


if not os.path.exists(TEST_PATH):

    print("\nERROR: Test dataset not found!")

    print(
        "Expected:",
        os.path.abspath(TEST_PATH)
    )

    exit()


print("Model found:")
print(os.path.abspath(MODEL_PATH))

print("\nTest dataset found:")
print(os.path.abspath(TEST_PATH))


# ============================================================
# 6. LOAD MODEL
# ============================================================

print("\n" + "=" * 70)
print("LOADING TRAINED MODEL")
print("=" * 70)

try:

    model = tf.keras.models.load_model(
        MODEL_PATH
    )

except Exception as e:

    print("\nERROR: Could not load model.")
    print(e)

    exit()


print("Model loaded successfully.")


# ============================================================
# 7. CREATE TEST DATA GENERATOR
# ============================================================

print("\n" + "=" * 70)
print("LOADING TEST DATASET")
print("=" * 70)


# IMPORTANT:
# We only rescale test images.
# We do NOT use augmentation for evaluation.

test_datagen = ImageDataGenerator(
    rescale=1.0 / 255.0
)


test_generator = test_datagen.flow_from_directory(

    TEST_PATH,

    target_size=IMAGE_SIZE,

    batch_size=BATCH_SIZE,

    class_mode="categorical",

    shuffle=False
)


print("\nTest images found:")
print(test_generator.samples)


print("\nClass indices used by generator:")

print(
    test_generator.class_indices
)


# ============================================================
# 8. VERIFY CLASS ORDER
# ============================================================

print("\nExpected class order:")

for i, class_name in enumerate(CLASS_NAMES):

    print(
        f"{i} -> {class_name}"
    )


# ============================================================
# 9. MAKE PREDICTIONS
# ============================================================

print("\n" + "=" * 70)
print("GENERATING PREDICTIONS")
print("=" * 70)

print("\nEvaluating test dataset...")

predictions = model.predict(
    test_generator,
    verbose=1
)


# ------------------------------------------------------------
# Convert probabilities to predicted class
# ------------------------------------------------------------

y_pred = np.argmax(
    predictions,
    axis=1
)


# ------------------------------------------------------------
# Get actual labels
# ------------------------------------------------------------

y_true = test_generator.classes


# ============================================================
# 10. CALCULATE METRICS
# ============================================================

print("\n" + "=" * 70)
print("FINAL MODEL PERFORMANCE")
print("=" * 70)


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


# ============================================================
# 11. DISPLAY METRICS
# ============================================================

print(
    f"\nAccuracy  : {accuracy * 100:.2f}%"
)

print(
    f"Precision : {precision * 100:.2f}%"
)

print(
    f"Recall    : {recall * 100:.2f}%"
)

print(
    f"F1-Score  : {f1 * 100:.2f}%"
)


# ============================================================
# 12. CLASSIFICATION REPORT
# ============================================================

print("\n" + "=" * 70)
print("CLASSIFICATION REPORT")
print("=" * 70)


report = classification_report(

    y_true,

    y_pred,

    target_names=CLASS_NAMES,

    digits=4,

    zero_division=0
)


print("\n")
print(report)


# ============================================================
# 13. CONFUSION MATRIX
# ============================================================

print("\n" + "=" * 70)
print("CONFUSION MATRIX")
print("=" * 70)


cm = confusion_matrix(
    y_true,
    y_pred
)


print("\n")
print(cm)


# ============================================================
# 14. DISPLAY CONFUSION MATRIX
# ============================================================

plt.figure(
    figsize=(8, 7)
)


disp = ConfusionMatrixDisplay(

    confusion_matrix=cm,

    display_labels=CLASS_NAMES
)


disp.plot(
    cmap="Blues",
    values_format="d"
)


plt.title(
    "COVID-19 Chest X-ray\nConfusion Matrix",
    fontsize=14,
    fontweight="bold"
)


plt.xlabel(
    "Predicted Class"
)

plt.ylabel(
    "Actual Class"
)


plt.tight_layout()


# ------------------------------------------------------------
# Save confusion matrix
# ------------------------------------------------------------

RESULTS_FOLDER = "results"

os.makedirs(
    RESULTS_FOLDER,
    exist_ok=True
)


CONFUSION_MATRIX_PATH = os.path.join(

    RESULTS_FOLDER,

    "confusion_matrix.png"
)


plt.savefig(
    CONFUSION_MATRIX_PATH,
    dpi=300,
    bbox_inches="tight"
)


print(
    "\nConfusion matrix saved to:"
)

print(
    os.path.abspath(
        CONFUSION_MATRIX_PATH
    )
)


plt.show()


# ============================================================
# 15. PER-CLASS PERFORMANCE
# ============================================================

print("\n" + "=" * 70)
print("PER-CLASS PERFORMANCE")
print("=" * 70)


class_precision = precision_score(

    y_true,

    y_pred,

    average=None,

    zero_division=0
)


class_recall = recall_score(

    y_true,

    y_pred,

    average=None,

    zero_division=0
)


class_f1 = f1_score(

    y_true,

    y_pred,

    average=None,

    zero_division=0
)


print(
    "\n"
)

for i, class_name in enumerate(
    CLASS_NAMES
):

    print(
        f"{class_name}"
    )

    print(
        f"  Precision : "
        f"{class_precision[i] * 100:.2f}%"
    )

    print(
        f"  Recall    : "
        f"{class_recall[i] * 100:.2f}%"
    )

    print(
        f"  F1-Score  : "
        f"{class_f1[i] * 100:.2f}%"
    )

    print()


# ============================================================
# 16. FINAL SUMMARY
# ============================================================

print("=" * 70)
print("FINAL EVALUATION COMPLETED")
print("=" * 70)


print(
    "\nModel Performance Summary:"
)

print(
    f"Accuracy  : {accuracy * 100:.2f}%"
)

print(
    f"Precision : {precision * 100:.2f}%"
)

print(
    f"Recall    : {recall * 100:.2f}%"
)

print(
    f"F1-Score  : {f1 * 100:.2f}%"
)


print(
    "\nConfusion matrix:"
)

print(
    f"results{os.sep}confusion_matrix.png"
)


print(
    "\nNote: These results are for educational/research "
    "purposes and should not be used as a medical diagnosis."
)

print("=" * 70)