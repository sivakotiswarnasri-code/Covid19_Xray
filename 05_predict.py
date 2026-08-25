import os
import numpy as np
import tensorflow as tf
import matplotlib.pyplot as plt

from tensorflow.keras.preprocessing import image


# ============================================================
# COVID-19 CHEST X-RAY PREDICTION
# ============================================================

print("=" * 60)
print("COVID-19 CHEST X-RAY PREDICTION")
print("=" * 60)


# ------------------------------------------------------------
# 1. Model path
# ------------------------------------------------------------

MODEL_PATH = "best_covid19_model.keras"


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
# 4. Check model
# ------------------------------------------------------------

if not os.path.exists(MODEL_PATH):

    print("\nERROR: Model file not found!")

    print("\nExpected file:")
    print(
        os.path.abspath(MODEL_PATH)
    )

    exit()


# ------------------------------------------------------------
# 5. Load trained model
# ------------------------------------------------------------

print("\nLoading trained model...")

try:

    model = tf.keras.models.load_model(
        MODEL_PATH
    )

except Exception as e:

    print("\nERROR: Could not load model.")
    print(e)

    exit()


print("Model loaded successfully.")


# ------------------------------------------------------------
# 6. Ask user for image path
# ------------------------------------------------------------

print("\n" + "=" * 60)
print("ENTER X-RAY IMAGE PATH")
print("=" * 60)

image_path = input(
    "\nEnter the path of the X-ray image: "
).strip().strip('"')


# ------------------------------------------------------------
# 7. Check image path
# ------------------------------------------------------------

if not os.path.exists(image_path):

    print("\nERROR: Image not found!")

    print("\nProvided path:")
    print(image_path)

    exit()


# ------------------------------------------------------------
# 8. Load image
# ------------------------------------------------------------

print("\nLoading X-ray image...")

try:

    img = image.load_img(
        image_path,
        target_size=IMAGE_SIZE
    )

except Exception as e:

    print("\nERROR: Could not load image.")
    print(e)

    exit()


# ------------------------------------------------------------
# 9. Convert image to NumPy array
# ------------------------------------------------------------

img_array = image.img_to_array(
    img
)


# ------------------------------------------------------------
# 10. Add batch dimension
# ------------------------------------------------------------

img_array = np.expand_dims(
    img_array,
    axis=0
)


# ------------------------------------------------------------
# 11. Normalize pixel values
# ------------------------------------------------------------

img_array = img_array / 255.0


# ------------------------------------------------------------
# 12. Make prediction
# ------------------------------------------------------------

print("\nAnalyzing X-ray...")

try:

    prediction = model.predict(
        img_array,
        verbose=0
    )

except Exception as e:

    print("\nERROR: Prediction failed.")
    print(e)

    exit()


# ------------------------------------------------------------
# 13. Get probabilities
# ------------------------------------------------------------

probabilities = prediction[0]


# ------------------------------------------------------------
# 14. Get predicted class
# ------------------------------------------------------------

predicted_index = np.argmax(
    probabilities
)

predicted_class = CLASS_NAMES[
    predicted_index
]

confidence = probabilities[
    predicted_index
] * 100


# ------------------------------------------------------------
# 15. Display prediction result
# ------------------------------------------------------------

print("\n" + "=" * 60)
print("PREDICTION RESULT")
print("=" * 60)

print(
    "\nPredicted Class :",
    predicted_class
)

print(
    f"Confidence      : {confidence:.2f}%"
)


# ------------------------------------------------------------
# 16. Display class probabilities
# ------------------------------------------------------------
print("\nClass Probabilities:")

for i in range(len(CLASS_NAMES)):

    probability = probabilities[i] * 100

    # Create a text bar
    bar_length = int(probability / 5)

    bar = "█" * bar_length

    print(
        f"{CLASS_NAMES[i]:20s} "
        f"{bar:<20s} "
        f"{probability:.2f}%"
    )


# ============================================================
# 17. DISPLAY X-RAY IMAGE
# ============================================================

plt.figure(
    figsize=(7, 7)
)

plt.imshow(
    img
)

plt.title(
    f"Prediction: {predicted_class}\n"
    f"Confidence: {confidence:.2f}%"
)

plt.axis("off")

plt.tight_layout()

plt.show()


# ============================================================
# 18. DISPLAY PROBABILITY BAR CHART
# ============================================================

plt.figure(
    figsize=(9, 6)
)

bars = plt.bar(
    CLASS_NAMES,
    probabilities * 100
)

plt.title(
    "COVID-19 Chest X-ray Class Probabilities",
    fontsize=14,
    fontweight="bold"
)

plt.xlabel(
    "Class"
)

plt.ylabel(
    "Probability (%)"
)

plt.ylim(
    0,
    100
)

plt.grid(
    axis="y",
    linestyle="--",
    alpha=0.4
)


# ------------------------------------------------------------
# Add percentage labels above bars
# ------------------------------------------------------------

for bar, probability in zip(
    bars,
    probabilities * 100
):

    plt.text(
        bar.get_x() + bar.get_width() / 2,
        bar.get_height() + 1,
        f"{probability:.2f}%",
        ha="center",
        va="bottom",
        fontsize=11,
        fontweight="bold"
    )


plt.tight_layout()

plt.show()


# ============================================================
# 19. Final message
# ============================================================

print("\n" + "=" * 60)
print("PREDICTION COMPLETED")
print("=" * 60)

print(
    "\nThe X-ray was classified as:",
    predicted_class
)

print(
    f"Model confidence: {confidence:.2f}%"
)

print(
    "\nNote: This model is for educational/research "
    "purposes and should not be used as a medical diagnosis."
)

print("=" * 60)