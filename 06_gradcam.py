import os
import numpy as np
import tensorflow as tf
import matplotlib.pyplot as plt

from tensorflow.keras.preprocessing import image


# ============================================================
# COVID-19 CHEST X-RAY - GRAD-CAM VISUALIZATION
# ============================================================

print("=" * 70)
print("COVID-19 CHEST X-RAY - GRAD-CAM VISUALIZATION")
print("=" * 70)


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

    print("Expected:")
    print(os.path.abspath(MODEL_PATH))

    exit()


# ------------------------------------------------------------
# 5. Load model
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
# 6. Display model layers
# ------------------------------------------------------------

print("\nSearching for convolutional layer...")

conv_layers = []

for layer in model.layers:

    if isinstance(
        layer,
        tf.keras.layers.Conv2D
    ):

        conv_layers.append(layer)


if len(conv_layers) == 0:

    print(
        "\nERROR: No Conv2D layer found in the model."
    )

    exit()


# Use the last convolutional layer

last_conv_layer = conv_layers[-1]

print(
    "Using convolutional layer:",
    last_conv_layer.name
)


# ------------------------------------------------------------
# 7. Ask for X-ray image
# ------------------------------------------------------------

print("\n" + "=" * 70)
print("ENTER X-RAY IMAGE PATH")
print("=" * 70)

image_path = input(
    "\nEnter the path of the X-ray image: "
).strip().strip('"')


# ------------------------------------------------------------
# 8. Check image
# ------------------------------------------------------------

if not os.path.exists(image_path):

    print("\nERROR: Image not found!")

    print("Path:")
    print(image_path)

    exit()


# ------------------------------------------------------------
# 9. Load image
# ------------------------------------------------------------

print("\nLoading X-ray image...")

try:

    original_img = image.load_img(
        image_path
    )

    img = image.load_img(
        image_path,
        target_size=IMAGE_SIZE
    )

except Exception as e:

    print("\nERROR: Could not load image.")
    print(e)

    exit()


# ------------------------------------------------------------
# 10. Convert image to array
# ------------------------------------------------------------

img_array = image.img_to_array(
    img
)


# Add batch dimension

img_array = np.expand_dims(
    img_array,
    axis=0
)


# Normalize

img_array = img_array / 255.0


# ------------------------------------------------------------
# 11. Create Grad-CAM model
# ------------------------------------------------------------

print("\nCreating Grad-CAM model...")


try:

    grad_model = tf.keras.models.Model(
        inputs=model.inputs,
        outputs=[
            last_conv_layer.output,
            model.output
        ]
    )

except Exception as e:

    print("\nERROR: Could not create Grad-CAM model.")
    print(e)

    exit()


# ------------------------------------------------------------
# 12. Calculate gradients
# ------------------------------------------------------------

print("Calculating Grad-CAM...")

try:

    with tf.GradientTape() as tape:

        conv_outputs, predictions = grad_model(
            img_array
        )

        predicted_index = tf.argmax(
            predictions[0]
        )

        predicted_output = predictions[
            0,
            predicted_index
        ]

    gradients = tape.gradient(
        predicted_output,
        conv_outputs
    )

except Exception as e:

    print("\nERROR: Could not calculate Grad-CAM.")
    print(e)

    exit()


# ------------------------------------------------------------
# 13. Calculate Grad-CAM heatmap
# ------------------------------------------------------------

conv_outputs = conv_outputs[0]

gradients = gradients[0]


# Average gradients across spatial dimensions

weights = tf.reduce_mean(
    gradients,
    axis=(0, 1)
)


# Weighted combination of feature maps

cam = tf.reduce_sum(
    conv_outputs * weights,
    axis=-1
)


# Apply ReLU

cam = tf.maximum(
    cam,
    0
)


# Normalize between 0 and 1

cam = cam / (
    tf.reduce_max(cam) + tf.keras.backend.epsilon()
)


cam = cam.numpy()


# ------------------------------------------------------------
# 14. Get prediction
# ------------------------------------------------------------

probabilities = predictions[
    0
].numpy()


predicted_index = np.argmax(
    probabilities
)

predicted_class = CLASS_NAMES[
    predicted_index
]

confidence = (
    probabilities[predicted_index]
    * 100
)


# ------------------------------------------------------------
# 15. Display prediction
# ------------------------------------------------------------

print("\n" + "=" * 70)
print("GRAD-CAM RESULT")
print("=" * 70)

print(
    "\nPredicted Class :",
    predicted_class
)

print(
    f"Confidence      : {confidence:.2f}%"
)

print("\nClass Probabilities:")

for i in range(
    len(CLASS_NAMES)
):

    probability = (
        probabilities[i] * 100
    )

    bar_length = max(
        1,
        int(probability / 5)
    )

    bar = "█" * bar_length

    print(
        f"{CLASS_NAMES[i]:20s} "
        f"{bar:<20s} "
        f"{probability:.2f}%"
    )


# ============================================================
# 16. Resize heatmap
# ============================================================

heatmap = np.uint8(
    255 * cam
)


heatmap = tf.image.resize(
    heatmap[..., np.newaxis],
    (
        original_img.height,
        original_img.width
    )
)


heatmap = tf.squeeze(
    heatmap
).numpy()


# ------------------------------------------------------------
# 17. Display original image
# ------------------------------------------------------------

original_array = np.array(
    original_img
)


# ============================================================
# 18. Display Grad-CAM
# ============================================================

plt.figure(
    figsize=(15, 5)
)


# ------------------------------------------------------------
# Original image
# ------------------------------------------------------------

plt.subplot(
    1,
    3,
    1
)

plt.imshow(
    original_array,
    cmap="gray"
)

plt.title(
    "Original X-ray"
)

plt.axis("off")


# ------------------------------------------------------------
# Heatmap
# ------------------------------------------------------------

plt.subplot(
    1,
    3,
    2
)

plt.imshow(
    original_array,
    cmap="gray"
)

plt.imshow(
    heatmap,
    cmap="jet",
    alpha=0.5
)

plt.title(
    "Grad-CAM Heatmap"
)

plt.axis("off")


# ------------------------------------------------------------
# Heatmap only
# ------------------------------------------------------------

plt.subplot(
    1,
    3,
    3
)

plt.imshow(
    heatmap,
    cmap="jet"
)

plt.title(
    "Activation Heatmap"
)

plt.axis("off")


# ------------------------------------------------------------
# Main title
# ------------------------------------------------------------

plt.suptitle(
    f"Prediction: {predicted_class} "
    f"({confidence:.2f}%)",
    fontsize=16,
    fontweight="bold"
)

plt.tight_layout()

plt.show()


# ============================================================
# 19. Final message
# ============================================================

print("\n" + "=" * 70)
print("GRAD-CAM COMPLETED")
print("=" * 70)

print(
    "\nThe Grad-CAM heatmap shows the image regions "
    "that contributed most to the model's prediction."
)

print(
    "\nNote: Grad-CAM is an explanatory visualization "
    "and should not be interpreted as a medical diagnosis."
)

print("=" * 70)