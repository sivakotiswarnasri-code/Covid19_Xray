import os
import io
import numpy as np
import tensorflow as tf
import streamlit as st
import matplotlib.pyplot as plt

from PIL import Image
from tensorflow.keras.preprocessing import image


# ============================================================
# COVID-19 CHEST X-RAY AI
# STREAMLIT APPLICATION
# ============================================================

st.set_page_config(
    page_title="COVID-19 Chest X-ray AI",
    page_icon="🩻",
    layout="wide"
)


# ============================================================
# CONFIGURATION
# ============================================================

MODEL_PATH = "best_covid19_model.keras"

CLASS_NAMES = [
    "Covid",
    "Normal",
    "Viral Pneumonia"
]

IMAGE_SIZE = (224, 224)


# ============================================================
# LOAD MODEL
# ============================================================

@st.cache_resource
def load_model():

    model = tf.keras.models.load_model(
        MODEL_PATH
    )

    return model


# ============================================================
# GRAD-CAM
# ============================================================

def make_gradcam_heatmap(
    img_array,
    model,
    predicted_index
):

    last_conv_layer = None

    for layer in reversed(model.layers):

        try:

            if len(layer.output.shape) == 4:

                last_conv_layer = layer

                break

        except Exception:

            continue


    if last_conv_layer is None:

        return None


    grad_model = tf.keras.models.Model(
        inputs=model.inputs,
        outputs=[
            last_conv_layer.output,
            model.output
        ]
    )


    with tf.GradientTape() as tape:

        conv_outputs, predictions = grad_model(
            img_array
        )

        class_output = predictions[
            :, predicted_index
        ]


    grads = tape.gradient(
        class_output,
        conv_outputs
    )


    if grads is None:

        return None


    pooled_grads = tf.reduce_mean(
        grads,
        axis=(0, 1, 2)
    )


    conv_outputs = conv_outputs[0]


    heatmap = conv_outputs @ pooled_grads[..., tf.newaxis]

    heatmap = tf.squeeze(
        heatmap
    )


    heatmap = tf.maximum(
        heatmap,
        0
    )


    max_value = tf.reduce_max(
        heatmap
    )


    if max_value > 0:

        heatmap /= max_value


    return heatmap.numpy()


# ============================================================
# CREATE GRAD-CAM OVERLAY
# ============================================================

def create_gradcam_overlay(
    original_image,
    heatmap
):

    heatmap = np.uint8(
        255 * heatmap
    )


    heatmap_image = Image.fromarray(
        heatmap
    ).resize(
        original_image.size
    )


    heatmap_array = np.array(
        heatmap_image
    )


    cmap = plt.get_cmap(
        "jet"
    )


    colored_heatmap = cmap(
        heatmap_array / 255.0
    )[:, :, :3]


    colored_heatmap = np.uint8(
        colored_heatmap * 255
    )


    original_array = np.array(
        original_image.convert("RGB")
    )


    overlay = (
        0.6 * original_array
        +
        0.4 * colored_heatmap
    )


    overlay = np.uint8(
        np.clip(
            overlay,
            0,
            255
        )
    )


    return Image.fromarray(
        overlay
    )


# ============================================================
# HEADER
# ============================================================

st.title(
    "🩻 COVID-19 Chest X-ray AI"
)

st.subheader(
    "Multi-Class Chest X-ray Classification using Deep Learning"
)

st.markdown(
    """
This application uses a trained deep learning model to classify
chest X-ray images into three categories:

**Covid · Normal · Viral Pneumonia**
"""
)


st.divider()


# ============================================================
# CHECK MODEL
# ============================================================

if not os.path.exists(MODEL_PATH):

    st.error(
        f"Model file not found: {MODEL_PATH}"
    )

    st.stop()


# ============================================================
# LOAD MODEL
# ============================================================

try:

    model = load_model()

except Exception as e:

    st.error(
        "Unable to load the trained model."
    )

    st.exception(e)

    st.stop()


# ============================================================
# SIDEBAR
# ============================================================

with st.sidebar:

    st.header(
        "📋 Model Information"
    )

    st.write(
        "**Model:** Trained CNN"
    )

    st.write(
        "**Input Size:** 224 × 224"
    )

    st.write(
        "**Classes:** 3"
    )

    st.write(
        "**Test Images:** 66"
    )

    st.divider()

    st.subheader(
        "Final Performance"
    )

    st.metric(
        "Accuracy",
        "93.94%"
    )

    st.metric(
        "Precision",
        "94.95%"
    )

    st.metric(
        "Recall",
        "93.94%"
    )

    st.metric(
        "F1-Score",
        "93.88%"
    )


# ============================================================
# UPLOAD IMAGE
# ============================================================

st.header(
    "📤 Upload Chest X-ray"
)

uploaded_file = st.file_uploader(
    "Choose a chest X-ray image",
    type=[
        "jpg",
        "jpeg",
        "png"
    ]
)


# ============================================================
# PROCESS UPLOADED IMAGE
# ============================================================

if uploaded_file is not None:

    # --------------------------------------------------------
    # DISPLAY ORIGINAL IMAGE
    # --------------------------------------------------------

    original_image = Image.open(
        uploaded_file
    ).convert("RGB")


    st.subheader(
        "Uploaded X-ray"
    )


    col1, col2 = st.columns(
        2
    )


    with col1:

        st.image(
            original_image,
            caption="Original Chest X-ray",
            width="stretch"
        )


    # --------------------------------------------------------
    # EXACT SAME PREPROCESSING AS 05_predict.py
    # --------------------------------------------------------

    file_bytes = uploaded_file.getvalue()


    img = image.load_img(
        io.BytesIO(file_bytes),
        target_size=IMAGE_SIZE
    )


    img_array = image.img_to_array(
        img
    )


    img_array = np.expand_dims(
        img_array,
        axis=0
    )


    img_array = img_array / 255.0


    # --------------------------------------------------------
    # PREDICTION
    # --------------------------------------------------------

    with st.spinner(
        "Analyzing X-ray..."
    ):

        prediction = model.predict(
            img_array,
            verbose=0
        )


    # --------------------------------------------------------
    # GET PREDICTION
    # --------------------------------------------------------

    predicted_index = np.argmax(
        prediction[0]
    )


    predicted_class = CLASS_NAMES[
        predicted_index
    ]


    confidence = (
        prediction[0][predicted_index]
        * 100
    )


    # --------------------------------------------------------
    # DISPLAY PREDICTION
    # --------------------------------------------------------

    with col2:

        st.subheader(
            "🤖 Prediction"
        )


        if predicted_class == "Covid":

            st.error(
                f"Predicted Class: {predicted_class}"
            )

        elif predicted_class == "Normal":

            st.success(
                f"Predicted Class: {predicted_class}"
            )

        else:

            st.warning(
                f"Predicted Class: {predicted_class}"
            )


        st.metric(
            "Confidence",
            f"{confidence:.2f}%"
        )


    st.divider()


    # ========================================================
    # CLASS PROBABILITIES
    # ========================================================

    st.header(
        "📊 Class Probabilities"
    )


    probability_columns = st.columns(
        3
    )


    for i, class_name in enumerate(
        CLASS_NAMES
    ):

        probability = (
            prediction[0][i] * 100
        )


        with probability_columns[i]:

            st.metric(
                class_name,
                f"{probability:.2f}%"
            )


            st.progress(
                float(
                    prediction[0][i]
                )
            )


    # ========================================================
    # PROBABILITY GRAPH
    # ========================================================

    st.subheader(
        "Probability Distribution"
    )


    fig, ax = plt.subplots(
        figsize=(8, 4)
    )


    probabilities = (
        prediction[0] * 100
    )


    ax.bar(
        CLASS_NAMES,
        probabilities
    )


    ax.set_ylabel(
        "Probability (%)"
    )


    ax.set_ylim(
        0,
        100
    )


    ax.set_title(
        "Model Prediction Probabilities"
    )


    for i, value in enumerate(
        probabilities
    ):

        ax.text(
            i,
            value + 2,
            f"{value:.2f}%",
            ha="center"
        )


    plt.xticks(
        rotation=15
    )


    plt.tight_layout()


    st.pyplot(
        fig
    )


    # ========================================================
    # GRAD-CAM
    # ========================================================

    st.divider()


    st.header(
        "🧠 Explainable AI — Grad-CAM"
    )


    st.write(
        "Grad-CAM highlights image regions that "
        "contribute to the model's prediction."
    )


    with st.spinner(
        "Generating Grad-CAM explanation..."
    ):

        heatmap = make_gradcam_heatmap(
            img_array,
            model,
            predicted_index
        )


    if heatmap is not None:

        overlay = create_gradcam_overlay(
            original_image,
            heatmap
        )


        gradcam_col1, gradcam_col2 = st.columns(
            2
        )


        with gradcam_col1:

            st.image(
                original_image,
                caption="Original X-ray",
                width="stretch"
            )


        with gradcam_col2:

            st.image(
                overlay,
                caption="Grad-CAM Heatmap",
                width="stretch"
            )


    else:

        st.warning(
            "Grad-CAM could not be generated "
            "for this model."
        )


    # ========================================================
    # PREDICTION SUMMARY
    # ========================================================

    st.divider()


    st.header(
        "📌 Prediction Summary"
    )


    st.write(
        f"""
The model classified this X-ray as **{predicted_class}**
with a confidence of **{confidence:.2f}%**.

The probability distribution across the three classes
is displayed above.
"""
    )


# ============================================================
# DISCLAIMER
# ============================================================

st.divider()


st.warning(
    """
⚠️ **Medical Disclaimer**

This application is developed for educational and research
purposes only. It is not a medical diagnostic system and
should not be used to make clinical decisions.
"""
)


# ============================================================
# FOOTER
# ============================================================

st.caption(
    "COVID-19 Chest X-ray Classification | Deep Learning + Grad-CAM"
)