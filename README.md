# 🩻 COVID-19 Chest X-ray AI

## Multi-Class Chest X-ray Classification using Deep Learning

This project develops a deep learning-based system for classifying
chest X-ray images into three categories:

- Covid
- Normal
- Viral Pneumonia

The project combines image preprocessing, data augmentation,
transfer learning, model evaluation, Grad-CAM explainability, and
Streamlit deployment.

---

# 📌 Project Objective

The objective of this project is to develop a multi-class chest
X-ray classification model capable of distinguishing between:

1. Covid
2. Normal
3. Viral Pneumonia

The project also incorporates Grad-CAM to provide visual
interpretability of model predictions.

---

# 📂 Dataset

The dataset contains three classes of chest X-ray images.

| Class | Training | Testing |
|---|---:|---:|
| Covid | 111 | 26 |
| Normal | 70 | 20 |
| Viral Pneumonia | 70 | 20 |
| **Total** | **251** | **66** |

The dataset contains a total of **317 images**.

---

# 🔄 Image Preprocessing

The following preprocessing techniques were used:

- Images resized to **224 × 224 pixels**
- Pixel values normalized to the range **[0, 1]**
- RGB image format used for model input

---

# 🔄 Data Augmentation

Data augmentation was applied to the training dataset to improve
generalization and reduce overfitting.

The following techniques were used:

- Rotation
- Width shifting
- Height shifting
- Zoom
- Horizontal flipping

The test dataset was only normalized and was not augmented.

---

# 🧠 Deep Learning Model

A **MobileNetV2-based transfer learning architecture** was used.

Transfer learning was selected because the dataset is relatively
small and transfer learning allows the model to use useful visual
features learned from a larger dataset.

### Model Input

```text
224 × 224 × 3