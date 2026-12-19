"""
Streamlit front-end for the Pneumonia Detection capstone project.

Loads the serialized best model (best_model.h5) produced by the training
notebook and lets a user upload a chest X-ray image (DICOM, PNG, or JPG) to
get a predicted class (Pneumonia / Normal) with a probability score.

Run locally with:
    streamlit run app.py
"""
import io
import os

import numpy as np
import streamlit as st
import tensorflow as tf
from PIL import Image

IMG_SIZE = 96
# Resolved relative to this file (not the process's working directory):
# Streamlit Community Cloud runs the script with cwd at the repo root (since
# the main file path is "app/app.py"), while a local "cd app && streamlit
# run app.py" has cwd set to app/ -- a plain relative path breaks one of the two.
MODEL_PATH = os.path.join(os.path.dirname(os.path.abspath(__file__)), "best_model.h5")
CLASS_NAMES = ["Normal", "Pneumonia"]


@st.cache_resource
def load_model():
    return tf.keras.models.load_model(MODEL_PATH)


def read_uploaded_image(uploaded_file):
    """Return a PIL RGB image from an uploaded DICOM, PNG, or JPG file."""
    name = uploaded_file.name.lower()
    if name.endswith(".dcm"):
        import pydicom

        ds = pydicom.dcmread(uploaded_file)
        arr = ds.pixel_array.astype(np.float32)
        arr = (arr - arr.min()) / (arr.max() - arr.min() + 1e-8) * 255.0
        return Image.fromarray(arr.astype(np.uint8)).convert("RGB")
    return Image.open(io.BytesIO(uploaded_file.read())).convert("RGB")


def preprocess(img: Image.Image, model):
    """Mirror the exact preprocessing used in the training notebook.

    The deployed model (MobileNetV2-based) does NOT bake its backbone's
    preprocess_input into the saved graph -- a Keras Lambda layer wrapping an
    arbitrary Python function serializes via Python bytecode marshaling,
    which is not reliably portable between the Python version used for
    training and the one running in the Docker container. Instead,
    MobileNetV2's preprocessing (scale to [-1, 1]) is replicated here as
    plain NumPy math. A from-scratch CNN (single grayscale channel) would
    instead expect explicit [0, 1] normalization.
    """
    img = img.convert("L").resize((IMG_SIZE, IMG_SIZE))
    arr = np.array(img, dtype=np.float32)  # raw [0, 255]
    if model.input_shape[-1] == 3:
        arr = np.repeat(arr[..., np.newaxis], 3, axis=-1)
        arr = (arr / 127.5) - 1.0  # MobileNetV2 preprocess_input, replicated
    else:
        arr = (arr / 255.0)[..., np.newaxis]
    return np.expand_dims(arr, axis=0)


st.set_page_config(page_title="Pneumonia Detection", page_icon="🫁")
st.title("🫁 Pneumonia Detection from Chest X-Rays")
st.write(
    "Upload a chest X-ray image (DICOM `.dcm`, PNG, or JPG) and the model "
    "will predict whether it shows signs of pneumonia, along with a "
    "confidence score. This is a decision-support demo only and is **not** "
    "a substitute for professional medical diagnosis."
)

uploaded_file = st.file_uploader(
    "Choose a chest X-ray image", type=["dcm", "png", "jpg", "jpeg"]
)

if uploaded_file is not None:
    image = read_uploaded_image(uploaded_file)
    st.image(image, caption="Uploaded X-ray", use_column_width=True)

    model = load_model()
    x = preprocess(image, model)
    prob = float(model.predict(x, verbose=0)[0][0])
    pred_class = CLASS_NAMES[int(prob > 0.5)]
    confidence = prob if prob > 0.5 else 1 - prob

    st.subheader("Prediction")
    st.metric(label="Predicted Class", value=pred_class)
    st.metric(label="Confidence", value=f"{confidence * 100:.2f}%")
    st.progress(min(max(prob, 0.0), 1.0))
    st.caption(f"Raw pneumonia probability score: {prob:.4f}")
