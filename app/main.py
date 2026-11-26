import os
import numpy as np
import streamlit as st
import tensorflow as tf
from PIL import Image, ImageOps
from streamlit_drawable_canvas import st_canvas

st.set_page_config(page_title="Digit Recognition", page_icon="🔢")
st.title("🔢 Handwritten Digit Recognition")
st.write("Draw one digit (0–9) in the box, then click **Predict**.")

MODEL_PATH = "digit_model.keras"

@st.cache_resource
def load_model():
    if not os.path.exists(MODEL_PATH):
        return None
    return tf.keras.models.load_model(MODEL_PATH)

model = load_model()

canvas = st_canvas(
    fill_color="rgba(0, 0, 0, 1)",
    stroke_width=18,
    stroke_color="#FFFFFF",
    background_color="#000000",
    width=280,
    height=280,
    drawing_mode="freedraw",
    key="digit_canvas",
)

if st.button("Predict"):
    if model is None:
        st.error("Model not found. First run `python train.py` in the project folder.")
    elif canvas.image_data is None:
        st.warning("Please draw a digit first.")
    else:
        # Convert canvas to grayscale, invert it to match MNIST's dark background
        # and bright digit, then resize to 28x28.
        rgba = Image.fromarray(canvas.image_data.astype("uint8"))
        gray = ImageOps.grayscale(rgba)
        gray = ImageOps.invert(gray)
        gray = gray.resize((28, 28))
        image_array = np.asarray(gray).astype("float32") / 255.0
        image_array = image_array.reshape(1, 28, 28, 1)

        probabilities = model.predict(image_array, verbose=0)[0]
        predicted_digit = int(np.argmax(probabilities))

        st.success(f"Predicted digit: **{predicted_digit}**")
        st.write(f"Confidence: **{probabilities[predicted_digit] * 100:.1f}%**")
