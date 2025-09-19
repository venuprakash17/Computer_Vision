import streamlit as st
import numpy as np
from tensorflow.keras.models import load_model
from tensorflow.keras.preprocessing import image
from PIL import Image
from io import BytesIO

st.set_page_config(page_title="🐱🐶 Cat vs Dog Classifier", layout="centered")
st.title("🐱🐶 Cat vs Dog Classifier")

# Load model
@st.cache(allow_output_mutation=True)
def load_model_cached():
    return load_model("cats_vs_dogs_mobilenet.h5")

model = load_model_cached()

# Upload image
uploaded_file = st.file_uploader("Choose an image...", type=["jpg", "jpeg", "png"])

if uploaded_file is not None:
    # Display uploaded image
    img = Image.open(uploaded_file)
    st.image(img, caption='Uploaded Image', use_column_width=True)

    # Preprocess image
    img = img.resize((160, 160))  # MobileNetV2 input size
    img_array = image.img_to_array(img) / 255.0
    img_array = np.expand_dims(img_array, axis=0)

    # Predict
    prediction = model.predict(img_array)[0][0]
    result = "Dog" if prediction > 0.5 else "Cat"
    confidence = float(prediction) if result == "Dog" else 1 - float(prediction)

    # Show result
    st.markdown(f"### Prediction: **{result}**")
    st.markdown(f"### Confidence: **{confidence*100:.2f}%**")
