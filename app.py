import streamlit as st
import tensorflow as tf
from PIL import Image, ImageOps
import numpy as np

# Page configuration
st.set_page_config(page_title="FE7: Tomato Disease Classifier", layout="centered")

st.title("FE7 - Tomato Leaf Mold vs. Septoria Leaf Spot")
st.write("Upload a tomato leaf image to identify the disease type.")

# Load model
@st.cache_resource
def load_trained_model():
    return tf.keras.models.load_model("model.h5")

model = load_trained_model()

# Image file uploader
uploaded_file = st.file_uploader("Choose a leaf image...", type=["jpg", "jpeg", "png"])

if uploaded_file is not None:
    image = Image.open(uploaded_file).convert("RGB")
    st.image(image, caption="Uploaded Image", use_column_width=True)
    
    # Preprocess image
    size = (224, 224)
    image_resized = ImageOps.fit(image, size, Image.Resampling.LANCZOS)
    img_array = np.asarray(image_resized)
    img_reshape = np.expand_dims(img_array, axis=0)
    
    # Run inference
    prediction = model.predict(img_reshape)[0][0]
    
    # Map binary output to class names (Class 0 vs Class 1)
    if prediction >= 0.5:
        confidence = prediction * 100
        st.error(f"Prediction: **Tomato Septoria Leaf Spot** (Confidence: {confidence:.2f}%)")
    else:
        confidence = (1 - prediction) * 100
        st.success(f"Prediction: **Tomato Leaf Mold** (Confidence: {confidence:.2f}%)")