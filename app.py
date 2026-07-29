import streamlit as st
import tensorflow as tf
from PIL import Image, ImageOps
import numpy as np

# Page configuration
st.set_page_config(page_title="AI Pattern Recognition App", layout="centered")

st.title("AI Binary Classification App")
st.write("Upload an image to perform instant pattern recognition.")

# Load model
@st.cache_resource
def load_trained_model():
    return tf.keras.models.load_model("model.h5")

model = load_trained_model()

# Image file uploader
uploaded_file = st.file_uploader("Choose an image...", type=["jpg", "jpeg", "png"])

if uploaded_file is not None:
    image = Image.open(uploaded_file).convert("RGB")
    st.image(image, caption="Uploaded Image", use_column_width=True)
    
    # Preprocess image
    size = (224, 224)
    image_resized = ImageOps.fit(image, size, Image.Resampling.LANCZOS)
    img_array = np.asarray(image_resized)
    img_reshape = np.expand_dims(img_array, axis=0)
    
    # Inference
    prediction = model.predict(img_reshape)[0][0]
    
    # Threshold classification (Adjust label names according to your dataset order)
    if prediction >= 0.5:
        st.error(f"Prediction: Class B (Confidence: {prediction * 100:.2f}%)")
    else:
        st.success(f"Prediction: Class A (Confidence: {(1 - prediction) * 100:.2f}%)")