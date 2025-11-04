import streamlit as st
from PIL import Image
import numpy as np
import tensorflow as tf
from tensorflow.keras.applications import MobileNetV2
from tensorflow.keras.applications.mobilenet_v2 import preprocess_input, decode_predictions
from tensorflow.keras.preprocessing import image as keras_image




model = MobileNetV2(weights='imagenet')
# Use preprocess_input on your data before passing it to the model

# Set page config
st.set_page_config(
    page_title="Pet Image Classifier",
    page_icon="🐾",
    layout="centered"
)

# Title and description
st.title("🐾 Pet Image Classifier")
st.markdown("""
Upload a photo of your pet and let AI identify the breed! This app specializes in 
recognizing different dog and cat breeds using a pre-trained deep learning model.
""")

# Sidebar with information
with st.sidebar:
    st.header("ℹ️ About")
    st.markdown("""
    This app uses **MobileNetV2** trained on ImageNet, which includes:
    - **120+ dog breeds**
    - **Several cat breeds**
    - Other animals
    
    ### Tips for best results:
    - Use clear, well-lit photos
    - Keep the pet as the main subject
    - Avoid heavy filters or edits
    """)
    
    st.header("🎯 Confidence Threshold")
    confidence_threshold = st.slider(
        "Minimum confidence to display",
        min_value=0.0,
        max_value=1.0,
        value=0.1,
        step=0.05,
        help="Only show predictions above this confidence level"
    )

# Load model with caching
@st.cache_resource
def load_model():
    """Load the pre-trained MobileNetV2 model"""
    return MobileNetV2(weights='imagenet')

def prepare_image(img, target_size=(224, 224)):
    """Prepare image for model prediction"""
    # Resize image
    img = img.resize(target_size)
    # Convert to array
    img_array = keras_image.img_to_array(img)
    # Expand dimensions
    img_array = np.expand_dims(img_array, axis=0)
    # Preprocess for MobileNetV2
    img_array = preprocess_input(img_array)
    return img_array

def classify_image(img, model, top_k=5):
    """Classify the image and return predictions"""
    # Prepare image
    processed_img = prepare_image(img)
    # Make prediction
    predictions = model.predict(processed_img, verbose=0)
    # Decode predictions
    decoded = decode_predictions(predictions, top=top_k)[0]
    return decoded

# Load the model
with st.spinner('🔄 Loading AI model...'):
    model = load_model()
    st.success('✅ Model loaded successfully!')

# File uploader
uploaded_file = st.file_uploader(
    "📷 Upload a pet image", 
    type=['jpg', 'jpeg', 'png'],
    help="Upload an image in JPG, JPEG, or PNG format"
)

# Example images option
st.markdown("### Or try an example:")
col_ex1, col_ex2, col_ex3 = st.columns(3)

example_choice = None
with col_ex1:
    if st.button("🐕 Golden Retriever"):
        example_choice = "golden"
with col_ex2:
    if st.button("🐈 Persian Cat"):
        example_choice = "persian"
with col_ex3:
    if st.button("🐕‍🦺 German Shepherd"):
        example_choice = "shepherd"

if uploaded_file is not None or example_choice:
    if uploaded_file is not None:
        # Open uploaded image
        img = Image.open(uploaded_file)
        source = "Uploaded Image"
    else:
        # For example button (you would need actual example images)
        st.info(f"Example button clicked for {example_choice}. Upload your own image to classify!")
        st.stop()
    
    # Display the image and predictions
    col1, col2 = st.columns([1, 1])
    
    with col1:
        st.image(img, caption=source, use_column_width=True)
    
    with col2:
        # Classify image
        with st.spinner('🔍 Analyzing your pet...'):
            predictions = classify_image(img, model, top_k=5)
        
        st.subheader("🏆 Top Predictions")
        
        # Display predictions
        for i, (imagenet_id, label, score) in enumerate(predictions):
            if score >= confidence_threshold:
                # Format label (remove ID prefix)
                breed_name = label.replace('_', ' ').title()
                
                # Create a visual bar
                st.markdown(f"**{i+1}. {breed_name}**")
                st.progress(float(score))
                st.markdown(f"Confidence: **{score*100:.2f}%**")
                st.markdown("---")
        
        # Check if it's likely a dog or cat
        pet_type = None
        for _, label, _ in predictions:
            label_lower = label.lower()
            if any(x in label_lower for x in ['dog', 'hound', 'terrier', 'retriever', 'poodle', 'shepherd', 'bulldog', 'spaniel', 'collie']):
                pet_type = "dog"
                break
            elif any(x in label_lower for x in ['cat', 'persian', 'siamese', 'tabby']):
                pet_type = "cat"
                break
        
        if pet_type:
            st.success(f"✨ This looks like a **{pet_type.upper()}**!")
        else:
            st.info("💡 Tip: For best results, make sure the pet is clearly visible in the photo.")

else:
    # Display instructions
    st.info("👆 Upload an image to get started!")
    
    # Display some stats
    st.markdown("### 📊 Model Capabilities")
    col_a, col_b, col_c = st.columns(3)
    
    with col_a:
        st.metric("Dog Breeds", "120+")
    with col_b:
        st.metric("Cat Breeds", "Multiple")
    with col_c:
        st.metric("Accuracy", "High")

# Footer
st.markdown("---")
st.markdown("""
<div style='text-align: center'>
    <p>Made with ❤️ using Streamlit and TensorFlow</p>
    <p><small>Model: MobileNetV2 trained on ImageNet dataset</small></p>
</div>
""", unsafe_allow_html=True)