# app.py
import streamlit as st
import torch
import torch.nn as nn
import torch.nn.functional as F
import torchvision.transforms as T
from PIL import Image
import numpy as np
import math
import tempfile
import os
import time

# Set page config
st.set_page_config(
    page_title="Tiger Recognition System",
    page_icon="🐯",
    layout="wide",
    initial_sidebar_state="expanded"
)

# Add custom CSS
st.markdown("""
<style>
    .main-header {
        font-size: 3rem;
        color: #FF4B4B;
        text-align: center;
    }
    .result-box {
        background-color: #000000;
        padding: 2rem;
        border-radius: 10px;
        margin: 1rem 0;
        text-align: center;
        border: 3px solid #FF4B4B;
    }
    .same-tiger {
        color: #00FF00;
        font-size: 2.5rem;
        font-weight: bold;
    }
    .different-tigers {
        color: #FF4B4B;
        font-size: 2.5rem;
        font-weight: bold;
    }
    .stButton button {
        background-color: #FF4B4B;
        color: white;
        font-weight: bold;
    }
    .camera-container {
        border: 2px dashed #FF4B4B;
        border-radius: 10px;
        padding: 20px;
        text-align: center;
        margin-bottom: 20px;
    }
    .image-container {
        background-color: #000000;
        padding: 10px;
        border-radius: 10px;
        margin-bottom: 10px;
    }
</style>
""", unsafe_allow_html=True)

# Simplified model for demo purposes
class TigerRecognitionModel(nn.Module):
    def __init__(self):
        super(TigerRecognitionModel, self).__init__()
        # Simple feature extractor (in a real app, you'd use a pretrained model)
        self.conv1 = nn.Conv2d(3, 32, kernel_size=3, stride=1, padding=1)
        self.conv2 = nn.Conv2d(32, 64, kernel_size=3, stride=1, padding=1)
        self.fc = nn.Linear(64 * 56 * 56, 512)  # Simple embedding
        
    def forward(self, x):
        x = F.relu(self.conv1(x))
        x = F.max_pool2d(x, 2)
        x = F.relu(self.conv2(x))
        x = F.max_pool2d(x, 2)
        x = x.view(x.size(0), -1)
        x = self.fc(x)
        return x

# Function to get image embedding
def get_embedding(image, model, transform, device='cpu'):
    model.eval()
    img = transform(image).unsqueeze(0)
    img = img.to(device)
    with torch.no_grad():
        embedding = model(img).cpu().numpy()
    embedding = embedding / np.linalg.norm(embedding)
    return embedding

# Function to compare two images
def compare_images(image1, image2, model, transform, threshold=0.6, device='cpu'):
    embed_1 = get_embedding(image1, model, transform, device)
    embed_2 = get_embedding(image2, model, transform, device)
    
    similarity = np.dot(embed_1, embed_2.T)[0][0]
    
    prediction = "SAME TIGER" if similarity > threshold else "DIFFERENT TIGERS"
    
    # Calculate confidence score
    if prediction == "SAME TIGER":
        confidence = min(100, max(0, (similarity - threshold) / (1 - threshold) * 100))
    else:
        confidence = min(100, max(0, (threshold - similarity) / threshold * 100))
    
    return similarity, prediction, confidence

# Function to load model
@st.cache_resource
def load_model(device='cpu'):
    try:
        model = TigerRecognitionModel()
        model.to(device)
        model.eval()
        return model
    except Exception as e:
        st.error(f"Error loading model: {str(e)}")
        return None

# Function to display simple comparison results
def display_simple_result(prediction):
    # Create a container with black background for result
    if prediction == "SAME TIGER":
        result_html = f"""
        <div class="result-box">
            <p class="same-tiger">SAME TIGER</p>
        </div>
        """
    else:
        result_html = f"""
        <div class="result-box">
            <p class="different-tigers">DIFFERENT TIGERS</p>
        </div>
        """
    
    st.markdown(result_html, unsafe_allow_html=True)
    
    # Add emoji based on result
    if prediction == "SAME TIGER":
        st.success("✅ These images show the same tiger!")
    else:
        st.info("❌ These images show different tigers!")

# Initialize session state variables
def init_session_state():
    if 'threshold' not in st.session_state:
        st.session_state.threshold = 0.6
    if 'model' not in st.session_state:
        device = 'cuda' if torch.cuda.is_available() else 'cpu'
        st.session_state.model = load_model(device)
        st.session_state.device = device
    if 'camera_countdown' not in st.session_state:
        st.session_state.camera_countdown = 0
    if 'img1_path' not in st.session_state:
        st.session_state.img1_path = None
    if 'img2_path' not in st.session_state:
        st.session_state.img2_path = None
    if 'img1_display' not in st.session_state:
        st.session_state.img1_display = None
    if 'img2_display' not in st.session_state:
        st.session_state.img2_display = None
    if 'img1_captured' not in st.session_state:
        st.session_state.img1_captured = False
    if 'img2_captured' not in st.session_state:
        st.session_state.img2_captured = False

# Main app function
def main():
    st.title("🐯 Tiger Recognition System")
    st.markdown("Upload two tiger images or use your camera to check if they show the same individual")
    
    # Initialize session state
    init_session_state()
    
    # Sidebar for settings
    with st.sidebar:
        st.header("Settings")
        st.session_state.threshold = st.slider(
            "Similarity Threshold", 
            min_value=0.0, 
            max_value=1.0, 
            value=0.6, 
            step=0.05,
            help="Higher values require more similarity to classify as the same tiger"
        )
        
        # Add a button to clear all images
        if st.button("🗑️ Clear All Images"):
            st.session_state.img1_path = None
            st.session_state.img2_path = None
            st.session_state.img1_display = None
            st.session_state.img2_display = None
            st.session_state.img1_captured = False
            st.session_state.img2_captured = False
            st.rerun()
        
        st.markdown("---")
        st.markdown("### How it works")
        st.info("""
        1. Upload two tiger images or capture them with your camera
        2. The system extracts unique features from each image
        3. Compares the features using advanced AI
        4. Determines if they show the same tiger
        """)
        
        st.markdown("### Tips for best results")
        st.info("""
        - Use clear, high-quality images
        - Ensure tigers are facing similar directions
        - Show distinctive stripe patterns clearly
        - Avoid blurry or heavily obscured images
        """)
    
    # Image input method selection
    input_method = st.radio(
        "How would you like to provide images?",
        ["Upload images", "Use camera"],
        horizontal=True
    )
    
    if input_method == "Upload images":
        # File upload section
        st.markdown("## Upload Tiger Images")
        col1, col2 = st.columns(2)
        
        with col1:
            st.subheader("First Tiger")
            img1_file = st.file_uploader("Upload image 1", type=['jpg', 'jpeg', 'png'], key="img1")
            if img1_file:
                st.session_state.img1_path = img1_file
                st.session_state.img1_display = Image.open(img1_file).convert('RGB')
                st.image(st.session_state.img1_display, use_column_width=True)
        
        with col2:
            st.subheader("Second Tiger")
            img2_file = st.file_uploader("Upload image 2", type=['jpg', 'jpeg', 'png'], key="img2")
            if img2_file:
                st.session_state.img2_path = img2_file
                st.session_state.img2_display = Image.open(img2_file).convert('RGB')
                st.image(st.session_state.img2_display, use_column_width=True)
    
    else:  # Use camera
        st.markdown("## Capture Tiger Images")
        
        col1, col2 = st.columns(2)
        
        with col1:
            st.markdown("### First Tiger")
            st.markdown('<div class="camera-container">', unsafe_allow_html=True)
            
            # Use Streamlit's native camera input
            img1_camera = st.camera_input("Take a picture of first tiger", key="cam1")
            if img1_camera is not None:
                st.session_state.img1_path = img1_camera
                st.session_state.img1_display = Image.open(img1_camera).convert('RGB')
                st.session_state.img1_captured = True
                st.rerun()
            
            st.markdown('</div>', unsafe_allow_html=True)
            
            if st.session_state.img1_captured and st.session_state.img1_display is not None:
                st.image(st.session_state.img1_display, caption="Captured Tiger 1", use_column_width=True)
                if st.button("❌ Remove Image 1", key="remove1"):
                    st.session_state.img1_path = None
                    st.session_state.img1_display = None
                    st.session_state.img1_captured = False
                    st.rerun()
        
        with col2:
            st.markdown("### Second Tiger")
            st.markdown('<div class="camera-container">', unsafe_allow_html=True)
            
            # Use Streamlit's native camera input
            img2_camera = st.camera_input("Take a picture of second tiger", key="cam2")
            if img2_camera is not None:
                st.session_state.img2_path = img2_camera
                st.session_state.img2_display = Image.open(img2_camera).convert('RGB')
                st.session_state.img2_captured = True
                st.rerun()
            
            st.markdown('</div>', unsafe_allow_html=True)
            
            if st.session_state.img2_captured and st.session_state.img2_display is not None:
                st.image(st.session_state.img2_display, caption="Captured Tiger 2", use_column_width=True)
                if st.button("❌ Remove Image 2", key="remove2"):
                    st.session_state.img2_path = None
                    st.session_state.img2_display = None
                    st.session_state.img2_captured = False
                    st.rerun()
    
    # Compare button - only show if both images are available
    if (st.session_state.img1_path is not None) and (st.session_state.img2_path is not None):
        if st.button("🐅 Compare Tigers", type="primary", use_container_width=True):
            with st.spinner("Analyzing tiger patterns..."):
                try:
                    # Load images
                    if input_method == "Upload images":
                        image1 = Image.open(st.session_state.img1_path).convert('RGB')
                        image2 = Image.open(st.session_state.img2_path).convert('RGB')
                    else:
                        image1 = st.session_state.img1_display
                        image2 = st.session_state.img2_display
                    
                    # Get transforms
                    transform = T.Compose([
                        T.Resize((224, 224)),
                        T.ToTensor(),
                        T.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225])
                    ])
                    
                    # Compare images
                    similarity, prediction, confidence = compare_images(
                        image1, image2, 
                        st.session_state.model, 
                        transform, 
                        st.session_state.threshold,
                        st.session_state.device
                    )
                    
                    # Display simple result
                    display_simple_result(prediction)
                    
                    # Add expander for technical details (optional)
                    with st.expander("View Technical Details"):
                        st.markdown(f"""
                        - **Similarity Score**: {similarity:.4f}
                        - **Threshold**: {st.session_state.threshold}
                        - **Confidence**: {confidence:.2f}%
                        - **Device**: {st.session_state.device.upper()}
                        """)
                        
                except Exception as e:
                    st.error(f"Error processing images: {str(e)}")
    else:
        # Show message if images are missing
        if input_method == "Use camera":
            if st.session_state.img1_path is None or st.session_state.img2_path is None:
                st.info("📸 Please capture both tiger images to compare them")

if __name__ == "__main__":
    main()