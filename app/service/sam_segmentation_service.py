import torch
import os
import base64
import io
import numpy as np
from PIL import Image
from ultralytics import SAM
import requests

device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

# Global model instance
_model = None

def get_model():
    global _model
    if _model is None:
        print("Loading SAM model...")
        _model = SAM("sam2.1_b.pt")
        _model.info()
        print("Model loaded successfully!")
    return _model

def load_image_from_url(url: str) -> np.ndarray:
    try:
        print(f"Loading image from URL: {url}")
        response = requests.get(url)
        response.raise_for_status()
        image = Image.open(io.BytesIO(response.content))
        return np.array(image)
    except Exception as e:
        print(f"Error loading image from URL: {e}")
        raise

def load_image_from_base64(base64_string: str) -> np.ndarray:
    try:
        if ',' in base64_string:
            base64_string = base64_string.split(',')[1]
        
        image_data = base64.b64decode(base64_string)
        image = Image.open(io.BytesIO(image_data))
        return np.array(image)
    except Exception as e:
        print(f"Error loading image from base64: {e}")
        raise

def sam_segment_image(image, boxes=None):
    model = get_model()
    if isinstance(image, str):
        if image.startswith('http://') or image.startswith('https://'):
            image = load_image_from_url(image)
        elif image.startswith('data:image') or len(image) > 1000:  
            image = load_image_from_base64(image)
    
    print(f"Image type after loading: {type(image)}")
    print(f"Image shape: {image.shape if isinstance(image, np.ndarray) else 'Not numpy array'}")
    
    if boxes:
        results = model(image, bboxes=boxes)
        print(f"Segmentation with boxes completed. {results[0].masks} masks generated.")
        return "Segmentation with boxes completed."