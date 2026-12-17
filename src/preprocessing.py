import os
import random
import numpy as np
import pandas as pd

from PIL import Image

INPUT_DIR = r"C:\Users\Utkarsh Sah\OneDrive\Desktop\Btech_Proj\Tomato Leaf Disease"
TRAIN_DIR = os.path.join(INPUT_DIR, "train")
TEST_DIR = os.path.join(INPUT_DIR, "test")
IMAGE_EXTENSIONS = (".jpg", ".jpeg", ".png", ".bmp", ".webp")

# Create class label mappings
classes = sorted([f for f in os.listdir(TRAIN_DIR) if os.path.isdir(os.path.join(TRAIN_DIR, f))])
class_to_idx = {cls: idx for idx, cls in enumerate(classes)}
idx_to_class = {idx: cls for cls, idx in class_to_idx.items()}

def load_dataset(directory):
    records = []
    for cls in classes:
        class_dir = os.path.join(directory, cls)
        if os.path.exists(class_dir):
            for filename in os.listdir(class_dir):
                if filename.lower().endswith(IMAGE_EXTENSIONS):
                    records.append({
                        "filepath": os.path.join(class_dir, filename),
                        "class": cls,
                        "label": class_to_idx[cls]
                    })
    return pd.DataFrame(records)

# Generate DataFrames
train_df = load_dataset(TRAIN_DIR)
test_df = load_dataset(TEST_DIR)

'''print(f"Train samples: {len(train_df)} | Test samples: {len(test_df)} | Classes: {len(classes)}")'''





IMAGE_SIZE = 128
NUM_SUPERPIXELS = 50

print("Image size:", IMAGE_SIZE)
print("Superpixels:", NUM_SUPERPIXELS)

def load_and_preprocess_image(filepath):
    # Load image and ensure 3-channel RGB format
    image = Image.open(filepath).convert("RGB")
    
    # Resize to target dimensions
    image = image.resize((IMAGE_SIZE, IMAGE_SIZE))
    
    # Convert PIL Image to NumPy array and scale to [0, 1]
    image = np.array(image, dtype=np.float32) / 255.0
    
    # Normalize from [0, 1] to [-1, 1]
    image = (image - 0.5) / 0.5
    
    return image