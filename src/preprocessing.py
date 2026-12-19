import os
from pathlib import Path
import numpy as np
import pandas as pd
from PIL import Image

from setup import get_data_dir

IMAGE_EXTENSIONS = (".jpg", ".jpeg", ".png", ".bmp", ".webp")
IMAGE_SIZE = 128
NUM_SUPERPIXELS = 50


def list_sorted_classes(train_dir: Path):
    """Return sorted class folder names from the training directory."""
    train_dir = Path(train_dir)
    if not train_dir.exists():
        raise FileNotFoundError(
            f"Training split directory not found: {train_dir}. "
            "Set the TOMATO_DATA_DIR environment variable or pass --data-dir."
        )
    return sorted([f for f in os.listdir(train_dir) if (train_dir / f).is_dir()])


def load_split_dataframe(split_dir: Path, classes):
    """Index all leaf images across the 10 class subdirectories."""
    split_dir = Path(split_dir)
    class_to_idx = {cls: idx for idx, cls in enumerate(classes)}
    records = []
    for cls in classes:
        class_dir = split_dir / cls
        if class_dir.exists():
            for filename in sorted(os.listdir(class_dir)):
                if filename.lower().endswith(IMAGE_EXTENSIONS):
                    records.append(
                        {
                            "filepath": str(class_dir / filename),
                            "class": cls,
                            "label": class_to_idx[cls],
                        }
                    )
    return pd.DataFrame(records)


def load_train_test_dataframes(data_dir=None):
    """Load fixed 80/20 stratified train (15,064) and test (3,771) DataFrames."""
    root = get_data_dir(data_dir)
    train_dir = root / "train"
    test_dir = root / "test"
    classes = list_sorted_classes(train_dir)
    train_df = load_split_dataframe(train_dir, classes)
    test_df = load_split_dataframe(test_dir, classes)
    return train_df, test_df, classes


def load_and_preprocess_image(filepath, image_size: int = IMAGE_SIZE, scale_minus1_to_1: bool = False):
    """Load an RGB leaf image, resize to 128x128, and scale to [0, 1] (or [-1, 1])."""
    image = Image.open(filepath).convert("RGB").resize((image_size, image_size))
    arr = np.array(image, dtype=np.float32) / 255.0
    if scale_minus1_to_1:
        arr = (arr - 0.5) / 0.5
    return arr
