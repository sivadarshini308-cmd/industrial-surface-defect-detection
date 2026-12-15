# src/preprocessing.py
# Purpose: preprocessing functions used in the WHOLE project.
# Keeping them in one file means training and the Flask app
# always treat images in exactly the same way.

import cv2
import numpy as np
from keras.applications.efficientnet import preprocess_input

IMG_SIZE = 224   # EfficientNetB0 input size (width and height)


def apply_clahe(gray_img, clip_limit=2.0, tile_grid=(8, 8)):
    """
    Improve local contrast of a GRAYSCALE uint8 image.
    clip_limit : how strongly contrast may be boosted (higher = stronger)
    tile_grid  : image is split into 8 x 8 small tiles, each is enhanced
    """
    clahe = cv2.createCLAHE(clipLimit=clip_limit, tileGridSize=tile_grid)
    return clahe.apply(gray_img)


def load_and_preprocess(path):
    """
    Full pipeline for ONE image file.
    Returns a float32 array of shape (224, 224, 3), ready for the model.
    """
    # 1. Read as grayscale (2D array of 0..255)
    gray = cv2.imread(path, cv2.IMREAD_GRAYSCALE)
    if gray is None:
        raise ValueError(f"Could not read image: {path}")
    return preprocess_gray(gray)


def preprocess_gray(gray):
    """Same pipeline, but starting from an already-loaded gray image."""
    # 2. Resize to 224 x 224. INTER_AREA/LINEAR both fine; LINEAR is
    #    a good default for enlarging a little (200 -> 224).
    resized = cv2.resize(gray, (IMG_SIZE, IMG_SIZE),
                         interpolation=cv2.INTER_LINEAR)

    # 3. CLAHE contrast enhancement (needs uint8 gray, so BEFORE 3 channels)
    enhanced = apply_clahe(resized)

    # 4. Copy the gray channel 3 times -> shape (224, 224, 3)
    rgb = cv2.cvtColor(enhanced, cv2.COLOR_GRAY2RGB)

    # 5. Convert to float32 and apply EfficientNet's preprocess_input
    rgb = rgb.astype("float32")
    return preprocess_input(rgb)


def to_displayable(gray_img):
    """Helper used only for showing pictures: resize + CLAHE, still gray."""
    resized = cv2.resize(gray_img, (IMG_SIZE, IMG_SIZE),
                         interpolation=cv2.INTER_LINEAR)
    return apply_clahe(resized)

#CNN
def finalize(gray_224):
    """
    Last steps of the pipeline, for an image that is ALREADY
    224x224 + CLAHE (+ augmentation, for training):
    gray -> 3 channels -> float32 -> preprocess_input
    """
    rgb = cv2.cvtColor(gray_224, cv2.COLOR_GRAY2RGB).astype("float32")
    return preprocess_input(rgb)