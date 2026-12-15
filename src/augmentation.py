# src/augmentation.py
# Purpose: data augmentation functions (used ONLY on training images).

import cv2
import numpy as np


def apply_transform(img, angle=0.0, zoom=1.0, tx=0.0, ty=0.0,
                    hflip=False, vflip=False, brightness=1.0):
    """
    Apply ONE exact set of changes to a gray uint8 image.
    angle      : rotation in degrees
    zoom       : 1.0 = no change, 1.1 = zoom in 10%, 0.9 = zoom out 10%
    tx, ty     : shift as a fraction of width / height (0.1 = 10%)
    hflip/vflip: mirror left-right / up-down
    brightness : 1.0 = no change, 1.15 = 15% brighter
    """
    h, w = img.shape[:2]

    # One matrix that does rotation + zoom around the image center
    matrix = cv2.getRotationMatrix2D((w / 2, h / 2), angle, zoom)
    # Add the shift (convert fraction to pixels)
    matrix[0, 2] += tx * w
    matrix[1, 2] += ty * h

    # BORDER_REFLECT_101 fills empty corners by mirroring the image edge
    out = cv2.warpAffine(img, matrix, (w, h),
                         flags=cv2.INTER_LINEAR,
                         borderMode=cv2.BORDER_REFLECT_101)

    if hflip:
        out = cv2.flip(out, 1)      # 1 = flip left-right
    if vflip:
        out = cv2.flip(out, 0)      # 0 = flip up-down

    # Brightness: multiply every pixel, then keep values inside 0..255
    out = np.clip(out.astype("float32") * brightness, 0, 255)
    return out.astype("uint8")


def random_augment(img, rng=None):
    """Pick random values inside the allowed ranges and apply them."""
    if rng is None:
        rng = np.random.default_rng()
    return apply_transform(
        img,
        angle=rng.uniform(-15, 15),          # rotation +-15 degrees
        zoom=rng.uniform(0.9, 1.1),          # zoom 0.1
        tx=rng.uniform(-0.1, 0.1),           # width shift 0.1
        ty=rng.uniform(-0.1, 0.1),           # height shift 0.1
        hflip=rng.random() < 0.5,            # 50% chance
        vflip=rng.random() < 0.5,            # 50% chance
        brightness=rng.uniform(0.85, 1.15),  # brightness range
    )