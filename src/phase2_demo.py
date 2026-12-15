# src/phase2_demo.py
# Purpose: demonstrate preprocessing with before/after pictures
# and print shapes and pixel value ranges.

import os
import cv2
import numpy as np
import matplotlib.pyplot as plt

from preprocessing import (load_and_preprocess, to_displayable,
                           IMG_SIZE)

DATA_DIR = os.path.join("dataset", "NEU-CLS")
OUTPUT_DIR = "outputs"
os.makedirs(OUTPUT_DIR, exist_ok=True)

samples = [
    ("Rolled-in Scale", "RS_1.bmp"),
    ("Patches",         "Pa_1.bmp"),
    ("Crazing",         "Cr_1.bmp"),
    ("Pitted Surface",  "PS_1.bmp"),
    ("Inclusion",       "In_1.bmp"),
    ("Scratches",       "Sc_1.bmp"),
]

# ---------- Part A: numbers check on one image ----------
path = os.path.join(DATA_DIR, "Cr_1.bmp")
original = cv2.imread(path, cv2.IMREAD_GRAYSCALE)
processed = load_and_preprocess(path)

print("Original  shape:", original.shape, " dtype:", original.dtype,
      " min/max:", original.min(), "/", original.max())
print("Processed shape:", processed.shape, " dtype:", processed.dtype,
      " min/max:", processed.min(), "/", processed.max())

# ---------- Part B: before and after pictures ----------
# Top row = original, bottom row = after resize + CLAHE
fig, axes = plt.subplots(2, 6, figsize=(18, 6.5))

for col, (class_name, filename) in enumerate(samples):
    img = cv2.imread(os.path.join(DATA_DIR, filename),
                     cv2.IMREAD_GRAYSCALE)
    after = to_displayable(img)

    axes[0, col].imshow(img, cmap="gray", vmin=0, vmax=255)
    axes[0, col].set_title(f"{class_name}\nBefore (200x200)", fontsize=10)
    axes[0, col].axis("off")

    axes[1, col].imshow(after, cmap="gray", vmin=0, vmax=255)
    axes[1, col].set_title("After (224x224 + CLAHE)", fontsize=10)
    axes[1, col].axis("off")

plt.suptitle("Preprocessing: Before vs After", fontsize=14)
plt.tight_layout()
plt.savefig(os.path.join(OUTPUT_DIR, "phase2_before_after.png"), dpi=150)
print("Saved outputs/phase2_before_after.png")
plt.show()