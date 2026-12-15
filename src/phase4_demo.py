# src/phase4_demo.py
# Purpose: SHOW what each augmentation does (for learning and for the report).

import os
import cv2
import numpy as np
import matplotlib.pyplot as plt

from preprocessing import to_displayable      # resize to 224 + CLAHE
from augmentation import apply_transform, random_augment

DATA_DIR = os.path.join("dataset", "NEU-CLS")
OUTPUT_DIR = "outputs"
os.makedirs(OUTPUT_DIR, exist_ok=True)

# Load one image and prepare it the same way as in training
gray = cv2.imread(os.path.join(DATA_DIR, "Sc_1.bmp"), cv2.IMREAD_GRAYSCALE)
base = to_displayable(gray)                    # 224 x 224, CLAHE applied
print("Base image:", base.shape, base.dtype)

# ---------- Figure 1: each augmentation on its own ----------
effects = [
    ("Original",           {}),
    ("Rotation +15 deg",   {"angle": 15}),
    ("Width shift +0.1",   {"tx": 0.1}),
    ("Height shift +0.1",  {"ty": 0.1}),
    ("Zoom 1.1",           {"zoom": 1.1}),
    ("Horizontal flip",    {"hflip": True}),
    ("Vertical flip",      {"vflip": True}),
    ("Brightness 0.85",    {"brightness": 0.85}),
    ("Brightness 1.15",    {"brightness": 1.15}),
]

fig, axes = plt.subplots(3, 3, figsize=(10, 10))
for ax, (title, params) in zip(axes.flatten(), effects):
    ax.imshow(apply_transform(base, **params), cmap="gray", vmin=0, vmax=255)
    ax.set_title(title, fontsize=11, pad=6)
    ax.axis("off")
plt.suptitle("Each Augmentation Applied Separately (Scratches sample)",
             fontsize=14)
plt.tight_layout()
plt.savefig(os.path.join(OUTPUT_DIR, "phase4_each_augmentation.png"), dpi=150)
plt.close()

# ---------- Figure 2: random combined augmentations ----------
rng = np.random.default_rng(seed=7)            # fixed seed = repeatable demo
fig, axes = plt.subplots(2, 4, figsize=(14, 7.5))
axes[0, 0].imshow(base, cmap="gray", vmin=0, vmax=255)
axes[0, 0].set_title("Original", fontsize=11, pad=6)
for ax in axes.flatten()[1:]:
    aug = random_augment(base, rng)
    ax.imshow(aug, cmap="gray", vmin=0, vmax=255)
    ax.set_title("Random augmentation", fontsize=11, pad=6)
for ax in axes.flatten():
    ax.axis("off")
plt.suptitle("Random Combined Augmentations (as used in training)",
             fontsize=14)
plt.tight_layout()
plt.savefig(os.path.join(OUTPUT_DIR, "phase4_random_augmentations.png"),
            dpi=150)
plt.close()

# ---------- Safety check ----------
test_aug = random_augment(base, rng)
assert test_aug.shape == base.shape and test_aug.dtype == np.uint8
print("Check passed: augmented image keeps shape", test_aug.shape,
      "and dtype", test_aug.dtype)
print("Saved outputs/phase4_each_augmentation.png")
print("Saved outputs/phase4_random_augmentations.png")