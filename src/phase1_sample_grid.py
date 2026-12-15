# src/phase1_sample_grid.py
# Purpose: a clean 2 x 3 grid, one sample per class, good for the report.

import os
import cv2
import matplotlib.pyplot as plt

DATA_DIR = os.path.join("dataset", "NEU-CLS")
OUTPUT_DIR = "outputs"
os.makedirs(OUTPUT_DIR, exist_ok=True)

# (prefix, class name, a sample file)
samples = [
    ("RS", "Rolled-in Scale", "RS_1.bmp"),
    ("Pa", "Patches",         "Pa_1.bmp"),
    ("Cr", "Crazing",         "Cr_1.bmp"),
    ("PS", "Pitted Surface",  "PS_1.bmp"),
    ("In", "Inclusion",       "In_1.bmp"),
    ("Sc", "Scratches",       "Sc_1.bmp"),
]

# 2 rows, 3 columns; the extra space below each image is for the title
fig, axes = plt.subplots(2, 3, figsize=(10, 7))

for ax, (prefix, class_name, filename) in zip(axes.flatten(), samples):
    img = cv2.imread(os.path.join(DATA_DIR, filename), cv2.IMREAD_GRAYSCALE)
    ax.imshow(img, cmap="gray")
    ax.set_title(class_name, fontsize=12, pad=8)   # pad = gap above the image
    ax.axis("off")

plt.suptitle("NEU-CLS Sample Images (one per class)", fontsize=14)
plt.tight_layout()
plt.savefig(os.path.join(OUTPUT_DIR, "phase1_grid_2x3.png"), dpi=150)
print("Saved outputs/phase1_grid_2x3.png")
plt.show()