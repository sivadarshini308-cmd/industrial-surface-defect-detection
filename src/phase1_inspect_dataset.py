# src/phase1_inspect_dataset.py
# Purpose: Phase 1 - understand the NEU-CLS dataset before using it.
#   1. Find the class of every image from its filename
#   2. Count images per class
#   3. Check image size, color mode and format
#   4. Show and save sample images from each class

import os
import re                      # "regular expressions": pattern matching for text
from collections import Counter

import cv2                     # OpenCV: reads images
import matplotlib.pyplot as plt

# ---------- Settings ----------
DATA_DIR = os.path.join("dataset", "NEU-CLS")   # where the images are
OUTPUT_DIR = "outputs"                           # where we save pictures
os.makedirs(OUTPUT_DIR, exist_ok=True)           # create the folder if missing

# Our guess of what each filename prefix means (the script will verify this)
PREFIX_TO_CLASS = {
    "RS": "Rolled-in Scale",
    "Pa": "Patches",
    "Cr": "Crazing",
    "PS": "Pitted Surface",
    "In": "Inclusion",
    "Sc": "Scratches",
}

# ---------- Step 1: find all image files and read their prefix ----------
# Pattern means: letters + "_" + digits + ".bmp"   e.g. Cr_10.bmp
pattern = re.compile(r"^([A-Za-z]+)_(\d+)\.bmp$", re.IGNORECASE)

images_by_prefix = {}      # example: {"Cr": ["Cr_1.bmp", "Cr_2.bmp", ...]}
ignored_files = []         # files that do not match (like Thumbs.db)

for filename in sorted(os.listdir(DATA_DIR)):
    match = pattern.match(filename)
    if match:
        prefix = match.group(1)                       # the letters, e.g. "Cr"
        images_by_prefix.setdefault(prefix, []).append(filename)
    else:
        ignored_files.append(filename)

print("=" * 60)
print("STEP 1: Prefixes found in filenames")
print("=" * 60)
print("Ignored files (not images):", ignored_files)
print("Prefixes found:", sorted(images_by_prefix.keys()))

# Warn if something differs from what we expected
unknown = set(images_by_prefix) - set(PREFIX_TO_CLASS)
missing = set(PREFIX_TO_CLASS) - set(images_by_prefix)
if unknown:
    print("WARNING - unexpected prefixes:", unknown)
if missing:
    print("WARNING - expected prefixes not found:", missing)

# ---------- Step 2: count images per class ----------
print("\n" + "=" * 60)
print("STEP 2: Number of images per class")
print("=" * 60)
total = 0
for prefix, class_name in PREFIX_TO_CLASS.items():
    count = len(images_by_prefix.get(prefix, []))
    total += count
    print(f"{prefix:>3}  {class_name:<18} {count} images")
print(f"Total: {total} images")

# ---------- Step 3: check image size, channels and readability ----------
print("\n" + "=" * 60)
print("STEP 3: Image dimensions, color mode and format")
print("=" * 60)
shape_counter = Counter()      # counts each (height, width, channels) combination
dtype_counter = Counter()      # data type of pixels (usually uint8 = 0..255)
unreadable = []                # images OpenCV fails to open

for prefix, file_list in images_by_prefix.items():
    for filename in file_list:
        path = os.path.join(DATA_DIR, filename)
        # IMREAD_UNCHANGED = load exactly as stored (do not force color/gray)
        img = cv2.imread(path, cv2.IMREAD_UNCHANGED)
        if img is None:
            unreadable.append(filename)
            continue
        # A grayscale image has 2 dimensions; a color image has 3
        channels = 1 if img.ndim == 2 else img.shape[2]
        shape_counter[(img.shape[0], img.shape[1], channels)] += 1
        dtype_counter[str(img.dtype)] += 1

print("Shapes found (height, width, channels): count")
for shape, count in shape_counter.items():
    print(f"   {shape}: {count} images")
print("Pixel data type:", dict(dtype_counter))
print("Unreadable images:", unreadable if unreadable else "None")
print("File format: .bmp")

# ---------- Step 4: show sample images from each class ----------
print("\n" + "=" * 60)
print("STEP 4: Sample images (saved to outputs/phase1_samples.png)")
print("=" * 60)

SAMPLES_PER_CLASS = 3
fig, axes = plt.subplots(6, SAMPLES_PER_CLASS, figsize=(9, 18))

for row, (prefix, class_name) in enumerate(PREFIX_TO_CLASS.items()):
    file_list = images_by_prefix.get(prefix, [])
    for col in range(SAMPLES_PER_CLASS):
        ax = axes[row, col]
        ax.axis("off")                          # hide the axis numbers
        if col < len(file_list):
            img = cv2.imread(os.path.join(DATA_DIR, file_list[col]),
                             cv2.IMREAD_UNCHANGED)
            ax.imshow(img, cmap="gray")         # show in gray colors
            ax.set_title(f"{class_name}\n{file_list[col]}", fontsize=8)

plt.tight_layout()
plt.savefig(os.path.join(OUTPUT_DIR, "phase1_samples.png"), dpi=150)
print("Saved. Close the picture window to finish the script.")
plt.show()