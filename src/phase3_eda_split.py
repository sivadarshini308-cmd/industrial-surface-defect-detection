# src/phase3_eda_split.py
# Purpose: EDA + stratified train/val/test split + class weights.
# Output: CSV files listing which image belongs to which split.

import os
import re
import json
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from sklearn.model_selection import train_test_split
from sklearn.utils.class_weight import compute_class_weight

DATA_DIR = os.path.join("dataset", "NEU-CLS")
OUTPUT_DIR = "outputs"
SPLIT_DIR = "dataset"          # CSV files will be saved here
os.makedirs(OUTPUT_DIR, exist_ok=True)

PREFIX_TO_CLASS = {
    "RS": "Rolled-in Scale",
    "Pa": "Patches",
    "Cr": "Crazing",
    "PS": "Pitted Surface",
    "In": "Inclusion",
    "Sc": "Scratches",
}

# The model works with numbers, so each class gets a fixed number 0..5.
# We keep this order everywhere in the project (training, Flask app).
CLASS_NAMES = list(PREFIX_TO_CLASS.values())
CLASS_TO_INDEX = {name: i for i, name in enumerate(CLASS_NAMES)}

# ---------- Step 1: build a table of (filename, label) ----------
pattern = re.compile(r"^([A-Za-z]+)_(\d+)\.bmp$", re.IGNORECASE)
rows = []
for filename in sorted(os.listdir(DATA_DIR)):
    m = pattern.match(filename)
    if m and m.group(1) in PREFIX_TO_CLASS:
        class_name = PREFIX_TO_CLASS[m.group(1)]
        rows.append({
            "filename": filename,
            "class_name": class_name,
            "label": CLASS_TO_INDEX[class_name],
        })

df = pd.DataFrame(rows)
print("Total images:", len(df))

# ---------- Step 2: class distribution + imbalance check ----------
counts = df["class_name"].value_counts().reindex(CLASS_NAMES)
print("\nImages per class:")
print(counts.to_string())

imbalance_ratio = counts.max() / counts.min()
print(f"\nImbalance ratio (largest / smallest): {imbalance_ratio:.2f}")
if imbalance_ratio < 1.5:
    print("Conclusion: the dataset is balanced.")
else:
    print("Conclusion: the dataset is imbalanced; class weights matter.")

plt.figure(figsize=(9, 5))
bars = plt.bar(counts.index, counts.values, color="steelblue")
plt.bar_label(bars)                      # write the number on each bar
plt.title("Number of Images per Class")
plt.ylabel("Number of images")
plt.xticks(rotation=20)
plt.ylim(0, counts.max() * 1.15)
plt.tight_layout()
plt.savefig(os.path.join(OUTPUT_DIR, "phase3_class_distribution.png"), dpi=150)
plt.close()

# ---------- Step 3: stratified split 70 / 15 / 15 ----------
# First: take 70% for training, 30% temporarily set aside.
train_df, temp_df = train_test_split(
    df, test_size=0.30, stratify=df["label"], random_state=42)
# Then: split the 30% into half/half -> 15% validation, 15% test.
val_df, test_df = train_test_split(
    temp_df, test_size=0.50, stratify=temp_df["label"], random_state=42)

print(f"\nTrain: {len(train_df)}  Validation: {len(val_df)}  "
      f"Test: {len(test_df)}")

# Verify each split has the same class proportions
split_table = pd.DataFrame({
    "Train": train_df["class_name"].value_counts(),
    "Validation": val_df["class_name"].value_counts(),
    "Test": test_df["class_name"].value_counts(),
}).reindex(CLASS_NAMES)
print("\nImages per class in each split:")
print(split_table.to_string())

# Check that no image appears in two splits (no data leakage)
assert not set(train_df.filename) & set(val_df.filename)
assert not set(train_df.filename) & set(test_df.filename)
assert not set(val_df.filename) & set(test_df.filename)
print("\nLeakage check passed: no image is in more than one split.")

# Save the splits so every later phase uses exactly the same ones
train_df.to_csv(os.path.join(SPLIT_DIR, "train.csv"), index=False)
val_df.to_csv(os.path.join(SPLIT_DIR, "val.csv"), index=False)
test_df.to_csv(os.path.join(SPLIT_DIR, "test.csv"), index=False)

# Save the class mapping (also needed later by the Flask app)
os.makedirs("models", exist_ok=True)
with open(os.path.join("models", "class_mapping.json"), "w") as f:
    json.dump({"class_names": CLASS_NAMES,
               "class_to_index": CLASS_TO_INDEX}, f, indent=2)

# ---------- Step 4: class weights (computed from TRAINING labels only) ----------
weights = compute_class_weight(
    class_weight="balanced",
    classes=np.arange(len(CLASS_NAMES)),
    y=train_df["label"].values,
)
class_weights = {i: float(w) for i, w in enumerate(weights)}
print("\nClass weights:")
for i, name in enumerate(CLASS_NAMES):
    print(f"  {i} - {name:<16} weight = {class_weights[i]:.3f}")

with open(os.path.join("models", "class_weights.json"), "w") as f:
    json.dump(class_weights, f, indent=2)

# ---------- Step 5: 2 x 3 sample grid (one random train image per class) ----------
fig, axes = plt.subplots(2, 3, figsize=(10, 7))
import cv2
for ax, class_name in zip(axes.flatten(), CLASS_NAMES):
    fname = (train_df[train_df["class_name"] == class_name]
             .sample(1, random_state=1)["filename"].iloc[0])
    img = cv2.imread(os.path.join(DATA_DIR, fname), cv2.IMREAD_GRAYSCALE)
    ax.imshow(img, cmap="gray", vmin=0, vmax=255)
    ax.set_title(class_name, fontsize=12, pad=8)
    ax.axis("off")
plt.suptitle("Sample Training Images (2 x 3 grid)", fontsize=14)
plt.tight_layout()
plt.savefig(os.path.join(OUTPUT_DIR, "phase3_sample_grid.png"), dpi=150)
plt.close()
print("\nSaved figures to outputs/ and CSVs to dataset/")