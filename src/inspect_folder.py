# src/inspect_folder.py
# Purpose: show how the dataset folder is organized, without assuming anything.

import os
from collections import Counter

# Path to the dataset folder. "dataset" is relative to where we run the command.
DATASET_DIR = "dataset"

# os.walk visits every folder, subfolder and file, one by one.
for folder_path, subfolders, files in os.walk(DATASET_DIR):
    # Count how many files of each extension (.bmp, .jpg ...) are in this folder
    extensions = Counter(os.path.splitext(f)[1].lower() for f in files)

    # Use the folder depth to indent the printout like a tree
    depth = folder_path.replace(DATASET_DIR, "").count(os.sep)
    indent = "    " * depth

    print(f"{indent}{os.path.basename(folder_path) or DATASET_DIR}/  "
          f"-> {len(files)} files {dict(extensions)}")

    # Show up to 3 example filenames so we can see the naming pattern
    for example in files[:3]:
        print(f"{indent}    e.g. {example}")