# src/phase9_gradcam_speed.py
# Purpose: Grad-CAM for all six classes + inference time measurement.

import os
import json
import time
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import tensorflow as tf

from data_loader import load_split
from preprocessing import finalize
from gradcam import load_trained_model, make_gradcam_heatmap, overlay_heatmap

OUT = "outputs"
with open(os.path.join("models", "class_mapping.json")) as f:
    CLASS_NAMES = json.load(f)["class_names"]

model = load_trained_model()
x_test, y_test = load_split("test.csv")        # gray 224x224 images

# ---------- Part A: Grad-CAM, one test image per class ----------
fig, axes = plt.subplots(2, 6, figsize=(20, 7))
for c, cname in enumerate(CLASS_NAMES):
    idx = int(np.where(y_test == c)[0][0])     # first test image of class c
    gray = x_test[idx]
    batch = finalize(gray)[np.newaxis, ...]    # shape (1, 224, 224, 3)

    heat, pred, probs = make_gradcam_heatmap(model, batch)
    overlay = overlay_heatmap(gray, heat)

    axes[0, c].imshow(gray, cmap="gray", vmin=0, vmax=255)
    axes[0, c].set_title(f"True: {cname}", fontsize=10, pad=6)
    axes[1, c].imshow(overlay)
    axes[1, c].set_title(f"Pred: {CLASS_NAMES[pred]}\n{probs[pred]*100:.1f}%",
                         fontsize=10, pad=6)
    axes[0, c].axis("off"); axes[1, c].axis("off")
    print(f"{cname:<16} -> predicted {CLASS_NAMES[pred]:<16} "
          f"confidence {probs[pred]*100:.2f}%")

plt.suptitle("Grad-CAM (top_conv): original (top) and heatmap overlay (bottom)",
             fontsize=14)
plt.tight_layout()
plt.savefig(os.path.join(OUT, "phase9_gradcam_all_classes.png"), dpi=150)
plt.close()
print("Saved outputs/phase9_gradcam_all_classes.png")

# ---------- Part B: inference time per image ----------
def time_inference(device, n=100):
    """Average time (ms) to classify ONE image on the given device."""
    with tf.device(device):
        sample = finalize(x_test[0])[np.newaxis, ...]
        for _ in range(5):                       # warm-up (not timed)
            model(sample, training=False)
        start = time.perf_counter()
        for i in range(n):
            img = finalize(x_test[i % len(x_test)])[np.newaxis, ...]
            model(img, training=False).numpy()
        return (time.perf_counter() - start) / n * 1000

print("\n--- Inference time (model prediction + final preprocessing step) ---")
cpu_ms = time_inference("/CPU:0")
print(f"CPU: {cpu_ms:.1f} ms per image   "
      f"({'below' if cpu_ms < 100 else 'ABOVE'} the 100 ms target)")

gpus = tf.config.list_physical_devices("GPU")
if gpus:
    gpu_ms = time_inference("/GPU:0")
    print(f"GPU: {gpu_ms:.1f} ms per image   "
          f"({'below' if gpu_ms < 100 else 'ABOVE'} the 100 ms target)")
else:
    gpu_ms = None
    print("GPU: not available on this machine")

with open(os.path.join(OUT, "phase9_inference_time.json"), "w") as f:
    json.dump({"cpu_ms_per_image": cpu_ms, "gpu_ms_per_image": gpu_ms}, f,
              indent=2)
print("Saved outputs/phase9_inference_time.json")