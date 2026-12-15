# src/phase9_speed_check.py
# Purpose: careful inference timing that prints what is happening.

import os
os.environ["TF_ENABLE_ONEDNN_OPTS"] = "0"     # must be BEFORE importing tensorflow

import json
import time
import numpy as np
import tensorflow as tf

from data_loader import load_split
from preprocessing import finalize
from gradcam import load_trained_model

print("CPU cores seen by Python:", os.cpu_count())

model = load_trained_model()
x_test, _ = load_split("test.csv")

@tf.function(input_signature=[tf.TensorSpec([None, 224, 224, 3], tf.float32)])
def predict_fn(x):
    return model(x, training=False)

def one(i):
    return tf.constant(finalize(x_test[i % len(x_test)])[np.newaxis, ...])

# ---- warm-up (first calls compile the graph, so they are slow) ----
for k in range(3):
    t = time.perf_counter()
    predict_fn(one(k)).numpy()
    print(f"warm-up {k+1}: {(time.perf_counter() - t) * 1000:.0f} ms")

# ---- 20 single-image timings, printed one by one ----
times = []
for i in range(20):
    x = one(i)
    t = time.perf_counter()
    predict_fn(x).numpy()
    ms = (time.perf_counter() - t) * 1000
    times.append(ms)
    print(f"image {i+1:2d}: {ms:8.1f} ms")
    if ms > 20000:
        print("Stopping: a single image took over 20 seconds, "
              "something is wrong with the machine state.")
        break

print(f"\nSingle image  median: {np.median(times):.1f} ms | "
      f"mean: {np.mean(times):.1f} ms | min: {np.min(times):.1f} ms")

# ---- batch of 32 (images per second is how servers measure speed) ----
batch = tf.constant(np.stack([finalize(x_test[i]) for i in range(32)]))
predict_fn(batch).numpy()                        # warm-up for this shape
t = time.perf_counter()
predict_fn(batch).numpy()
batch_ms = (time.perf_counter() - t) * 1000
print(f"Batch of 32   : {batch_ms:.0f} ms total = "
      f"{batch_ms / 32:.1f} ms per image")

with open(os.path.join("outputs", "phase9_inference_time.json"), "w") as f:
    json.dump({"single_median_ms": float(np.median(times)),
               "single_mean_ms": float(np.mean(times)),
               "batch32_ms_per_image": batch_ms / 32,
               "gpu": "not available (native Windows TensorFlow)"}, f, indent=2)
print("Saved outputs/phase9_inference_time.json")