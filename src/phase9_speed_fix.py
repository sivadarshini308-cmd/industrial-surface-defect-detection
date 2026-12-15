# src/phase9_speed_fix.py
# Purpose: a fair inference-time measurement using a compiled function.

import os
import json
import time
import numpy as np
import tensorflow as tf

from data_loader import load_split
from preprocessing import finalize
from gradcam import load_trained_model

OUT = "outputs"
model = load_trained_model()
x_test, _ = load_split("test.csv")

# tf.function compiles the model into a fast graph (like real deployment)
@tf.function
def predict_fn(x):
    return model(x, training=False)

def measure(device, n=100):
    with tf.device(device):
        sample = tf.constant(finalize(x_test[0])[np.newaxis, ...])
        for _ in range(20):                      # longer warm-up, not timed
            predict_fn(sample).numpy()

        # (a) model only
        times_model = []
        for i in range(n):
            x = tf.constant(finalize(x_test[i % len(x_test)])[np.newaxis, ...])
            t = time.perf_counter()
            predict_fn(x).numpy()
            times_model.append((time.perf_counter() - t) * 1000)

        # (b) preprocessing last step + model
        t0 = time.perf_counter()
        for i in range(n):
            x = tf.constant(finalize(x_test[i % len(x_test)])[np.newaxis, ...])
            predict_fn(x).numpy()
        total = (time.perf_counter() - t0) / n * 1000
    return float(np.mean(times_model)), float(np.median(times_model)), total

mean_ms, median_ms, total_ms = measure("/CPU:0")
print(f"CPU model only : mean {mean_ms:.1f} ms | median {median_ms:.1f} ms")
print(f"CPU incl. final preprocessing step: {total_ms:.1f} ms per image")
print("Target < 100 ms:", "MET" if total_ms < 100 else "NOT MET")

with open(os.path.join(OUT, "phase9_inference_time.json"), "w") as f:
    json.dump({"cpu_model_mean_ms": mean_ms, "cpu_model_median_ms": median_ms,
               "cpu_total_ms_per_image": total_ms,
               "gpu": "not available (native Windows TensorFlow)"}, f, indent=2)
print("Saved outputs/phase9_inference_time.json")