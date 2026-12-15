# src/inference.py
# Purpose: one place for prediction, so the app matches training exactly.

import os
os.environ["TF_ENABLE_ONEDNN_OPTS"] = "0"
import json
import time
import cv2
import numpy as np
import tensorflow as tf

from preprocessing import to_displayable, finalize
from gradcam import load_trained_model, make_gradcam_heatmap, overlay_heatmap

with open(os.path.join("models", "class_mapping.json")) as f:
    CLASS_NAMES = json.load(f)["class_names"]

CONFIDENCE_THRESHOLD = 0.70      # below this -> REVIEW

_model = None
_predict_fn = None


def get_model():
    """Load the model once, and build a compiled prediction function."""
    global _model, _predict_fn
    if _model is None:
        _model = load_trained_model()

        @tf.function(input_signature=[
            tf.TensorSpec([None, 224, 224, 3], tf.float32)])
        def _fn(x):
            return _model(x, training=False)

        _predict_fn = _fn
    return _model


def warm_up():
    """Run a dummy prediction so the first real user is not slow."""
    get_model()
    dummy = tf.zeros([1, 224, 224, 3], dtype=tf.float32)
    for _ in range(3):
        _predict_fn(dummy).numpy()


def decide(class_name, confidence):
    """Every NEU-CLS class is a defect, so: FAIL, or REVIEW if unsure."""
    if confidence < CONFIDENCE_THRESHOLD:
        return "REVIEW"
    return "FAIL"


def predict_gray(gray, with_gradcam=False):
    """Classify one gray image (already loaded as a 2D uint8 array)."""
    t = time.perf_counter()
    gray224 = to_displayable(gray)                      # resize + CLAHE
    batch = finalize(gray224)[np.newaxis, ...]
    model = get_model()
    probs = _predict_fn(tf.constant(batch)).numpy()[0]
    ms = (time.perf_counter() - t) * 1000

    idx = int(np.argmax(probs))
    result = {
        "class_name": CLASS_NAMES[idx],
        "confidence": float(probs[idx]),
        "decision": decide(CLASS_NAMES[idx], float(probs[idx])),
        "time_ms": round(ms, 1),
        "all_probs": {CLASS_NAMES[i]: float(p) for i, p in enumerate(probs)},
    }
    if with_gradcam:
        heat, _, _ = make_gradcam_heatmap(model, batch, class_index=idx)
        result["overlay"] = overlay_heatmap(gray224, heat)   # RGB array
    return result


def predict_path(path, with_gradcam=False):
    """Classify one image file."""
    gray = cv2.imread(path, cv2.IMREAD_GRAYSCALE)
    if gray is None:
        raise ValueError(f"Could not read image: {path}")
    return predict_gray(gray, with_gradcam)