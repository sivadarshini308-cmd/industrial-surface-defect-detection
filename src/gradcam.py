# src/gradcam.py
# Purpose: Grad-CAM heatmaps (reusable by the Flask app later).

import os
import cv2
import numpy as np
import tensorflow as tf
import keras


def load_trained_model(path=os.path.join("models",
                                         "efficientnet_finetuned_best.keras")):
    return keras.models.load_model(path)


def build_gradcam_model(model, conv_layer_name="top_conv"):
    """
    Build a model that returns BOTH the top_conv feature maps
    and the final predictions, using the already-trained weights.
    """
    base = next(l for l in model.layers if isinstance(l, keras.Model))
    conv_layer = base.get_layer(conv_layer_name)

    # Part 1: image -> top_conv feature maps (inside the base model)
    base_to_conv = keras.Model(base.input, conv_layer.output)

    # Part 2: apply the layers that come AFTER the base (the head)
    head_layers = []
    found_base = False
    for l in model.layers:
        if l is base:
            found_base = True
            continue
        if found_base:
            head_layers.append(l)

    # The base's last output IS top_conv's output (+ activation),
    # so we run the rest of the base after top_conv too.
    after_conv = []
    seen = False
    for l in base.layers:
        if l is conv_layer:
            seen = True
            continue
        if seen:
            after_conv.append(l)

    return base_to_conv, after_conv, head_layers


def make_gradcam_heatmap(model, img_batch, conv_layer_name="top_conv",
                         class_index=None):
    """
    img_batch : preprocessed array of shape (1, 224, 224, 3)
    Returns (heatmap 224x224 in 0..1, predicted_class, probabilities)
    """
    base_to_conv, after_conv, head_layers = build_gradcam_model(
        model, conv_layer_name)

    with tf.GradientTape() as tape:
        conv_out = base_to_conv(img_batch, training=False)
        tape.watch(conv_out)
        x = conv_out
        for l in after_conv:
            x = l(x, training=False) if _accepts_training(l) else l(x)
        for l in head_layers:
            x = l(x, training=False) if _accepts_training(l) else l(x)
        preds = x
        if class_index is None:
            class_index = int(tf.argmax(preds[0]))
        class_score = preds[:, class_index]

    grads = tape.gradient(class_score, conv_out)          # importance
    weights = tf.reduce_mean(grads, axis=(0, 1, 2))       # one per map
    cam = tf.reduce_sum(conv_out[0] * weights, axis=-1)   # weighted sum
    cam = tf.nn.relu(cam).numpy()                         # keep positives
    cam = cam / (cam.max() + 1e-8)                        # scale to 0..1
    cam = cv2.resize(cam, (224, 224))
    return cam, class_index, preds.numpy()[0]


def _accepts_training(layer):
    return isinstance(layer, (keras.layers.Dropout,
                              keras.layers.BatchNormalization))


def overlay_heatmap(gray_224, heatmap, alpha=0.4):
    """Blend a colored heatmap on top of the gray 224x224 image (RGB out)."""
    color = cv2.applyColorMap(np.uint8(255 * heatmap), cv2.COLORMAP_JET)
    color = cv2.cvtColor(color, cv2.COLOR_BGR2RGB)
    base = cv2.cvtColor(gray_224, cv2.COLOR_GRAY2RGB)
    return cv2.addWeighted(base, 1 - alpha, color, alpha, 0)