# src/phase7_finetune.py
# Purpose: fine-tune the last 40 layers of EfficientNetB0.

import os
import json
import numpy as np
import tensorflow as tf
import keras
from keras import layers, callbacks

from data_loader import load_split, DataGenerator

tf.random.set_seed(42)
np.random.seed(42)

# ---------- 1. Load data (same splits and pipeline) ----------
print("Loading images...")
x_train, y_train = load_split("train.csv")
x_val, y_val = load_split("val.csv")

BATCH_SIZE = 32
train_gen = DataGenerator(x_train, y_train, BATCH_SIZE,
                          augment=True, shuffle=True)
val_gen = DataGenerator(x_val, y_val, BATCH_SIZE,
                        augment=False, shuffle=False)

with open(os.path.join("models", "class_weights.json")) as f:
    class_weights = {int(k): v for k, v in json.load(f).items()}

# ---------- 2. Load the model trained in Phase 6 ----------
model = keras.models.load_model(
    os.path.join("models", "efficientnet_head.keras"))

# Find the EfficientNetB0 base inside the model (it is a nested model)
base = next(l for l in model.layers if isinstance(l, keras.Model))
print("Base model found:", base.name, "| total layers:", len(base.layers))

# ---------- 3. Unfreeze the last 40 layers ----------
base.trainable = True
for layer in base.layers[:-40]:
    layer.trainable = False                  # first layers stay frozen

# Keep BatchNormalization layers frozen (best practice)
for layer in base.layers[-40:]:
    if isinstance(layer, layers.BatchNormalization):
        layer.trainable = False

n_unfrozen = sum(1 for l in base.layers[-40:] if l.trainable)
print(f"Layers in last 40 that are trainable (BN excluded): {n_unfrozen}")

# ---------- 4. Compile AGAIN (required after changing trainable) ----------
model.compile(
    optimizer=keras.optimizers.Adam(learning_rate=1e-4),
    loss="categorical_crossentropy",
    metrics=["accuracy"],
)
trainable_count = sum(int(np.prod(w.shape)) for w in model.trainable_weights)
print("Trainable parameters now:", f"{trainable_count:,}")

# ---------- 5. Train ----------
best_path = os.path.join("models", "efficientnet_finetuned_best.keras")
cb = [
    callbacks.EarlyStopping(monitor="val_loss", patience=8,
                            restore_best_weights=True),
    callbacks.ReduceLROnPlateau(monitor="val_loss", factor=0.5,
                                patience=3, min_lr=1e-7, verbose=1),
    callbacks.ModelCheckpoint(best_path, monitor="val_loss",
                              save_best_only=True),
]

history = model.fit(
    train_gen,
    validation_data=val_gen,
    epochs=30,
    class_weight=class_weights,
    callbacks=cb,
    verbose=1,
)

with open(os.path.join("outputs", "efficientnet_finetune_history.json"),
          "w") as f:
    json.dump({k: [float(v) for v in vals]
               for k, vals in history.history.items()}, f, indent=2)

print(f"\nBest validation accuracy: {max(history.history['val_accuracy']):.4f}")
print(f"Lowest validation loss:   {min(history.history['val_loss']):.4f}")
print("Saved", best_path)