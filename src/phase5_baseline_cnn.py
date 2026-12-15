# src/phase5_baseline_cnn.py
# Purpose: build, train and save the baseline CNN.

import os
import json
import numpy as np
import tensorflow as tf
from keras import layers, models, callbacks

from data_loader import load_split, DataGenerator

# Make results more repeatable
tf.random.set_seed(42)
np.random.seed(42)

os.makedirs("models", exist_ok=True)
os.makedirs("outputs", exist_ok=True)

# ---------- 1. Load data ----------
print("Loading images...")
x_train, y_train = load_split("train.csv")
x_val, y_val = load_split("val.csv")
print("Train:", x_train.shape, " Val:", x_val.shape)

BATCH_SIZE = 32
train_gen = DataGenerator(x_train, y_train, BATCH_SIZE,
                          augment=True, shuffle=True)
val_gen = DataGenerator(x_val, y_val, BATCH_SIZE,
                        augment=False, shuffle=False)

# Class weights saved in Phase 3 (JSON keys are text, so convert to int)
with open(os.path.join("models", "class_weights.json")) as f:
    class_weights = {int(k): v for k, v in json.load(f).items()}

# ---------- 2. Build the CNN ----------
model = models.Sequential([
    layers.Input(shape=(224, 224, 3)),

    layers.Conv2D(32, (3, 3), padding="same", activation="relu"),
    layers.BatchNormalization(),
    layers.MaxPooling2D(),

    layers.Conv2D(64, (3, 3), padding="same", activation="relu"),
    layers.BatchNormalization(),
    layers.MaxPooling2D(),

    layers.Conv2D(128, (3, 3), padding="same", activation="relu"),
    layers.BatchNormalization(),
    layers.MaxPooling2D(),

    layers.Conv2D(256, (3, 3), padding="same", activation="relu"),
    layers.BatchNormalization(),

    layers.GlobalAveragePooling2D(),
    layers.Dense(256, activation="relu"),
    layers.Dropout(0.5),
    layers.Dense(6, activation="softmax"),
], name="baseline_cnn")

model.summary()

# ---------- 3. Compile ----------
model.compile(
    optimizer=tf.keras.optimizers.Adam(learning_rate=1e-3),
    loss="categorical_crossentropy",
    metrics=["accuracy"],
)

# ---------- 4. Train ----------
# Training raw pixels 0..255 into a from-scratch CNN is okay here because
# BatchNormalization handles the scale. We keep the same input pipeline
# as EfficientNet so both models are compared fairly.
cb = [
    callbacks.EarlyStopping(monitor="val_loss", patience=8,
                            restore_best_weights=True),
    callbacks.ReduceLROnPlateau(monitor="val_loss", factor=0.5,
                                patience=4, min_lr=1e-6, verbose=1),
    callbacks.ModelCheckpoint(os.path.join("models", "baseline_cnn.keras"),
                              monitor="val_loss", save_best_only=True),
]

history = model.fit(
    train_gen,
    validation_data=val_gen,
    epochs=40,
    class_weight=class_weights,
    callbacks=cb,
    verbose=1,
)

# ---------- 5. Save the training history (used for graphs in Phase 8) ----------
with open(os.path.join("outputs", "baseline_history.json"), "w") as f:
    json.dump({k: [float(v) for v in vals]
               for k, vals in history.history.items()}, f, indent=2)

best_val_acc = max(history.history["val_accuracy"])
print(f"\nBest validation accuracy: {best_val_acc:.4f}")
print("Saved models/baseline_cnn.keras and outputs/baseline_history.json")