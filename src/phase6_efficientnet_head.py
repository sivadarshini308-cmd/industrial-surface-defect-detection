# src/phase6_efficientnet_head.py
# Purpose: EfficientNetB0 transfer learning, stage 1 (frozen base).

import os
import json
import numpy as np
import tensorflow as tf
import keras
from keras import layers, models, callbacks
from keras.applications import EfficientNetB0

from data_loader import load_split, DataGenerator

tf.random.set_seed(42)
np.random.seed(42)

os.makedirs("models", exist_ok=True)
os.makedirs("outputs", exist_ok=True)

# ---------- 1. Load data (same splits and pipeline as the baseline) ----------
print("Loading images...")
x_train, y_train = load_split("train.csv")
x_val, y_val = load_split("val.csv")
print("Train:", x_train.shape, " Val:", x_val.shape)

BATCH_SIZE = 32
train_gen = DataGenerator(x_train, y_train, BATCH_SIZE,
                          augment=True, shuffle=True)
val_gen = DataGenerator(x_val, y_val, BATCH_SIZE,
                        augment=False, shuffle=False)

with open(os.path.join("models", "class_weights.json")) as f:
    class_weights = {int(k): v for k, v in json.load(f).items()}

# ---------- 2. Load the pretrained base ----------
base = EfficientNetB0(
    weights="imagenet",        # use knowledge learned from ImageNet
    include_top=False,         # remove the original 1000-class classifier
    input_shape=(224, 224, 3),
)
base.trainable = False         # FREEZE: pretrained layers will not change
print("Base layers:", len(base.layers),
      "| trainable weights in base:", len(base.trainable_weights))

# ---------- 3. Add our own classification head ----------
inputs = keras.Input(shape=(224, 224, 3))
x = base(inputs, training=False)          # training=False keeps BatchNorm frozen
x = layers.GlobalAveragePooling2D()(x)
x = layers.Dense(256, activation="relu")(x)
x = layers.Dropout(0.5)(x)
outputs = layers.Dense(6, activation="softmax")(x)
model = keras.Model(inputs, outputs, name="efficientnetb0_head")

model.summary()

# ---------- 4. Compile and train the head ----------
model.compile(
    optimizer=keras.optimizers.Adam(learning_rate=1e-3),
    loss="categorical_crossentropy",
    metrics=["accuracy"],
)

cb = [
    callbacks.EarlyStopping(monitor="val_loss", patience=6,
                            restore_best_weights=True),
    callbacks.ReduceLROnPlateau(monitor="val_loss", factor=0.5,
                                patience=3, min_lr=1e-6, verbose=1),
    callbacks.ModelCheckpoint(
        os.path.join("models", "efficientnet_head.keras"),
        monitor="val_loss", save_best_only=True),
]

history = model.fit(
    train_gen,
    validation_data=val_gen,
    epochs=20,
    class_weight=class_weights,
    callbacks=cb,
    verbose=1,
)

with open(os.path.join("outputs", "efficientnet_head_history.json"), "w") as f:
    json.dump({k: [float(v) for v in vals]
               for k, vals in history.history.items()}, f, indent=2)

print(f"\nBest validation accuracy (frozen base): "
      f"{max(history.history['val_accuracy']):.4f}")
print("Saved models/efficientnet_head.keras")