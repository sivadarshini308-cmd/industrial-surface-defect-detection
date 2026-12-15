# src/data_loader.py
# Purpose: load the train/val/test splits and feed images to the model.

import os
import json
import cv2
import numpy as np
import pandas as pd
from keras.utils import Sequence, to_categorical

from preprocessing import to_displayable, finalize
from augmentation import random_augment

DATA_DIR = os.path.join("dataset", "NEU-CLS")
NUM_CLASSES = 6


def load_split(csv_name):
    """Read a split CSV and load its images as 224x224 CLAHE gray images."""
    df = pd.read_csv(os.path.join("dataset", csv_name))
    images = []
    for fname in df["filename"]:
        gray = cv2.imread(os.path.join(DATA_DIR, fname), cv2.IMREAD_GRAYSCALE)
        images.append(to_displayable(gray))     # resize + CLAHE
    images = np.array(images, dtype="uint8")    # shape (N, 224, 224)
    labels = df["label"].values
    return images, labels


class DataGenerator(Sequence):
    """
    Gives the model one batch at a time.
    augment=True  -> random augmentation (TRAINING only)
    augment=False -> no changes (validation / test)
    """

    def __init__(self, images, labels, batch_size=32,
                 augment=False, shuffle=False, seed=42):
        super().__init__()
        self.images = images
        self.labels = labels
        self.batch_size = batch_size
        self.augment = augment
        self.shuffle = shuffle
        self.rng = np.random.default_rng(seed)
        self.indices = np.arange(len(images))
        if self.shuffle:
            self.rng.shuffle(self.indices)

    def __len__(self):
        # number of batches per epoch
        return int(np.ceil(len(self.images) / self.batch_size))

    def __getitem__(self, idx):
        batch_idx = self.indices[idx * self.batch_size:
                                 (idx + 1) * self.batch_size]
        x = []
        for i in batch_idx:
            img = self.images[i]
            if self.augment:
                img = random_augment(img, self.rng)
            x.append(finalize(img))
        x = np.array(x, dtype="float32")
        y = to_categorical(self.labels[batch_idx], NUM_CLASSES)
        return x, y

    def on_epoch_end(self):
        # reshuffle after every epoch so batches differ each time
        if self.shuffle:
            self.rng.shuffle(self.indices)