# src/phase8_evaluate.py
# Purpose: evaluate BOTH models on the untouched TEST set.

import os
import json
import numpy as np
import matplotlib.pyplot as plt
import keras
from sklearn.metrics import (accuracy_score, precision_recall_fscore_support,
                             confusion_matrix, classification_report,
                             roc_curve, auc)
from sklearn.preprocessing import label_binarize

from data_loader import load_split, DataGenerator

OUT = "outputs"
os.makedirs(OUT, exist_ok=True)

with open(os.path.join("models", "class_mapping.json")) as f:
    CLASS_NAMES = json.load(f)["class_names"]

# ---------- 1. Load test data (no augmentation, no shuffle) ----------
x_test, y_test = load_split("test.csv")
test_gen = DataGenerator(x_test, y_test, batch_size=32,
                         augment=False, shuffle=False)
print("Test images:", x_test.shape)

MODELS = {
    "Baseline CNN": os.path.join("models", "baseline_cnn.keras"),
    "EfficientNetB0 (fine-tuned)": os.path.join(
        "models", "efficientnet_finetuned_best.keras"),
}
HISTORIES = {
    "Baseline CNN": [os.path.join(OUT, "baseline_history.json")],
    "EfficientNetB0 (fine-tuned)": [
        os.path.join(OUT, "efficientnet_head_history.json"),
        os.path.join(OUT, "efficientnet_finetune_history.json")],
}

results = {}      # summary numbers for each model
y_bin = label_binarize(y_test, classes=range(6))   # for ROC curves

for name, path in MODELS.items():
    print("\n" + "=" * 60)
    print(name)
    print("=" * 60)
    model = keras.models.load_model(path)

    probs = model.predict(test_gen, verbose=0)      # shape (270, 6)
    y_pred = np.argmax(probs, axis=1)

    acc = accuracy_score(y_test, y_pred)
    prec, rec, f1, _ = precision_recall_fscore_support(
        y_test, y_pred, labels=range(6), zero_division=0)
    macro_f1 = float(np.mean(f1))

    print(f"Test accuracy: {acc:.4f}")
    print(classification_report(y_test, y_pred, target_names=CLASS_NAMES,
                                digits=4, zero_division=0))

    # Target check (honest, computed from the real numbers)
    acc_ok = acc >= 0.96
    rec_ok = bool(np.all(rec >= 0.92))
    print(f"Target accuracy >= 96%      : {'MET' if acc_ok else 'NOT MET'}")
    print(f"Target recall >= 0.92/class : {'MET' if rec_ok else 'NOT MET'}")

    results[name] = {"accuracy": float(acc), "precision": prec.tolist(),
                     "recall": rec.tolist(), "f1": f1.tolist(),
                     "macro_f1": macro_f1}

    # ---------- Confusion matrix ----------
    cm = confusion_matrix(y_test, y_pred, labels=range(6))
    fig, ax = plt.subplots(figsize=(7.5, 6.5))
    im = ax.imshow(cm, cmap="Blues")
    ax.set_xticks(range(6)); ax.set_yticks(range(6))
    ax.set_xticklabels(CLASS_NAMES, rotation=35, ha="right")
    ax.set_yticklabels(CLASS_NAMES)
    for i in range(6):
        for j in range(6):
            ax.text(j, i, cm[i, j], ha="center", va="center",
                    color="white" if cm[i, j] > cm.max() / 2 else "black")
    ax.set_xlabel("Predicted class"); ax.set_ylabel("True class")
    ax.set_title(f"Confusion Matrix - {name}")
    plt.colorbar(im)
    plt.tight_layout()
    tag = "baseline" if "Baseline" in name else "efficientnet"
    plt.savefig(os.path.join(OUT, f"phase8_confusion_{tag}.png"), dpi=150)
    plt.close()

    # ---------- ROC curves (one-vs-rest) ----------
    plt.figure(figsize=(7, 6))
    for i, cname in enumerate(CLASS_NAMES):
        fpr, tpr, _ = roc_curve(y_bin[:, i], probs[:, i])
        plt.plot(fpr, tpr, label=f"{cname} (AUC = {auc(fpr, tpr):.3f})")
    plt.plot([0, 1], [0, 1], "k--", label="Random guess")
    plt.xlabel("False positive rate"); plt.ylabel("True positive rate")
    plt.title(f"ROC Curves - {name}")
    plt.legend(loc="lower right", fontsize=8)
    plt.tight_layout()
    plt.savefig(os.path.join(OUT, f"phase8_roc_{tag}.png"), dpi=150)
    plt.close()

    # ---------- Training / validation curves ----------
    hist = {"accuracy": [], "val_accuracy": [], "loss": [], "val_loss": []}
    for hp in HISTORIES[name]:
        with open(hp) as f:
            h = json.load(f)
        for k in hist:
            hist[k] += h[k]
    epochs = range(1, len(hist["loss"]) + 1)

    fig, axes = plt.subplots(1, 2, figsize=(12, 4.5))
    axes[0].plot(epochs, hist["accuracy"], label="Training")
    axes[0].plot(epochs, hist["val_accuracy"], label="Validation")
    axes[0].set_title(f"Accuracy - {name}")
    axes[0].set_xlabel("Epoch"); axes[0].set_ylabel("Accuracy")
    axes[0].legend()
    axes[1].plot(epochs, hist["loss"], label="Training")
    axes[1].plot(epochs, hist["val_loss"], label="Validation")
    axes[1].set_title(f"Loss - {name}")
    axes[1].set_xlabel("Epoch"); axes[1].set_ylabel("Loss")
    axes[1].legend()
    plt.tight_layout()
    plt.savefig(os.path.join(OUT, f"phase8_curves_{tag}.png"), dpi=150)
    plt.close()

# ---------- Comparison charts ----------
names = list(results.keys())

# Accuracy comparison
plt.figure(figsize=(6, 5))
accs = [results[n]["accuracy"] * 100 for n in names]
bars = plt.bar(names, accs, color=["steelblue", "seagreen"])
plt.bar_label(bars, fmt="%.2f%%")
plt.ylabel("Test accuracy (%)")
plt.ylim(min(accs) - 5 if min(accs) < 95 else 90, 101)
plt.title("Test Accuracy Comparison")
plt.xticks(fontsize=8)
plt.tight_layout()
plt.savefig(os.path.join(OUT, "phase8_accuracy_comparison.png"), dpi=150)
plt.close()

# Precision / Recall / F1 per class for both models
fig, axes = plt.subplots(1, 3, figsize=(17, 5))
x = np.arange(6)
for ax, metric in zip(axes, ["precision", "recall", "f1"]):
    for k, n in enumerate(names):
        ax.bar(x + k * 0.38, results[n][metric], 0.38, label=n)
    ax.set_xticks(x + 0.19)
    ax.set_xticklabels(CLASS_NAMES, rotation=30, ha="right")
    ax.set_ylim(0.8, 1.02)
    ax.set_title(metric.capitalize() + " per class")
    ax.legend(fontsize=7)
plt.tight_layout()
plt.savefig(os.path.join(OUT, "phase8_prf_comparison.png"), dpi=150)
plt.close()

with open(os.path.join(OUT, "phase8_results.json"), "w") as f:
    json.dump(results, f, indent=2)

print("\n" + "=" * 60)
print("SUMMARY (test set)")
print("=" * 60)
for n in names:
    print(f"{n:<30} accuracy = {results[n]['accuracy']:.4f}   "
          f"macro F1 = {results[n]['macro_f1']:.4f}")
print("\nSaved all figures and phase8_results.json to outputs/")