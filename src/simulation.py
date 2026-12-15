# src/simulation.py
# Purpose: conveyor simulation + QC report text.

import os
import time
from collections import Counter
from datetime import datetime

import numpy as np
import pandas as pd

from inference import predict_path, CLASS_NAMES

DATA_DIR = os.path.join("dataset", "NEU-CLS")
N_IMAGES = 500
SEED = 42

# Ask your mentor before turning this on. It is NOT part of the dataset.
SEVERITY_MODE = False
MINOR_CLASSES = {"Scratches", "Crazing"}      # used only if SEVERITY_MODE


def final_decision(pred_class, decision):
    """Optionally treat minor defects as PASS (only if SEVERITY_MODE)."""
    if SEVERITY_MODE and decision == "FAIL" and pred_class in MINOR_CLASSES:
        return "PASS"
    return decision


def run_simulation(n=N_IMAGES, seed=SEED):
    files = sorted(f for f in os.listdir(DATA_DIR) if f.lower().endswith(".bmp"))
    rng = np.random.default_rng(seed)
    chosen = rng.choice(files, size=n, replace=True)   # fixed seed = repeatable

    rows = []
    t0 = time.perf_counter()
    for i, fname in enumerate(chosen, start=1):
        r = predict_path(os.path.join(DATA_DIR, fname))
        rows.append({
            "item": i,
            "file": fname,
            "predicted_class": r["class_name"],
            "confidence_%": round(r["confidence"] * 100, 2),
            "decision": final_decision(r["class_name"], r["decision"]),
        })
    total_s = time.perf_counter() - t0

    df = pd.DataFrame(rows)
    counts = Counter(df["predicted_class"])
    decisions = Counter(df["decision"])
    pass_n = decisions.get("PASS", 0)
    review_n = decisions.get("REVIEW", 0)
    fail_n = decisions.get("FAIL", 0)

    stats = {
        "total": n,
        "pass": pass_n, "fail": fail_n, "review": review_n,
        "pass_rate": round(pass_n / n * 100, 2),
        "defect_rate": round((n - pass_n) / n * 100, 2),
        "class_counts": dict(counts.most_common()),
        "most_common": counts.most_common(1)[0][0],
        "total_seconds": round(total_s, 1),
        "ms_per_image": round(total_s / n * 1000, 1),
        "severity_mode": SEVERITY_MODE,
        "finished": datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
    }
    return df, stats


def build_report_text(stats):
    lines = []
    lines.append("QUALITY CONTROL REPORT")
    lines.append("Industrial Surface Defect Detection (EfficientNetB0)")
    lines.append("=" * 56)
    lines.append(f"Generated        : {stats['finished']}")
    lines.append(f"Images simulated : {stats['total']} "
                 f"(sampled from NEU-CLS with replacement, seed {SEED})")
    lines.append(f"Severity rule    : "
                 f"{'ON (Scratches, Crazing count as PASS)' if stats['severity_mode'] else 'OFF (any defect = FAIL)'}")
    lines.append("")
    lines.append("RESULTS")
    lines.append(f"  PASS   : {stats['pass']}")
    lines.append(f"  FAIL   : {stats['fail']}")
    lines.append(f"  REVIEW : {stats['review']}")
    lines.append(f"  Pass rate   : {stats['pass_rate']}%")
    lines.append(f"  Defect rate : {stats['defect_rate']}%")
    lines.append("")
    lines.append("DEFECT STATISTICS (predicted class)")
    for name, n in stats["class_counts"].items():
        lines.append(f"  {name:<16} {n:>4}  ({n / stats['total'] * 100:.1f}%)")
    lines.append("")
    lines.append(f"Most common defect: {stats['most_common']}")
    lines.append(f"Processing: {stats['total_seconds']} s total, "
                 f"{stats['ms_per_image']} ms per image (full pipeline)")
    lines.append("")
    lines.append("NOTE: This simulation demonstrates the workflow. It uses")
    lines.append("NEU-CLS images, some seen during training, so it does not")
    lines.append("measure accuracy. Test-set results are in the project report.")
    return "\n".join(lines)