"""
evaluate_local.py  (OPTIONAL)
-----------------------------
Measures the model on images YOU provide. Nothing is invented: if you never run
this, the dashboard shows precision/recall/F1 as "not yet measured".

Expected folder layout (folder names must equal the model's class labels):
    data/dataset/<class_label>/<image files>
e.g. data/dataset/Tomato___Late_blight/img001.jpg

Run:
    python evaluate_local.py
    python evaluate_local.py --max-per-class 50

Caution: the model was trained on PlantVillage, so scoring it on PlantVillage
images is NOT an independent test (it may overestimate real-world accuracy).
"""
import argparse
import json
from datetime import datetime
from pathlib import Path

import numpy as np

from model_utils import EVAL_RESULTS_PATH, LOCAL_DATASET_DIR, load_model, normalize
from predict import InvalidImageError, load_image

EXTS = {".jpg", ".jpeg", ".png", ".bmp", ".webp"}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data-dir", default=str(LOCAL_DATASET_DIR))
    ap.add_argument("--max-per-class", type=int, default=0, help="0 = use all images")
    args = ap.parse_args()

    import torch

    root = Path(args.data_dir)
    if not root.is_dir():
        raise SystemExit(f"Dataset folder not found: {root}\nSee README, section 'Optional evaluation'.")

    lm = load_model()
    labels = [lm.id2label[i] for i in range(len(lm.id2label))]
    norm_to_idx = {normalize(l): i for i, l in enumerate(labels)}

    y_true, y_pred, skipped = [], [], 0
    for folder in sorted(p for p in root.iterdir() if p.is_dir()):
        idx = norm_to_idx.get(normalize(folder.name))
        if idx is None:
            print(f"Skipping folder (not a model class): {folder.name}")
            continue
        files = sorted(f for f in folder.iterdir() if f.suffix.lower() in EXTS)
        if args.max_per_class:
            files = files[: args.max_per_class]
        for f in files:
            try:
                img = load_image(f)
            except InvalidImageError:
                skipped += 1
                continue
            inputs = lm.processor(images=img, return_tensors="pt")
            with torch.inference_mode():
                pred = int(lm.model(**inputs).logits[0].argmax())
            y_true.append(idx)
            y_pred.append(pred)
        print(f"{folder.name}: {len(files)} images")

    if not y_true:
        raise SystemExit("No usable images found.")

    n = len(labels)
    cm = np.zeros((n, n), dtype=int)
    for t, p in zip(y_true, y_pred):
        cm[t, p] += 1
    tp = np.diag(cm).astype(float)
    support = cm.sum(axis=1)
    pred_count = cm.sum(axis=0)
    precision = np.divide(tp, pred_count, out=np.zeros(n), where=pred_count > 0)
    recall = np.divide(tp, support, out=np.zeros(n), where=support > 0)
    f1 = np.divide(2 * precision * recall, precision + recall,
                   out=np.zeros(n), where=(precision + recall) > 0)
    present = support > 0

    results = {
        "measured_at": datetime.now().isoformat(timespec="seconds"),
        "data_dir": str(root),
        "num_images": int(len(y_true)),
        "skipped_unreadable": skipped,
        "accuracy": float(tp.sum() / cm.sum()),
        "macro_precision": float(precision[present].mean()),
        "macro_recall": float(recall[present].mean()),
        "macro_f1": float(f1[present].mean()),
        "labels": labels,
        "per_class": [
            {"label": labels[i], "precision": float(precision[i]), "recall": float(recall[i]),
             "f1": float(f1[i]), "support": int(support[i])}
            for i in range(n) if present[i]
        ],
        "confusion_matrix": cm.tolist(),
    }
    EVAL_RESULTS_PATH.parent.mkdir(parents=True, exist_ok=True)
    with open(EVAL_RESULTS_PATH, "w", encoding="utf-8") as f:
        json.dump(results, f, indent=2)
    print(f"\nImages: {len(y_true)} | Accuracy: {results['accuracy']:.4f} | "
          f"Macro-F1: {results['macro_f1']:.4f}\nSaved to {EVAL_RESULTS_PATH}")


if __name__ == "__main__":
    main()
