"""Per-image mask and image-level presence metrics for the Fold pilot."""
import csv
import math

import cv2
import numpy as np
from scipy.spatial import cKDTree
from sklearn.metrics import f1_score, roc_auc_score, roc_curve


HD_POLICY = (
    "Euclidean pixels on resized masks. 8-connected inner contour, max of two "
    "directed 95th percentiles. Both empty: 0. One empty: hypot(H-1,W-1)."
)


def hd95(pred, truth):
    if not pred.any() or not truth.any():
        # One missing surface has no nearest neighbour. Penalize by the grid diagonal.
        return math.hypot(pred.shape[0] - 1, pred.shape[1] - 1) if pred.any() or truth.any() else 0.0

    def surface(mask):
        eroded = cv2.erode(mask.astype(np.uint8), np.ones((3, 3), np.uint8),
                           borderType=cv2.BORDER_CONSTANT, borderValue=0)
        return np.argwhere(mask & ~eroded.astype(bool))

    a, b = surface(pred), surface(truth)
    forward = cKDTree(b).query(a)[0]
    backward = cKDTree(a).query(b)[0]
    return float(max(np.percentile(forward, 95), np.percentile(backward, 95)))


def image_metrics(row, prob, truth, cls_probability):
    if not np.isfinite(prob).all():
        raise FloatingPointError("Non-finite segmentation probability")
    mask = prob >= 0.5
    truth = truth.astype(bool)
    intersection = int((mask & truth).sum())
    union = int((mask | truth).sum())
    return {
        "image_id": row["sample_id"],
        "dice": 2 * intersection / (union + intersection) if union else 1.0,
        "iou": intersection / union if union else 1.0,
        "hd95": hd95(mask, truth),
        "y_true": int(row["neoplastic_present"]) if "neoplastic_present" in row else None,
        "y_prob": cls_probability if "neoplastic_present" in row else None,
        "is_mixed": int(row["is_mixed"]) if "is_mixed" in row else None,
        "area_ratio": float(truth.mean()),
        "mae": float(np.abs(prob - truth).mean(dtype=np.float64)),
        "empty_prediction": int(not mask.any()),
    }


def segmentation(rows):
    small = [row["dice"] for row in rows if row["area_ratio"] < 0.05]
    return {
        "n": len(rows),
        "mdice": float(np.mean([r["dice"] for r in rows])),
        "miou": float(np.mean([r["iou"] for r in rows])),
        "mae": float(np.mean([r["mae"] for r in rows])),
        "hd95": float(np.mean([r["hd95"] for r in rows])),
        "small_polyp_count": len(small),
        "small_polyp_mdice": float(np.mean(small)) if small else None,
        "empty_predictions": sum(row["empty_prediction"] for row in rows),
    }


def classification(y, scores, threshold):
    pred = scores >= threshold
    pos = y == 1
    if not pos.any() or pos.all():
        raise ValueError("Both classes are required to estimate AUC")
    sensitivity = float(pred[pos].mean())
    specificity = float((~pred[~pos]).mean())
    return {
        "threshold": float(threshold), "n": len(y), "n_pos": int(pos.sum()),
        "auc": float(roc_auc_score(y, scores)), "balanced_acc": (sensitivity + specificity) / 2,
        "macro_f1": float(f1_score(y, pred, average="macro", zero_division=0)),
        "sensitivity": sensitivity, "specificity": specificity, "acc": float((pred == pos).mean()),
        "predicted_positive": int(pred.sum()), "single_class_predictions": bool(pred.all() or not pred.any()),
    }


def summarize_classification(rows):
    y = np.array([row["y_true"] for row in rows])
    scores = np.array([row["y_prob"] for row in rows])
    pure = np.array([row["is_mixed"] == 0 for row in rows])
    fpr, tpr, thresholds = roc_curve(y, scores, drop_intermediate=False)
    # Compute a single diagnostic threshold on all validation images and reuse it on pure.
    finite = np.isfinite(thresholds) & (thresholds <= 1)
    cutoff = thresholds[finite][np.argmax((tpr - fpr)[finite])]
    return {
        "all": classification(y, scores, 0.5),
        "pure": classification(y[pure], scores[pure], 0.5),
        "youden_all": classification(y, scores, cutoff),
        "youden_pure": classification(y[pure], scores[pure], cutoff),
    }


def save_predictions(rows, path):
    temp = path.with_suffix(".csv.tmp")
    with temp.open("w", encoding="utf-8", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=rows[0].keys())
        writer.writeheader()
        writer.writerows(rows)
    temp.replace(path)
