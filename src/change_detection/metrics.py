"""Pixel- and object-level evaluation helpers."""
import numpy as np
from scipy import ndimage


def pixel_metrics(prediction, truth):
    p, y = np.asarray(prediction, bool), np.asarray(truth, bool)
    if p.shape != y.shape:
        raise ValueError("Prediction and truth shapes differ")
    tp, fp, fn, tn = int((p & y).sum()), int((p & ~y).sum()), int((~p & y).sum()), int((~p & ~y).sum())
    precision = tp / (tp + fp) if tp + fp else 0.0
    recall = tp / (tp + fn) if tp + fn else 0.0
    return {"precision": precision, "recall": recall,
            "f1": 2 * precision * recall / (precision + recall) if precision + recall else 0.0,
            "iou": tp / (tp + fp + fn) if tp + fp + fn else 1.0,
            "accuracy": (tp + tn) / max(tp + fp + fn + tn, 1),
            "tp": tp, "fp": fp, "fn": fn, "tn": tn}


def empirical_fdr(prediction, truth):
    """Single-image false discovery proportion; average across images for empirical FDR."""
    m = pixel_metrics(prediction, truth)
    return m["fp"] / max(m["tp"] + m["fp"], 1)


def object_metrics(prediction, truth, iou_threshold=0.5):
    connectivity = np.ones((3, 3), dtype=np.uint8)  # 8-connected objects in 2D.
    pred, npred = ndimage.label(np.asarray(prediction, bool), structure=connectivity)
    true, ntrue = ndimage.label(np.asarray(truth, bool), structure=connectivity)
    pairs = []
    # Only components that overlap can pass a positive IoU threshold. Count
    # overlaps in one vectorized pass instead of comparing every component pair.
    both = (pred > 0) & (true > 0)
    if both.any():
        overlaps, counts = np.unique(np.stack((pred[both], true[both]), axis=1), axis=0, return_counts=True)
        pred_sizes = np.bincount(pred.ravel(), minlength=npred + 1)
        true_sizes = np.bincount(true.ravel(), minlength=ntrue + 1)
        for (i, j), intersection in zip(overlaps, counts):
            score = intersection / (pred_sizes[i] + true_sizes[j] - intersection)
            if score >= iou_threshold:
                pairs.append((float(score), int(i), int(j)))
    matched_p, matched_t = set(), set()
    for _, i, j in sorted(pairs, reverse=True):
        if i not in matched_p and j not in matched_t:
            matched_p.add(i); matched_t.add(j)
    tp = len(matched_p); fp = npred - tp; fn = ntrue - tp
    precision = tp / (tp + fp) if tp + fp else 0
    recall = tp / (tp + fn) if tp + fn else 0
    return {"precision": precision, "recall": recall,
            "f1": 2 * precision * recall / (precision + recall) if precision + recall else 0,
            "predicted_objects": npred, "true_objects": ntrue, "matched_objects": tp,
            "iou_threshold": iou_threshold}
