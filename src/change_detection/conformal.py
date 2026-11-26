"""Split-conformal upper-tail p-values using unchanged calibration scores."""
import numpy as np


def p_values(calibration_scores, test_scores, chunk_size=1_000_000):
    cal = np.asarray(calibration_scores, dtype=np.float64).ravel()
    test = np.asarray(test_scores, dtype=np.float64)
    if cal.size == 0:
        raise ValueError("Calibration scores are empty")
    if not np.isfinite(cal).all() or not np.isfinite(test).all():
        raise ValueError("Scores must be finite")
    # Sorted calibration makes chunked upper-tail counts fast and memory bounded.
    ordered = np.sort(cal)
    flat = test.ravel()
    out = np.empty(flat.size, dtype=np.float64)
    for start in range(0, flat.size, chunk_size):
        block = flat[start:start + chunk_size]
        first_ge = np.searchsorted(ordered, block, side="left")
        out[start:start + chunk_size] = (1 + cal.size - first_ge) / (cal.size + 1)
    return out.reshape(test.shape)


def unchanged_scores(probability_maps, masks):
    """Collect scores only from pixels labeled unchanged in calibration images."""
    chunks = []
    for probs, mask in zip(probability_maps, masks):
        p, m = np.asarray(probs), np.asarray(mask).astype(bool)
        if p.shape != m.shape:
            raise ValueError("Calibration probability and mask shapes differ")
        chunks.append(p[~m].astype(np.float32, copy=False))
    values = [x for x in chunks if x.size]
    if not values:
        raise ValueError("No unchanged calibration pixels")
    return np.concatenate(values)
