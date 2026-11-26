"""Reusable multiple-testing procedures."""
import numpy as np


def benjamini_hochberg(pvalues, q=0.05):
    p = np.asarray(pvalues, dtype=float)
    if not 0 < q < 1 or not np.isfinite(p).all() or np.any((p < 0) | (p > 1)):
        raise ValueError("Require finite p-values in [0,1] and q in (0,1)")
    flat = p.ravel()
    m = flat.size
    if not m:
        return {"reject": np.zeros(p.shape, bool), "threshold": 0.0, "n_rejected": 0, "m": 0, "q": q}
    order = np.argsort(flat, kind="stable")
    sorted_p = flat[order]
    passing = np.flatnonzero(sorted_p <= q * np.arange(1, m + 1) / m)
    threshold = float(sorted_p[passing[-1]]) if passing.size else 0.0
    reject = flat <= threshold if passing.size else np.zeros(m, bool)
    return {"reject": reject.reshape(p.shape), "threshold": threshold,
            "n_rejected": int(reject.sum()), "m": m, "q": float(q)}


def bonferroni(pvalues, q=0.05):
    p = np.asarray(pvalues, dtype=float)
    if not 0 < q < 1 or not np.isfinite(p).all() or np.any((p < 0) | (p > 1)):
        raise ValueError("Require finite p-values in [0,1] and q in (0,1)")
    m = p.size
    threshold = q / m if m else 0.0
    reject = p <= threshold
    return {"reject": reject, "threshold": threshold, "n_rejected": int(reject.sum()), "m": m, "q": float(q)}
