import numpy as np
from change_detection.metrics import pixel_metrics, empirical_fdr, object_metrics


def test_pixel_metrics_manual():
    result = pixel_metrics(np.array([1, 1, 0, 0]), np.array([1, 0, 1, 0]))
    assert result["precision"] == .5 and result["recall"] == .5
    assert result["f1"] == .5 and result["iou"] == 1/3 and result["accuracy"] == .5
    assert empirical_fdr([1, 1], [1, 0]) == .5


def test_object_match_threshold():
    truth = np.zeros((8, 8), bool); truth[1:3, 1:3] = True
    pred = truth.copy()
    result = object_metrics(pred, truth, .5)
    assert result["matched_objects"] == 1 and result["f1"] == 1
