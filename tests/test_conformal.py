import numpy as np
import pytest
from change_detection.conformal import p_values, unchanged_scores


def test_manual_upper_tail_values_and_minimum():
    got = p_values([.1, .2, .3], np.array([.3, .4, .05]))
    np.testing.assert_allclose(got, [.5, .25, 1])
    assert got.min() >= 1/4


def test_empty_calibration_rejected():
    with pytest.raises(ValueError): p_values([], [.2])


def test_only_unchanged_scores_are_extracted():
    scores = unchanged_scores([np.array([[.1, .9]])], [np.array([[0, 1]])])
    np.testing.assert_allclose(scores, [.1])
