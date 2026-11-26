import numpy as np
from change_detection.fdr import benjamini_hochberg, bonferroni


def test_bh_known_example():
    result = benjamini_hochberg([.001, .01, .02, .2], q=.05)
    assert result["n_rejected"] == 3
    assert result["threshold"] == .02
    np.testing.assert_array_equal(result["reject"], [True, True, True, False])


def test_bonferroni_known_example():
    result = bonferroni([.001, .01, .02, .03], q=.05)
    assert result["threshold"] == .0125
    np.testing.assert_array_equal(result["reject"], [True, True, False, False])
