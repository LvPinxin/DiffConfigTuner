import numpy as np
import pandas as pd

from diffconfig.quality_validity import cmmd_distance, correlation_table


def test_cmmd_distance_is_symmetric_and_zero_for_identical_features():
    x = np.array([[1.0, 0.0], [0.0, 1.0], [0.5, 0.5]])
    y = np.array([[0.9, 0.1], [0.1, 0.9], [0.4, 0.6]])
    assert abs(cmmd_distance(x, x)) < 1e-10
    assert np.isclose(cmmd_distance(x, y), cmmd_distance(y, x))
    assert cmmd_distance(x, y) > 0


def test_correlation_table_preserves_expected_direction():
    data = pd.DataFrame(
        {
            "lpips_score": [0.1, 0.2, 0.3, 0.4, 0.5],
            "cmmd": [1.0, 2.0, 3.0, 4.0, 5.0],
        }
    )
    out = correlation_table(data, ["lpips_score"], ["cmmd"], n_bootstrap=100, seed=7)
    assert len(out) == 1
    assert np.isclose(out.iloc[0]["spearman_rho"], 1.0)
