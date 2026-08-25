import numpy as np

from diffconfig.hypervolume_exact import hypervolume_min_3d, normalized_auc, study_reference_min


def test_exact_hypervolume_for_single_and_overlapping_boxes():
    reference = np.array([4.0, 5.0, 6.0])
    assert hypervolume_min_3d(np.array([[1.0, 2.0, 3.0]]), reference) == 27.0
    points = np.array([[1.0, 3.0, 3.0], [2.0, 2.0, 2.0]])
    assert hypervolume_min_3d(points, reference) == 30.0
    dominated = np.vstack([points, [3.0, 4.0, 4.0]])
    assert hypervolume_min_3d(dominated, reference) == 30.0


def test_study_reference_uses_epsilon_only_for_zero_margin():
    grid = np.array([[1.0, 2.0, 3.0], [5.0, 6.0, 7.0]])
    assert np.allclose(study_reference_min(grid, 0.0, 1e-9), [5.0 + 1e-9, 6.0 + 1e-9, 7.0 + 1e-9])
    assert np.allclose(study_reference_min(grid, 0.1), [5.4, 6.4, 7.4])


def test_continuation_auc_uses_actual_evaluation_interval():
    values = {index: index / 50 for index in range(21, 51)}
    assert np.isclose(normalized_auc(values), (values[21] + values[50]) / 2)
