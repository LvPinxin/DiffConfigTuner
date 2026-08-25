import numpy as np

from diffconfig.acquisition_reference import (
    FixedObjectiveScales,
    fixed_acquisition_reference_max,
    normalize_minimization_values,
    post_hoc_evaluation_reference_max,
    standardize_reference,
)


OBJECTIVES = ["latency_ms", "peak_vram_gb", "lpips_score"]


def test_fixed_acquisition_reference_uses_only_predeclared_scales():
    scales = FixedObjectiveScales().as_mapping()
    reference = fixed_acquisition_reference_max(OBJECTIVES, scales)
    np.testing.assert_allclose(reference, [-1.0, -1.0, -1.0])

    observed = np.asarray([[1000.0, 5.0, 0.2], [2000.0, 6.0, 0.4]])
    normalized = normalize_minimization_values(observed, OBJECTIVES, scales)
    standardized = standardize_reference(reference, -normalized)
    assert standardized.shape == (3,)
    assert np.isfinite(standardized).all()


def test_post_hoc_reference_uses_complete_study_nadir():
    values = np.asarray([[1.0, 2.0, 3.0], [4.0, 1.0, 2.0]])
    reference = post_hoc_evaluation_reference_max(values, epsilon=1e-6)
    np.testing.assert_allclose(reference, [-4.000001, -2.000001, -3.000001])
