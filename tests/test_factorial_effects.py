import numpy as np
import pandas as pd

from diffconfig.factorial_effects import factorial_contrast_vectors, paired_cell_matrix


def test_factorial_effects_distinguish_marginal_and_conditional_estimands():
    cells = {
        "random_source_random": np.array([1.0, 2.0]),
        "random_source_qehvi": np.array([3.0, 4.0]),
        "hybrid_source_random": np.array([2.0, 4.0]),
        "ca_hapt": np.array([7.0, 10.0]),
    }
    effects = factorial_contrast_vectors(cells)
    np.testing.assert_allclose(effects["anchor_marginal_main_effect"], [2.5, 4.0])
    np.testing.assert_allclose(effects["continuation_marginal_main_effect"], [3.5, 4.0])
    np.testing.assert_allclose(effects["anchor_by_continuation_interaction"], [3.0, 4.0])
    np.testing.assert_allclose(effects["anchor_simple_effect_given_qehvi"], [4.0, 6.0])
    np.testing.assert_allclose(effects["continuation_simple_effect_given_hybrid"], [5.0, 6.0])


def test_paired_cell_matrix_rejects_incomplete_seed_matching():
    frame = pd.DataFrame(
        [
            {"direction": "a_to_b", "seed": 1, "arm": arm, "hvr_at_50": index}
            for index, arm in enumerate(
                ["random_source_random", "random_source_qehvi", "hybrid_source_random"]
            )
        ]
    )
    try:
        paired_cell_matrix(frame, direction="a_to_b", metric="hvr_at_50")
    except ValueError as exc:
        assert "missing cells" in str(exc)
    else:
        raise AssertionError("incomplete factorial input was accepted")
