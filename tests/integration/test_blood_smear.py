from __future__ import annotations

import numpy as np

from cell_gen.composition.blood_smear import generate_blood_smear


def test_generate_blood_smear_returns_rgb() -> None:
    """Blood smear pipeline produces valid RGB image."""
    result = generate_blood_smear(
        image_size=(256, 256),
        rng=np.random.default_rng(42),
    )
    assert result.shape == (256, 256, 3)
    assert result.dtype == np.uint8
    assert np.any(result > 0)
