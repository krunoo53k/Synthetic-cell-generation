from __future__ import annotations

import numpy as np

from cell_gen.types import WBCType
from cell_gen.vacuoles.render import place_and_render_vacuoles


def test_place_and_render_vacuoles_preserves_shape(rng: np.random.Generator) -> None:
    """Vacuole placement preserves image shape."""
    image = np.zeros((64, 64, 4), dtype=np.uint8)
    cytoplasm_mask = np.zeros((64, 64), dtype=np.bool_)
    cytoplasm_mask[8:56, 8:56] = True
    nucleus_mask = np.zeros((64, 64), dtype=np.bool_)
    nucleus_mask[20:44, 20:44] = True
    result = place_and_render_vacuoles(
        image=image,
        cytoplasm_mask=cytoplasm_mask,
        nucleus_mask=nucleus_mask,
        wbc_type=WBCType.MONOCYTE,
        rng=rng,
    )
    assert result.shape == (64, 64, 4)
