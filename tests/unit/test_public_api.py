from __future__ import annotations

import cell_gen
from cell_gen import (
    RenderScale,
    WBCType,
    generate_blood_smear,
    generate_single_cell,
)


def test_public_api_exports_exist() -> None:
    assert callable(generate_single_cell)
    assert callable(generate_blood_smear)
    assert WBCType.NEUTROPHIL.value == "neutrophil"
    assert RenderScale(um_per_px=0.25).um_per_px == 0.25


def test_public_api_all_is_stable() -> None:
    assert set(cell_gen.__all__) == {
        "__version__",
        "generate_blood_smear",
        "generate_single_cell",
        "RenderScale",
        "WBCType",
    }
