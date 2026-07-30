from __future__ import annotations

"""Generate deterministic golden images for visual regression testing.

Writes golden images into tests/golden/. Creates the directory if it
does not exist. Uses fixed seeds and fixed cell counts for full
determinism.

Usage:
    python scripts/generate_golden_images.py
"""

import sys  # noqa: E402
from pathlib import Path  # noqa: E402
from typing import Any  # noqa: E402

import numpy as np  # noqa: E402
from PIL import Image  # noqa: E402

# Ensure the project root is on sys.path so ``cell_gen`` is importable
# when the script is executed from the repository root.
_REPO_ROOT = Path(__file__).resolve().parent.parent
_SRC_DIR = _REPO_ROOT / "src"
if _SRC_DIR.is_dir():
    _src_str = str(_SRC_DIR)
    if _src_str not in sys.path:
        sys.path.insert(0, _src_str)
if str(_REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(_REPO_ROOT))

from cell_gen.composition.blood_smear import generate_blood_smear  # noqa: E402
from cell_gen.composition.single_cell import generate_single_cell  # noqa: E402
from cell_gen.types import WBCType  # noqa: E402

GOLDEN_DIR = _REPO_ROOT / "tests" / "golden"

_SINGLE_CELL_SIZE = (256, 256)
_BLOOD_SMEAR_SIZE = (512, 512)
_BLOOD_SMEAR_SEED = 2000
_BLOOD_SMEAR_RBC_COUNT = 40
_SINGLE_CELL_BASE_SEED = 1000

_FIXED_CELL_COUNTS: dict[WBCType, int] = {
    WBCType.NEUTROPHIL: 2,
    WBCType.EOSINOPHIL: 1,
    WBCType.BASOPHIL: 1,
    WBCType.MONOCYTE: 1,
    WBCType.LYMPHOCYTE_SMALL: 1,
    WBCType.LYMPHOCYTE_LARGE: 1,
    WBCType.BAND_NEUTROPHIL: 1,
}


def _save_rgba_png(image: Any, path: Path) -> None:  # noqa: ANN401
    """Save an RGBA numpy array as a PNG file using PIL.

    Args:
        image: RGBA image array (H, W, 4) uint8.
        path: Output file path.
    """
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    pil_img = Image.fromarray(image, mode="RGBA")
    pil_img.save(str(path))


def _generate_single_cell_goldens() -> None:
    """Generate one golden image per WBCType."""
    for idx, wbc_type in enumerate(WBCType):
        seed = _SINGLE_CELL_BASE_SEED + idx
        rng = np.random.default_rng(seed=seed)
        image = generate_single_cell(
            wbc_type=wbc_type,
            image_size=_SINGLE_CELL_SIZE,
            rng=rng,
            apply_microscopy=False,
        )
        filename = f"single_{wbc_type.value}.png"
        path = GOLDEN_DIR / filename
        _save_rgba_png(image, path)
        print(f"Generated golden image: {path}")


def _generate_blood_smear_golden() -> None:
    """Generate a single deterministic blood smear golden image."""
    rng = np.random.default_rng(seed=_BLOOD_SMEAR_SEED)
    image = generate_blood_smear(
        image_size=_BLOOD_SMEAR_SIZE,
        cell_counts=_FIXED_CELL_COUNTS,
        rbc_count=_BLOOD_SMEAR_RBC_COUNT,
        rng=rng,
    )
    path = GOLDEN_DIR / "blood_smear.png"
    _save_rgba_png(image, path)
    print(f"Generated golden image: {path}")


def main() -> None:
    """Entry point: generate all golden images."""
    GOLDEN_DIR.mkdir(parents=True, exist_ok=True)
    _generate_single_cell_goldens()
    _generate_blood_smear_golden()
    print(f"All golden images written to {GOLDEN_DIR}")


if __name__ == "__main__":
    main()
