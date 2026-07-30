from __future__ import annotations

"""Golden image comparison tests for visual regression detection.

Compares freshly generated images against reference images stored in
tests/golden/. Supports regeneration via UPDATE_GOLDEN=1 environment
variable.

Tolerance:
    mean absolute difference <= 1.0
    max absolute difference <= 12
"""

import os  # noqa: E402
import sys  # noqa: E402
from pathlib import Path  # noqa: E402
from typing import Any  # noqa: E402

import numpy as np  # noqa: E402
import pytest  # noqa: E402
from PIL import Image  # noqa: E402

# Ensure the project root is on sys.path so ``cell_gen`` is importable
_REPO_ROOT = Path(__file__).resolve().parent.parent.parent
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

GOLDEN_DIR = Path(__file__).resolve().parent.parent / "golden"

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

_MEAN_TOLERANCE = 1.0
_MAX_TOLERANCE = 12


def _generate_single_cell_image(wbc_type: WBCType, seed: int) -> Any:  # noqa: ANN401
    """Generate a single-cell image deterministically.

    Args:
        wbc_type: Type of white blood cell.
        seed: Random seed for reproducibility.

    Returns:
        RGBA image array (256, 256, 4) uint8.
    """
    rng = np.random.default_rng(seed=seed)
    return generate_single_cell(
        wbc_type=wbc_type,
        image_size=_SINGLE_CELL_SIZE,
        rng=rng,
        apply_microscopy=False,
    )


def _generate_blood_smear_image() -> np.ndarray:
    """Generate a blood smear image deterministically.

    Returns:
        RGBA image array (512, 512, 4) uint8.
    """
    rng = np.random.default_rng(seed=_BLOOD_SMEAR_SEED)
    return generate_blood_smear(
        image_size=_BLOOD_SMEAR_SIZE,
        cell_counts=_FIXED_CELL_COUNTS,
        rbc_count=_BLOOD_SMEAR_RBC_COUNT,
        rng=rng,
    )


def _load_or_skip(path: Path) -> np.ndarray | None:
    """Load a golden image as a numpy array, or return None if missing.

    Args:
        path: Path to the golden image file.

    Returns:
        RGBA numpy array, or None if the file does not exist.
    """
    if not path.is_file():
        return None
    img = Image.open(str(path)).convert("RGBA")
    return np.array(img)


def _compare_images(fresh: np.ndarray, golden: np.ndarray) -> None:
    """Compare two RGBA images within tolerance.

    Args:
        fresh: Newly generated image array.
        golden: Reference golden image array.

    Raises:
        AssertionError: If images differ beyond tolerance.
    """
    assert fresh.shape == golden.shape, (
        f"Shape mismatch: fresh={fresh.shape}, golden={golden.shape}"
    )
    diff = np.abs(fresh.astype(np.int16) - golden.astype(np.int16))
    mean_diff = float(np.mean(diff))
    max_diff = int(np.max(diff))
    assert mean_diff <= _MEAN_TOLERANCE, (
        f"Mean absolute difference {mean_diff:.2f} exceeds tolerance {_MEAN_TOLERANCE}"
    )
    assert max_diff <= _MAX_TOLERANCE, (
        f"Max absolute difference {max_diff} exceeds tolerance {_MAX_TOLERANCE}"
    )


# ---------------------------------------------------------------------------
# Single-cell golden image tests
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("wbc_type", list(WBCType))
def test_single_cell_golden_image(wbc_type: WBCType) -> None:
    """Compare generated single-cell image against golden reference.

    Skips cleanly if the golden image file is missing (unless
    UPDATE_GOLDEN=1 is set, in which case it regenerates the golden
    image).
    """
    update_golden = os.environ.get("UPDATE_GOLDEN", "").lower() == "1"
    seed = _SINGLE_CELL_BASE_SEED + list(WBCType).index(wbc_type)
    fresh = _generate_single_cell_image(wbc_type, seed)
    golden_path = GOLDEN_DIR / f"single_{wbc_type.value}.png"

    if update_golden:
        golden_path.parent.mkdir(parents=True, exist_ok=True)
        fresh_pil = Image.fromarray(fresh, mode="RGBA")
        fresh_pil.save(str(golden_path))
        pytest.skip(f"Regenerated golden image: {golden_path}")

    if not golden_path.is_file():
        pytest.skip(f"Golden image missing: {golden_path}")

    golden = _load_or_skip(golden_path)
    assert golden is not None, f"Failed to load golden image: {golden_path}"
    _compare_images(fresh, golden)


# ---------------------------------------------------------------------------
# Blood smear golden image test
# ---------------------------------------------------------------------------


def test_blood_smear_golden_image() -> None:
    """Compare generated blood smear against golden reference.

    Skips cleanly if the golden image file is missing (unless
    UPDATE_GOLDEN=1 is set, in which case it regenerates the golden
    image).
    """
    update_golden = os.environ.get("UPDATE_GOLDEN", "").lower() == "1"
    fresh = _generate_blood_smear_image()
    golden_path = GOLDEN_DIR / "blood_smear.png"

    if update_golden:
        golden_path.parent.mkdir(parents=True, exist_ok=True)
        fresh_pil = Image.fromarray(fresh, mode="RGBA")
        fresh_pil.save(str(golden_path))
        pytest.skip(f"Regenerated golden image: {golden_path}")

    if not golden_path.is_file():
        pytest.skip(f"Golden image missing: {golden_path}")

    golden = _load_or_skip(golden_path)
    assert golden is not None, f"Failed to load golden image: {golden_path}"
    _compare_images(fresh, golden)
