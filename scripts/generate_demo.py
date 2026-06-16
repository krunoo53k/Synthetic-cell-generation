from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
from PIL import Image

# Add project root to path
sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "src"))

from cell_gen.composition.blood_smear import generate_blood_smear
from cell_gen.composition.single_cell import generate_single_cell
from cell_gen.types import WBCType

OUTPUT_DIR = Path(__file__).resolve().parent.parent / "outputs"
OUTPUT_DIR.mkdir(exist_ok=True)

CELL_TYPES: list[WBCType] = [
    WBCType.NEUTROPHIL,
    WBCType.EOSINOPHIL,
    WBCType.BASOPHIL,
    WBCType.MONOCYTE,
    WBCType.LYMPHOCYTE_LARGE,
    WBCType.LYMPHOCYTE_SMALL,
    WBCType.BAND_NEUTROPHIL,
]

# Generate single-cell images
for wbc_type in CELL_TYPES:
    rng = np.random.default_rng(seed=42)
    img = generate_single_cell(wbc_type, image_size=(512, 512), rng=rng)
    pil_img = Image.fromarray(img, mode="RGBA")
    name = wbc_type.value.replace("_", "-")
    path = OUTPUT_DIR / f"single-{name}.png"
    pil_img.save(path, "PNG")
    print(f"Saved {path}")

# Generate blood smear
rng = np.random.default_rng(seed=123)
smear = generate_blood_smear(
    image_size=(1024, 1024),
    cell_counts={
        WBCType.NEUTROPHIL: 3,
        WBCType.EOSINOPHIL: 2,
        WBCType.BASOPHIL: 1,
        WBCType.MONOCYTE: 2,
        WBCType.LYMPHOCYTE_LARGE: 2,
        WBCType.LYMPHOCYTE_SMALL: 2,
        WBCType.BAND_NEUTROPHIL: 1,
    },
    rng=rng,
)
pil_smear = Image.fromarray(smear, mode="RGBA")
smear_path = OUTPUT_DIR / "blood-smear.png"
pil_smear.save(smear_path, "PNG")
print(f"Saved {smear_path}")

print("Done — all images in outputs/")
