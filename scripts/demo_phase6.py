from __future__ import annotations

import numpy as np
from PIL import Image

from cell_gen.composition.blood_smear import generate_blood_smear
from cell_gen.types import WBCType

OUTPUT_DIR = "outputs/phase6_demo"


def save_smear(image: np.ndarray, filename: str) -> None:
    """Save an RGBA numpy array as a PNG."""
    pil_img = Image.fromarray(image, mode="RGBA")
    pil_img.save(f"{OUTPUT_DIR}/{filename}")
    print(f"  Saved {filename}: {image.shape}")


def main() -> None:
    import os

    os.makedirs(OUTPUT_DIR, exist_ok=True)

    # 1. Default smear (balanced WBC mix, default RBC count)
    print("Generating: default_smear_512.png")
    smear = generate_blood_smear(image_size=(512, 512), rng=np.random.default_rng(42))
    save_smear(smear, "default_smear_512.png")

    # 2. Small smear for quick review
    print("Generating: default_smear_256.png")
    smear = generate_blood_smear(image_size=(256, 256), rng=np.random.default_rng(42))
    save_smear(smear, "default_smear_256.png")

    # 3. Neutrophil-heavy smear
    print("Generating: neutrophil_heavy_512.png")
    smear = generate_blood_smear(
        image_size=(512, 512),
        cell_counts={
            WBCType.NEUTROPHIL: 15,
            WBCType.EOSINOPHIL: 3,
            WBCType.BASOPHIL: 1,
            WBCType.LYMPHOCYTE_SMALL: 5,
            WBCType.LYMPHOCYTE_LARGE: 2,
            WBCType.MONOCYTE: 3,
        },
        rng=np.random.default_rng(100),
    )
    save_smear(smear, "neutrophil_heavy_512.png")

    # 4. Monocyte showcase
    print("Generating: monocyte_showcase_512.png")
    smear = generate_blood_smear(
        image_size=(512, 512),
        cell_counts={
            WBCType.NEUTROPHIL: 2,
            WBCType.MONOCYTE: 8,
        },
        rng=np.random.default_rng(200),
    )
    save_smear(smear, "monocyte_showcase_512.png")

    # 5. Eosinophil showcase
    print("Generating: eosinophil_showcase_512.png")
    smear = generate_blood_smear(
        image_size=(512, 512),
        cell_counts={
            WBCType.NEUTROPHIL: 2,
            WBCType.EOSINOPHIL: 8,
        },
        rng=np.random.default_rng(300),
    )
    save_smear(smear, "eosinophil_showcase_512.png")

    # 6. Lymphocyte showcase
    print("Generating: lymphocyte_showcase_512.png")
    smear = generate_blood_smear(
        image_size=(512, 512),
        cell_counts={
            WBCType.NEUTROPHIL: 2,
            WBCType.LYMPHOCYTE_SMALL: 6,
            WBCType.LYMPHOCYTE_LARGE: 6,
        },
        rng=np.random.default_rng(400),
    )
    save_smear(smear, "lymphocyte_showcase_512.png")

    # 7. Basophil showcase
    print("Generating: basophil_showcase_512.png")
    smear = generate_blood_smear(
        image_size=(512, 512),
        cell_counts={
            WBCType.NEUTROPHIL: 2,
            WBCType.BASOPHIL: 5,
        },
        rng=np.random.default_rng(500),
    )
    save_smear(smear, "basophil_showcase_512.png")

    print(f"\nDone! {len(os.listdir(OUTPUT_DIR))} images in {OUTPUT_DIR}/")


if __name__ == "__main__":
    main()
