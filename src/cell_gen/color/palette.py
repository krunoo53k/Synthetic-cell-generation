from __future__ import annotations

from typing import Final

from cell_gen.types import RGB, WBCType

__all__: list[str] = [
    "BACKGROUND",
    "CELL_PALETTE",
    "CYTOPLASM_BASE",
    "RBC_BODY",
    "RBC_CENTRAL_PALLOR",
    "RBC_RIM",
    "get_membrane_color",
]

# Background and RBC colours — per SPEC §7.1.
# The slide background is calibrated warmer/pinker than the literal SPEC §7.1
# value (baseline finding X1): real smear fields read as warm pale pink, while
# the near-white background dilutes every measured cytoplasm region toward
# white under the comparison methodology. A warmer "very light pink" moves all
# cell classes toward the real colour distribution at once.
BACKGROUND: Final[RGB] = (240, 222, 212)
RBC_BODY: Final[RGB] = (205, 155, 125)
RBC_CENTRAL_PALLOR: Final[RGB] = (220, 200, 185)
RBC_RIM: Final[RGB] = (180, 130, 100)

# Per-cell-type palette — per SPEC §7.2.
# Cytoplasm tones are calibrated against the real blood-cell dataset
# (baseline finding X1): the SPEC §7.2 bases render pale cream/yellow where
# real cytoplasm reads pink-lilac, and the rendered mean desaturates further
# under microscopy. Bases below shift each class's hue toward the measured
# real distribution (more eosinophilic pink, less yellow) while preserving
# SPEC §7.3 stain polarity and each cell type's identity. Granule colours are
# unchanged; lymphocyte nucleus darkens slightly (48,16,64) -> (62,26,88) to
# match the dense saturated purple of real lymphocyte nuclei (SPEC §3.3).
CELL_PALETTE: Final[dict[WBCType, dict[str, RGB]]] = {
    WBCType.NEUTROPHIL: {
        "cytoplasm": (238, 190, 172),
        "nucleus": (74, 32, 96),
        "azurophilic_granules": (96, 32, 80),
    },
    WBCType.EOSINOPHIL: {
        "cytoplasm": (236, 176, 164),
        "nucleus": (80, 32, 112),
        "granules": (224, 64, 32),
    },
    WBCType.BASOPHIL: {
        "cytoplasm": (232, 186, 180),
        "nucleus": (32, 16, 64),
        "granules": (20, 25, 80),
    },
    WBCType.MONOCYTE: {
        "cytoplasm": (200, 168, 176),
        "nucleus": (96, 48, 128),
        "vacuoles": (240, 230, 220),
    },
    WBCType.LYMPHOCYTE_SMALL: {
        "cytoplasm": (216, 188, 184),
        "nucleus": (62, 26, 88),
    },
    WBCType.LYMPHOCYTE_LARGE: {
        "cytoplasm": (208, 180, 184),
        "nucleus": (62, 26, 88),
        "azurophilic_granules": (96, 32, 80),
    },
    WBCType.BAND_NEUTROPHIL: {
        "cytoplasm": (238, 190, 172),
        "nucleus": (74, 32, 96),
        "azurophilic_granules": (96, 32, 80),
    },
}

# Default cytoplasm base colour for vacuoles — per SPEC §6
CYTOPLASM_BASE: Final[RGB] = (242, 234, 226)

# Nuclear membrane is slightly darker than the nucleus colour — per SPEC §7.2
_MEMBRANE_DARKEN_FACTOR: Final[float] = 0.8


def get_membrane_color(wbc_type: WBCType) -> RGB:
    """Return the nuclear membrane color for a WBC type.

    The membrane is slightly darker than the nucleus color.

    Args:
        wbc_type: The type of white blood cell.

    Returns:
        An RGB tuple with each channel clamped to [0, 255].
    """
    nucleus = CELL_PALETTE[wbc_type]["nucleus"]
    r, g, b = nucleus
    return (
        max(0, min(255, int(r * _MEMBRANE_DARKEN_FACTOR))),
        max(0, min(255, int(g * _MEMBRANE_DARKEN_FACTOR))),
        max(0, min(255, int(b * _MEMBRANE_DARKEN_FACTOR))),
    )
