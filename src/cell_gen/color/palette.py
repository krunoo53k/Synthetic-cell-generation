from __future__ import annotations

from typing import Final

from cell_gen.types import RGB, WBCType

__all__: list[str] = [
    "BACKGROUND",
    "CELL_PALETTE",
    "CYTOPLASM_BASE",
    "GRANULE_PALETTE",
    "RBC_BODY",
    "RBC_CENTRAL_PALLOR",
    "RBC_RIM",
]

# Background and RBC colours — per SPEC §7.1
BACKGROUND: Final[RGB] = (242, 234, 226)
RBC_BODY: Final[RGB] = (205, 155, 125)
RBC_CENTRAL_PALLOR: Final[RGB] = (220, 200, 185)
RBC_RIM: Final[RGB] = (180, 130, 100)

# Per-cell-type palette — per SPEC §7.2
CELL_PALETTE: Final[dict[WBCType, dict[str, RGB]]] = {
    WBCType.NEUTROPHIL: {
        "cytoplasm": (245, 208, 160),
        "nucleus": (74, 32, 96),
        "azurophilic_granules": (96, 32, 80),
    },
    WBCType.EOSINOPHIL: {
        "cytoplasm": (240, 195, 150),
        "nucleus": (80, 32, 112),
        "granules": (224, 64, 32),
    },
    WBCType.BASOPHIL: {
        "cytoplasm": (245, 235, 230),
        "nucleus": (32, 16, 64),
        "granules": (24, 12, 48),
    },
    WBCType.MONOCYTE: {
        "cytoplasm": (168, 184, 192),
        "nucleus": (96, 48, 128),
        "vacuoles": (240, 230, 220),
    },
    WBCType.LYMPHOCYTE_SMALL: {
        "cytoplasm": (200, 216, 232),
        "nucleus": (48, 16, 64),
    },
    WBCType.LYMPHOCYTE_LARGE: {
        "cytoplasm": (200, 216, 232),
        "nucleus": (48, 16, 64),
        "azurophilic_granules": (96, 32, 80),
    },
    WBCType.BAND_NEUTROPHIL: {
        "cytoplasm": (245, 208, 160),
        "nucleus": (74, 32, 96),
        "azurophilic_granules": (96, 32, 80),
    },
}

# Granule colours per cell type — per SPEC §5
GRANULE_PALETTE: Final[dict[WBCType, RGB]] = {
    WBCType.NEUTROPHIL: (160, 90, 50),
    WBCType.EOSINOPHIL: (224, 64, 32),
    WBCType.BASOPHIL: (40, 16, 80),
    WBCType.LYMPHOCYTE_SMALL: (160, 90, 50),
    WBCType.LYMPHOCYTE_LARGE: (160, 90, 50),
    WBCType.MONOCYTE: (160, 90, 50),
    WBCType.BAND_NEUTROPHIL: (160, 90, 50),
}

# Default cytoplasm base colour for vacuoles — per SPEC §6
CYTOPLASM_BASE: Final[RGB] = (242, 234, 226)
