from __future__ import annotations

from typing import Final

from cell_gen.types import WBCType

# ============================================================
# Cell shape perturbation coefficients — per SPEC §2
# ============================================================
# r(theta) = R * (1 + perturbation(theta))
# perturbation(theta) = sum of sin/cos terms + noise

NEUTROPHIL_PERTURBATION: Final[list[tuple[float, int, str]]] = [
    (0.05, 3, "sin"),
    (0.03, 5, "cos"),
]
EOSINOPHIL_PERTURBATION: Final[list[tuple[float, int, str]]] = [
    (0.02, 2, "sin"),
]
BASOPHIL_PERTURBATION: Final[list[tuple[float, int, str]]] = [
    (0.04, 3, "sin"),
]
MONOCYTE_PERTURBATION: Final[list[tuple[float, int, str]]] = [
    (0.15, 4, "sin"),
    (0.10, 7, "sin"),
    (0.08, 5, "cos"),
]
LYMPHOCYTE_PERTURBATION: Final[list[tuple[float, int, str]]] = [
    (0.03, 2, "sin"),
]

PERTURBATION_COEFFICIENTS: Final[dict[WBCType, list[tuple[float, int, str]]]] = {
    WBCType.NEUTROPHIL: NEUTROPHIL_PERTURBATION,
    WBCType.EOSINOPHIL: EOSINOPHIL_PERTURBATION,
    WBCType.BASOPHIL: BASOPHIL_PERTURBATION,
    WBCType.MONOCYTE: MONOCYTE_PERTURBATION,
    WBCType.LYMPHOCYTE_SMALL: LYMPHOCYTE_PERTURBATION,
    WBCType.LYMPHOCYTE_LARGE: LYMPHOCYTE_PERTURBATION,
}

# Noise amplitude per cell type
NOISE_AMP: Final[dict[WBCType, float]] = {
    WBCType.NEUTROPHIL: 0.03,
    WBCType.EOSINOPHIL: 0.01,
    WBCType.BASOPHIL: 0.03,
    WBCType.MONOCYTE: 0.08,
    WBCType.LYMPHOCYTE_SMALL: 0.02,
    WBCType.LYMPHOCYTE_LARGE: 0.02,
}

# Cell radius in microns per type — per SPEC §3
CELL_RADIUS_UM: Final[dict[WBCType, float]] = {
    WBCType.NEUTROPHIL: 7.0,
    WBCType.EOSINOPHIL: 7.5,
    WBCType.BASOPHIL: 6.5,
    WBCType.LYMPHOCYTE_SMALL: 5.0,
    WBCType.LYMPHOCYTE_LARGE: 8.0,
    WBCType.MONOCYTE: 10.0,
}

# Perlin noise parameters
PERLIN_OCTAVES: Final[int] = 4
PERLIN_PERSISTENCE: Final[float] = 0.5

# Microscope resolution — per SPEC §8.1
MICROSCOPE_RESOLUTION_UM_PER_PX: Final[float] = 0.25

# ============================================================
# Nucleus parameters — per SPEC §3
# ============================================================

# Neutrophil nucleus
NEUTROPHIL_LOBE_COUNT_MIN: Final[int] = 3
NEUTROPHIL_LOBE_COUNT_MAX: Final[int] = 4
NEUTROPHIL_LOBE_SIZE_UM_MIN: Final[float] = 3.0
NEUTROPHIL_LOBE_SIZE_UM_MAX: Final[float] = 6.0
NEUTROPHIL_FILAMENT_WIDTH_UM_MIN: Final[float] = 0.2
NEUTROPHIL_FILAMENT_WIDTH_UM_MAX: Final[float] = 0.5

# Eosinophil nucleus
EOSINOPHIL_LOBE_COUNT: Final[int] = 2
EOSINOPHIL_LOBE_SIZE_UM_MIN: Final[float] = 3.0
EOSINOPHIL_LOBE_SIZE_UM_MAX: Final[float] = 5.0

# Basophil nucleus
BASOPHIL_LOBE_COUNT: Final[int] = 2
BASOPHIL_LOBE_SIZE_UM_MIN: Final[float] = 4.0
BASOPHIL_LOBE_SIZE_UM_MAX: Final[float] = 6.0

# Monocyte nucleus
MONOCYTE_NUCLEAR_PERTURBATION: Final[list[tuple[float, int, str]]] = [
    (0.20, 3, "sin"),
    (0.15, 5, "sin"),
    (0.10, 7, "sin"),
]

# N:C ratios — per SPEC §3.2
NC_RATIO: Final[dict[WBCType, float]] = {
    WBCType.NEUTROPHIL: 0.25,
    WBCType.EOSINOPHIL: 0.25,
    WBCType.BASOPHIL: 0.33,
    WBCType.MONOCYTE: 0.33,
    WBCType.LYMPHOCYTE_SMALL: 0.80,
    WBCType.LYMPHOCYTE_LARGE: 0.50,
}

# ============================================================
# Chromatin texture — per SPEC §3.3
# ============================================================
CHROMATIN_OCTAVES: Final[int] = 4
CHROMATIN_PERSISTENCE: Final[float] = 0.45
CHROMATIN_LACUNARITY: Final[float] = 2.0

# Chromatin thresholds by cell type (per SPEC §3.3)
CHROMATIN_THRESHOLD: Final[dict[WBCType, float]] = {
    WBCType.NEUTROPHIL: 0.6,
    WBCType.EOSINOPHIL: 0.55,
    WBCType.BASOPHIL: 0.5,
    WBCType.MONOCYTE: 0.4,
    WBCType.LYMPHOCYTE_SMALL: 0.7,
    WBCType.LYMPHOCYTE_LARGE: 0.65,
}

# ============================================================
# Granule parameters — per SPEC §5
# ============================================================
GRANULE_COUNT: Final[dict[WBCType, tuple[int, int]]] = {
    WBCType.NEUTROPHIL: (80, 200),
    WBCType.EOSINOPHIL: (50, 100),
    WBCType.BASOPHIL: (200, 500),
    WBCType.MONOCYTE: (0, 0),
    WBCType.LYMPHOCYTE_SMALL: (0, 0),
    WBCType.LYMPHOCYTE_LARGE: (0, 20),
}

# Granule radius in um
GRANULE_RADIUS_UM: Final[dict[WBCType, float]] = {
    WBCType.NEUTROPHIL: 0.2,
    WBCType.EOSINOPHIL: 0.4,
    WBCType.BASOPHIL: 0.3,
}

# Poisson disc sampling radius (in pixels)
POISSON_DISC_RADIUS: Final[int] = 4

# ============================================================
# Vacuole parameters — per SPEC §6
# ============================================================
VACUOLE_COUNT: Final[dict[WBCType, tuple[int, int]]] = {
    WBCType.NEUTROPHIL: (0, 2),
    WBCType.EOSINOPHIL: (0, 1),
    WBCType.BASOPHIL: (0, 0),
    WBCType.MONOCYTE: (2, 8),
    WBCType.LYMPHOCYTE_SMALL: (0, 0),
    WBCType.LYMPHOCYTE_LARGE: (0, 1),
}

VACUOLE_RADIUS_UM: Final[dict[WBCType, tuple[float, float]]] = {
    WBCType.NEUTROPHIL: (0.5, 1.5),
    WBCType.EOSINOPHIL: (1.0, 2.0),
    WBCType.MONOCYTE: (1.0, 3.0),
    WBCType.LYMPHOCYTE_LARGE: (0.5, 1.0),
}
