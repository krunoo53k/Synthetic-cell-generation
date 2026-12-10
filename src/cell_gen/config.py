from __future__ import annotations

from dataclasses import dataclass
from typing import Final

from cell_gen.types import RGB, RenderScale, WBCType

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

# Reactive (large) lymphocytes have skirt-like irregularity — per SPEC §2
LYMPHOCYTE_LARGE_PERTURBATION: Final[list[tuple[float, int, str]]] = [
    (0.03, 2, "sin"),
    (0.02, 4, "cos"),
]

# Monocyte pseudopodia — outward projections on the cell boundary.
# Per SPEC §2, monocytes carry 2-4 tapering pseudopodia (length 2-8 um,
# base width 1-3 um). Amplitude is a fraction of the cell radius (monocyte
# radius = 8 um per SPEC §1), so 0.25-0.55 corresponds to 2-4.4 um
# protrusions. Width is an angular Gaussian width in radians: SPEC's 1-3 um
# base maps to ~0.12-0.38 rad at the native 0.25 um/px scale (R = 32 px),
# so 0.15-0.35 keeps every base inside the SPEC band — and narrower bases
# inflate the cell area less, keeping the N:C ratio closer to the SPEC §3.2
# 1:2 target.
MONOCYTE_PSEUDOPOD_COUNT_MIN: Final[int] = 2
MONOCYTE_PSEUDOPOD_COUNT_MAX: Final[int] = 4
MONOCYTE_PSEUDOPOD_AMPLITUDE_MIN: Final[float] = 0.25
MONOCYTE_PSEUDOPOD_AMPLITUDE_MAX: Final[float] = 0.55
MONOCYTE_PSEUDOPOD_WIDTH_RAD_MIN: Final[float] = 0.15
MONOCYTE_PSEUDOPOD_WIDTH_RAD_MAX: Final[float] = 0.35
# Cap on the summed pseudopod contribution (fraction of cell radius) so
# overlapping bumps cannot push boundary radial distances beyond the
# [0.4R, 2.2R] envelope asserted by the geometry property tests.
MONOCYTE_PSEUDOPOD_MAX_CONTRIBUTION: Final[float] = 0.65
# Asymmetric "flowing" pseudopod profile (SPEC §2): the leading half of
# each bump uses the full angular width while the trailing half is
# narrowed by this ratio, giving tapered, non-symmetric projections
# instead of rounded lobes.
MONOCYTE_PSEUDOPOD_TAPER_RATIO: Final[float] = 0.55
# Wide, low skirt fused to each bump so the pseudopod flows smoothly
# into the cell body instead of appearing as an isolated spike.
# Height = SKIRT_RATIO * bump amplitude; width = factor * bump width.
MONOCYTE_PSEUDOPOD_SKIRT_RATIO: Final[float] = 0.18
MONOCYTE_PSEUDOPOD_SKIRT_WIDTH_FACTOR: Final[float] = 2.2

# Reactive (large) lymphocyte skirt — mild high-frequency irregularity
# per IMPLEMENTATION_GUIDE Phase 2 (morphology enhancements)
LYMPHOCYTE_LARGE_SKIRT_COMPONENTS_MIN: Final[int] = 2
LYMPHOCYTE_LARGE_SKIRT_COMPONENTS_MAX: Final[int] = 4
LYMPHOCYTE_LARGE_SKIRT_AMPLITUDE_MIN: Final[float] = 0.02
LYMPHOCYTE_LARGE_SKIRT_AMPLITUDE_MAX: Final[float] = 0.04
LYMPHOCYTE_LARGE_SKIRT_FREQUENCY_MIN: Final[int] = 5
LYMPHOCYTE_LARGE_SKIRT_FREQUENCY_MAX: Final[int] = 9

PERTURBATION_COEFFICIENTS: Final[dict[WBCType, list[tuple[float, int, str]]]] = {
    WBCType.NEUTROPHIL: NEUTROPHIL_PERTURBATION,
    WBCType.EOSINOPHIL: EOSINOPHIL_PERTURBATION,
    WBCType.BASOPHIL: BASOPHIL_PERTURBATION,
    WBCType.MONOCYTE: MONOCYTE_PERTURBATION,
    WBCType.LYMPHOCYTE_SMALL: LYMPHOCYTE_PERTURBATION,
    WBCType.LYMPHOCYTE_LARGE: LYMPHOCYTE_LARGE_PERTURBATION,
    WBCType.BAND_NEUTROPHIL: NEUTROPHIL_PERTURBATION,
}

# Cell size coefficient of variation — per SPEC §1
CELL_SIZE_CV: Final[float] = 0.08

# Target canvas fill fraction for single-cell generation — per SPEC §8.1
TARGET_CELL_CANVAS_FILL: Final[float] = 0.40

# Neutrophil lobe geometry — per SPEC §3.1
NEUTROPHIL_LOBE_RADIUS_FRACTION: Final[float] = 0.28
NEUTROPHIL_ARC_SPAN_MIN_DEG: Final[float] = 180.0
NEUTROPHIL_ARC_SPAN_MAX_DEG: Final[float] = 220.0
NEUTROPHIL_LOBE_OFFSET_FRACTION: Final[float] = 0.55

# Eosinophil/basophil bilobed nucleus geometry — per SPEC §3.1
BILOBED_LOBE_OFFSET_FRACTION: Final[float] = 0.25

# Monocyte indentation canvas size — large enough for morphological ops
MONOCYTE_INDENTATION_CANVAS_SIZE: Final[int] = 128

# Band neutrophil nucleus geometry — per SPEC §3.1
BAND_THICKNESS_FRACTION_MIN: Final[float] = 0.25
BAND_THICKNESS_FRACTION_MAX: Final[float] = 0.40
BAND_ARC_SPAN_MIN_DEG: Final[float] = 180.0
BAND_ARC_SPAN_MAX_DEG: Final[float] = 270.0
BAND_ARC_START_MAX_DEG: Final[float] = 90.0
BAND_ARC_RADIUS_FRACTION: Final[float] = 0.50

# Chromatic aberration edge threshold — per SPEC §8.4
CHROMATIC_ABERRATION_EDGE_THRESHOLD: Final[float] = 0.30

# Noise amplitude per cell type
NOISE_AMP: Final[dict[WBCType, float]] = {
    WBCType.NEUTROPHIL: 0.03,
    WBCType.EOSINOPHIL: 0.01,
    WBCType.BASOPHIL: 0.03,
    WBCType.MONOCYTE: 0.08,
    WBCType.LYMPHOCYTE_SMALL: 0.02,
    WBCType.LYMPHOCYTE_LARGE: 0.02,
    WBCType.BAND_NEUTROPHIL: 0.03,
}

# Cell radius in microns per type — per SPEC §1 (diameter / 2)
CELL_RADIUS_UM: Final[dict[WBCType, float]] = {
    WBCType.NEUTROPHIL: 6.25,
    WBCType.EOSINOPHIL: 7.0,
    WBCType.BASOPHIL: 6.0,
    WBCType.LYMPHOCYTE_SMALL: 4.0,
    WBCType.LYMPHOCYTE_LARGE: 6.0,
    WBCType.MONOCYTE: 8.0,
    WBCType.BAND_NEUTROPHIL: 6.25,
}

# Perlin noise parameters
PERLIN_OCTAVES: Final[int] = 4
PERLIN_PERSISTENCE: Final[float] = 0.5

# Microscope resolution — per SPEC §8.1
MICROSCOPE_RESOLUTION_UM_PER_PX: Final[float] = 0.25

# Default render scale — per SPEC §8.1
DEFAULT_RENDER_SCALE: Final[RenderScale] = RenderScale(um_per_px=MICROSCOPE_RESOLUTION_UM_PER_PX)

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
BASOPHIL_FILAMENT_WIDTH_UM_MIN: Final[float] = 0.5
BASOPHIL_FILAMENT_WIDTH_UM_MAX: Final[float] = 0.75

# Monocyte nucleus
MONOCYTE_NUCLEAR_PERTURBATION: Final[list[tuple[float, int, str]]] = [
    (0.20, 3, "sin"),
    (0.15, 5, "sin"),
    (0.10, 7, "sin"),
]

# The kidney-bean indentation (SPEC §3.1) and the pseudopod-bearing cell
# boundary (SPEC §2) both shrink the rendered nucleus/cell area below the
# nominal nc_ratio: the pseudopodia grow the cell area ~22% (measured
# 36081 -> 43979 px across seeds 10000-10029) while the kidney-bean
# indentation (SPEC §3.1) removes part of the nucleus area. Calibrated on
# the full pipeline (GT masks from return_masks=True, apply_microscopy=False,
# 512x512, seeds 10000-10029): this factor yields mean N:C 0.315
# [0.279, 0.381] with 30/30 seeds inside the [0.25, 0.40] band, against
# the SPEC §3.2 1:2 target (0.333) and the real-monocyte mean (~0.32,
# docs/reports baseline-vs-dataset). Fresh seeds 20000-20009 agree
# (mean 0.312). A previous factor of 1.15 was calibrated before the
# pseudopodia landed and left the pipeline at 0.268 — the unit test only
# measured an idealised circular cell mask and stayed blind to it.
MONOCYTE_NUCLEUS_AREA_COMPENSATION: Final[float] = 1.35

# Monocyte indentation parameters — polar-coordinate Gaussian model
MONOCYTE_INDENT_DEPTH_MIN: Final[float] = 0.18
MONOCYTE_INDENT_DEPTH_MAX: Final[float] = 0.32
MONOCYTE_INDENT_WIDTH_RAD: Final[float] = 0.45
MONOCYTE_SECONDARY_INDENT_PROBABILITY: Final[float] = 0.5
MONOCYTE_SECONDARY_INDENT_DEPTH_MIN: Final[float] = 0.05
MONOCYTE_SECONDARY_INDENT_DEPTH_MAX: Final[float] = 0.12
MONOCYTE_SECONDARY_INDENT_WIDTH_RAD: Final[float] = 0.25

# N:C ratios — per SPEC §3.2
NC_RATIO: Final[dict[WBCType, float]] = {
    WBCType.NEUTROPHIL: 0.25,
    WBCType.EOSINOPHIL: 0.25,
    WBCType.BASOPHIL: 0.33,
    WBCType.MONOCYTE: 0.33,
    WBCType.LYMPHOCYTE_SMALL: 0.80,
    WBCType.LYMPHOCYTE_LARGE: 0.50,
    WBCType.BAND_NEUTROPHIL: 0.25,
}

# ============================================================
# Chromatin texture — per SPEC §3.3
# ============================================================


@dataclass(frozen=True)
class ChromatinParams:
    """Chromatin texture parameters for a single WBC type.

    Chromatin is rendered using layered fractal noise at three spatial scales,
    combined and thresholded to produce a two-tone dark/light map.

    Attributes:
        scale1: Spatial scale of the first noise layer (smaller = finer detail).
        octaves1: Number of octaves for the first noise layer.
        scale2: Spatial scale of the second noise layer (mid-range detail).
        octaves2: Number of octaves for the second noise layer.
        scale3: Spatial scale of the third noise layer (large-scale structure).
        octaves3: Number of octaves for the third noise layer.
        weight1: Weight for the first noise layer in the combined signal.
        weight2: Weight for the second noise layer.
        weight3: Weight for the third noise layer.
        threshold: Combined signal threshold — pixels above → dark, below → light.
        color_dark: RGB colour for chromatin (dense) regions.
        color_light: RGB colour for parachromatin (open) regions.
    """

    scale1: float
    octaves1: int
    scale2: float
    octaves2: int
    scale3: float
    octaves3: int
    weight1: float
    weight2: float
    weight3: float
    threshold: float
    color_dark: RGB
    color_light: RGB


CHROMATIN_PARAMS: Final[dict[WBCType, ChromatinParams]] = {
    WBCType.NEUTROPHIL: ChromatinParams(
        scale1=0.3,
        octaves1=6,
        scale2=0.8,
        octaves2=4,
        scale3=2.0,
        octaves3=2,
        weight1=0.3,
        weight2=0.5,
        weight3=0.2,
        threshold=0.65,
        color_dark=(74, 32, 96),
        color_light=(160, 128, 176),
    ),
    WBCType.EOSINOPHIL: ChromatinParams(
        scale1=0.3,
        octaves1=6,
        scale2=0.8,
        octaves2=4,
        scale3=2.0,
        octaves3=2,
        weight1=0.3,
        weight2=0.5,
        weight3=0.2,
        threshold=0.65,
        color_dark=(74, 32, 96),
        color_light=(160, 128, 176),
    ),
    WBCType.BASOPHIL: ChromatinParams(
        scale1=0.3,
        octaves1=6,
        scale2=0.8,
        octaves2=4,
        scale3=2.0,
        octaves3=2,
        weight1=0.3,
        weight2=0.5,
        weight3=0.2,
        threshold=0.60,
        color_dark=(74, 32, 96),
        color_light=(160, 128, 176),
    ),
    WBCType.MONOCYTE: ChromatinParams(
        scale1=0.5,
        octaves1=5,
        scale2=1.2,
        octaves2=4,
        scale3=3.0,
        octaves3=2,
        weight1=0.3,
        weight2=0.5,
        weight3=0.2,
        threshold=0.45,
        color_dark=(96, 48, 128),
        color_light=(180, 160, 200),
    ),
    WBCType.LYMPHOCYTE_SMALL: ChromatinParams(
        scale1=0.8,
        octaves1=4,
        scale2=2.0,
        octaves2=3,
        scale3=5.0,
        octaves3=1,
        weight1=0.2,
        weight2=0.4,
        weight3=0.4,
        threshold=0.75,
        color_dark=(48, 16, 64),
        color_light=(80, 48, 96),
    ),
    WBCType.LYMPHOCYTE_LARGE: ChromatinParams(
        scale1=0.8,
        octaves1=4,
        scale2=2.0,
        octaves2=3,
        scale3=5.0,
        octaves3=1,
        weight1=0.2,
        weight2=0.4,
        weight3=0.4,
        threshold=0.75,
        color_dark=(48, 16, 64),
        color_light=(80, 48, 96),
    ),
    WBCType.BAND_NEUTROPHIL: ChromatinParams(
        scale1=0.5,
        octaves1=4,
        scale2=1.2,
        octaves2=3,
        scale3=3.0,
        octaves3=1,
        weight1=0.4,
        weight2=0.4,
        weight3=0.2,
        threshold=0.45,
        color_dark=(74, 32, 96),
        color_light=(90, 50, 110),
    ),
}

# ============================================================
# Granule parameters — per SPEC §5
# ============================================================

# Poisson disc sampling radius (in pixels)
POISSON_DISC_RADIUS: Final[int] = 4

# ============================================================
# Vacuole parameters — per SPEC §6
# ============================================================
VACUOLE_COUNT: Final[dict[WBCType, tuple[int, int]]] = {
    WBCType.NEUTROPHIL: (0, 2),
    WBCType.EOSINOPHIL: (0, 1),
    WBCType.BASOPHIL: (0, 0),
    WBCType.MONOCYTE: (3, 15),
    WBCType.LYMPHOCYTE_SMALL: (0, 0),
    WBCType.LYMPHOCYTE_LARGE: (0, 1),
    WBCType.BAND_NEUTROPHIL: (0, 2),
}

VACUOLE_RADIUS_UM: Final[dict[WBCType, tuple[float, float]]] = {
    WBCType.NEUTROPHIL: (0.5, 1.5),
    WBCType.EOSINOPHIL: (1.0, 2.0),
    WBCType.MONOCYTE: (0.5, 4.0),
    WBCType.LYMPHOCYTE_LARGE: (0.5, 1.0),
    WBCType.BAND_NEUTROPHIL: (0.5, 1.5),
}

# Vacuole membrane irregularity — per SPEC §6, vacuoles are irregular,
# membrane-bound vesicles, not perfect circles. Each vacuole gets a
# sinusoidal radial wobble of `amplitude` (fraction of the local ellipse
# radius) at an integer lobe frequency. The INSET factor keeps the
# wobbled boundary inside the placement ellipse that generate_vacuoles
# validated against the cytoplasm mask: INSET * (1 + WOBBLE_MAX) <= 1.
VACUOLE_MEMBRANE_WOBBLE_MIN: Final[float] = 0.08
VACUOLE_MEMBRANE_WOBBLE_MAX: Final[float] = 0.16
VACUOLE_MEMBRANE_LOBE_COUNT_MIN: Final[int] = 2
VACUOLE_MEMBRANE_LOBE_COUNT_MAX: Final[int] = 4
VACUOLE_MEMBRANE_INSET: Final[float] = 0.85

# ============================================================
# Microscopy parameters — per SPEC §8
# ============================================================

# Depth of field Gaussian blur sigma values per region — per SPEC §8.2
DOF_SIGMA_NUCLEUS: Final[float] = 0.3
DOF_SIGMA_CYTOPLASM: Final[float] = 0.7
DOF_SIGMA_PERIPHERY: Final[float] = 1.2
DOF_SIGMA_BACKGROUND: Final[float] = 0.0

# Illumination — per SPEC §8.3
VIGNETTE_STRENGTH: Final[float] = 0.08
DIRECTIONAL_BIAS_STRENGTH: Final[float] = 0.05
CENTRE_BRIGHTNESS_VAR: Final[float] = 0.04

# Resolution limit — per SPEC §8.1
RESOLUTION_LIMIT_SIGMA: Final[float] = 0.4

# Optical artifacts — per SPEC §8.4
CHROMATIC_ABERRATION_SHIFT: Final[float] = 0.5
CHROMATIC_ABERRATION_SIGMA: Final[float] = 0.2
SPHERICAL_ABERRATION_EDGE_FACTOR: Final[float] = 0.02
DUST_SCRATCH_COUNT_MIN: Final[int] = 5
DUST_SCRATCH_COUNT_MAX: Final[int] = 15
DUST_SCRATCH_SIZE_MIN_PX: Final[int] = 1
DUST_SCRATCH_SIZE_MAX_PX: Final[int] = 3
DUST_SCRATCH_OPACITY_MIN: Final[float] = 0.5
DUST_SCRATCH_OPACITY_MAX: Final[float] = 1.0

# Stain variation — per SPEC §7.4
STAIN_NOISE_SIGMA_MIN: Final[float] = 5.0
STAIN_NOISE_SIGMA_MAX: Final[float] = 10.0
STAIN_PRECIPITATE_COUNT_MIN: Final[int] = 5
STAIN_PRECIPITATE_COUNT_MAX: Final[int] = 20
STAIN_PRECIPITATE_SIZE_UM_MIN: Final[float] = 0.5
STAIN_PRECIPITATE_SIZE_UM_MAX: Final[float] = 2.0
STAIN_PRECIPITATE_OPACITY_MIN: Final[float] = 0.3
STAIN_PRECIPITATE_OPACITY_MAX: Final[float] = 0.8
STAIN_PRECIPITATE_COLOR: Final[tuple[int, int, int]] = (16, 8, 32)
UNEVEN_STAIN_BRIGHTNESS_VAR: Final[float] = 0.05

# ============================================================
# Blood smear composition — per SPEC §9
# ============================================================

# Canvas size — per SPEC §8.1
BLOOD_SMEAR_CANVAS_SIZE: Final[tuple[int, int]] = (1024, 1024)

# WBC count per smear — per SPEC §9
BLOOD_SMEAR_WBC_COUNT_MIN: Final[int] = 5
BLOOD_SMEAR_WBC_COUNT_MAX: Final[int] = 20

# RBC count per smear — per SPEC §9
BLOOD_SMEAR_RBC_COUNT_MIN: Final[int] = 200
BLOOD_SMEAR_RBC_COUNT_MAX: Final[int] = 500

# RBC dimensions — per SPEC §9
RBC_DIAMETER_UM_MIN: Final[float] = 6.0
RBC_DIAMETER_UM_MAX: Final[float] = 8.0

# Cell placement — per IMPLEMENTATION_GUIDE Phase 6
MAX_CELL_OVERLAP_FRACTION: Final[float] = 0.20
CELL_ROTATION_RANGE_DEG: Final[float] = 360.0

# ============================================================
# WBC biological diameters — per SPEC §1
# ============================================================

WBC_DIAMETER_UM: Final[dict[WBCType, float]] = {
    WBCType.NEUTROPHIL: 12.5,
    WBCType.EOSINOPHIL: 14.0,
    WBCType.BASOPHIL: 12.0,
    WBCType.MONOCYTE: 16.0,
    WBCType.LYMPHOCYTE_SMALL: 8.0,
    WBCType.LYMPHOCYTE_LARGE: 12.0,
    WBCType.BAND_NEUTROPHIL: 12.5,
}


def single_cell_render_scale(
    wbc_type: WBCType,
    image_size: tuple[int, int],
) -> RenderScale:
    """Derive an effective render scale for single-cell presentation.

    Computes um/px such that the biological diameter of the requested WBC type
    fills TARGET_CELL_CANVAS_FILL (40%) of the smallest canvas dimension.
    This produces a presentation-scale image where the cell appears at a
    biologically meaningful size relative to the canvas.

    Args:
        wbc_type: The white blood cell type whose biological diameter to use.
        image_size: Tuple of (height, width) in pixels.

    Returns:
        A RenderScale with um_per_px derived from the biological diameter
        and target canvas fill fraction.

    Raises:
        ValueError: If image_size contains non-positive values.
    """
    if image_size[0] <= 0 or image_size[1] <= 0:
        raise ValueError(f"image_size must be positive, got {image_size}")

    min_dim = min(image_size)
    diameter_um = WBC_DIAMETER_UM.get(wbc_type, 12.0)
    target_displayed_diameter_px = min_dim * TARGET_CELL_CANVAS_FILL
    um_per_px = diameter_um / target_displayed_diameter_px

    return RenderScale(um_per_px=um_per_px)
