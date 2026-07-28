from __future__ import annotations

from dataclasses import dataclass
from enum import Enum
from typing import Any, Final

import numpy as np
import numpy.typing as npt

RGB = tuple[int, int, int]
RGBA = tuple[int, int, int, int]
FloatArray = npt.NDArray[np.floating[Any]]
BoolArray = npt.NDArray[np.bool_]
UInt8Array = npt.NDArray[np.uint8]

# Alpha channel constants
ALPHA_OPAQUE: Final[int] = 255
ALPHA_TRANSPARENT: Final[int] = 0


@dataclass(frozen=True)
class RenderScale:
    """Render scale context for physical-to-pixel conversions.

    Defines the microscope resolution (microns per pixel) used throughout
    the pipeline to ensure biological dimensions are consistent regardless
    of canvas size.

    Attributes:
        um_per_px: Micrometres per pixel. Lower values mean higher resolution.

    Raises:
        ValueError: If um_per_px is not strictly positive.
    """

    um_per_px: float

    def __post_init__(self) -> None:
        if self.um_per_px <= 0.0:
            raise ValueError("RenderScale.um_per_px must be positive")

    def to_px(self, um: float) -> float:
        """Convert micrometres to pixels.

        Args:
            um: Dimension in micrometres.

        Returns:
            Dimension in pixels.
        """
        return um / self.um_per_px


class WBCType(Enum):
    """White blood cell types supported by the generation pipeline.

    Each type determines the morphological parameters,
    chromatin pattern, and Wright-Giemsa colour palette.
    """

    NEUTROPHIL = "neutrophil"
    EOSINOPHIL = "eosinophil"
    BASOPHIL = "basophil"
    MONOCYTE = "monocyte"
    LYMPHOCYTE_SMALL = "lymphocyte_small"
    LYMPHOCYTE_LARGE = "lymphocyte_large"
    BAND_NEUTROPHIL = "band_neutrophil"
