from __future__ import annotations

from enum import Enum
from typing import Any

import numpy as np
import numpy.typing as npt

RGB = tuple[int, int, int]
FloatArray = npt.NDArray[np.floating[Any]]
BoolArray = npt.NDArray[np.bool_]
UInt8Array = npt.NDArray[np.uint8]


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
