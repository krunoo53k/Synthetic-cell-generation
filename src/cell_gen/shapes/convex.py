from __future__ import annotations

from typing import Any

import numpy as np
import numpy.typing as npt

# pyright: ignore[reportMissingTypeStubs]
from scipy.spatial import ConvexHull  # type: ignore[import-not-found]

__all__: list[str] = ["compute_convex_hull", "compute_convexity_defect"]


def compute_convex_hull(
    points: npt.NDArray[np.floating[Any]],
) -> npt.NDArray[np.floating[Any]]:
    """Compute the convex hull of a set of 2D points.

    Args:
        points: (N, 2) array of (x, y) coordinates.

    Returns:
        (M, 2) array of hull vertices in counter-clockwise order.
    """
    hull = ConvexHull(points)
    return points[hull.vertices]


def compute_convexity_defect(
    boundary: npt.NDArray[np.floating[Any]],
    hull: npt.NDArray[np.floating[Any]] | None = None,
) -> npt.NDArray[np.floating[Any]]:
    """Compute convexity defects of a boundary polygon.

    Convexity defects are points on the boundary that are significantly
    inside the convex hull, indicating indentations.

    Args:
        boundary: (N, 2) array of boundary points.
        hull: Optional precomputed convex hull. If None, computed from boundary.

    Returns:
        Array of defect depths (distance from boundary to hull).
    """
    if hull is None:
        hull = compute_convex_hull(boundary)

    depths = np.zeros(len(boundary), dtype=np.float64)
    for i, point in enumerate(boundary):
        min_dist = float("inf")
        for j in range(len(hull)):
            p1 = hull[j]
            p2 = hull[(j + 1) % len(hull)]
            dist = _point_to_segment_distance(point, p1, p2)
            if dist < min_dist:
                min_dist = dist
        depths[i] = min_dist

    return depths


def _point_to_segment_distance(
    point: npt.NDArray[np.floating[Any]],
    p1: npt.NDArray[np.floating[Any]],
    p2: npt.NDArray[np.floating[Any]],
) -> float:
    """Compute the perpendicular distance from a point to a line segment.

    Args:
        point: (2,) array of (x, y).
        p1: (2,) array of segment start.
        p2: (2,) array of segment end.

    Returns:
        Distance as float.
    """
    seg = p2 - p1
    seg_len = float(np.linalg.norm(seg))
    if seg_len < 1e-10:
        return float(np.linalg.norm(point - p1))

    t = max(0.0, min(1.0, float(np.dot(point - p1, seg)) / (seg_len * seg_len)))
    projection = p1 + t * seg
    return float(np.linalg.norm(point - projection))
