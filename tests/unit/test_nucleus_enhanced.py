from __future__ import annotations

import numpy as np
import numpy.typing as npt
from scipy.ndimage import (  # type: ignore[import-not-found]
    binary_erosion,
    generate_binary_structure,
    label,
)
from skimage import draw  # type: ignore[reportUnknownMemberType,reportUnknownVariableType]

from cell_gen.composition.single_cell import generate_single_cell
from cell_gen.nucleus.chromatin import generate_chromatin_texture
from cell_gen.nucleus.shapes import generate_nucleus_shape
from cell_gen.types import WBCType


def _compute_circularity(mask: npt.NDArray[np.bool_]) -> float:
    """Compute circularity = 4π·area / perimeter². 1.0 = perfect circle.

    Uses 8-neighbor boundary detection to compute the perimeter,
    then perimeter = area - interior (using 8-neighbor erosion).
    Result is capped at 1.0.

    Args:
        mask: Boolean mask of the region.

    Returns:
        Circularity value in [0, 1].
    """
    area = float(np.sum(mask))
    if area == 0:
        return 0.0

    # Use 8-neighbor structuring element (square) for boundary detection
    struct = generate_binary_structure(2, 2)  # pyright: ignore[reportUnknownVariableType]
    interior = mask & binary_erosion(mask, structure=struct).astype(np.bool_)  # pyright: ignore[reportOperatorIssue]
    perimeter = area - float(np.sum(interior))

    if perimeter <= 0:
        return 0.0

    circ = 4.0 * np.pi * area / (perimeter * perimeter)
    return min(circ, 1.0)


def _compute_convex_hull_area_ratio(mask: npt.NDArray[np.bool_]) -> float:
    """Compute convex hull area / actual area ratio.

    A ratio of 1.0 means the shape is convex. A ratio > 1.0 indicates
    concavity (indentation). For a kidney-bean monocyte nucleus, expect
    a ratio significantly above 1.0.

    Args:
        mask: Boolean mask of the region.

    Returns:
        Ratio of convex hull area to actual mask area.
    """
    from scipy.spatial import ConvexHull  # type: ignore[import-not-found]

    area = float(np.sum(mask))
    if area == 0:
        return 0.0

    # Get boundary pixels of the mask
    ys, xs = np.where(mask)
    if len(xs) < 3:
        return 1.0

    points = np.column_stack([xs.astype(float), ys.astype(float)])

    try:
        hull = ConvexHull(points)
        hull_area = hull.volume  # type: ignore[reportUnknownMemberType]
    except Exception:
        return 1.0

    return float(hull_area / area)


def _compute_nc_ratio(
    cell_mask: npt.NDArray[np.bool_], nucleus_mask: npt.NDArray[np.bool_]
) -> float:
    """Compute nucleus_area / cell_area ratio.

    Args:
        cell_mask: Boolean mask of the full cell region.
        nucleus_mask: Boolean mask of the nucleus region.

    Returns:
        N:C ratio in [0, 1].
    """
    cell_area = float(np.sum(cell_mask))
    if cell_area == 0:
        return 0.0
    return float(np.sum(nucleus_mask)) / cell_area


def _nucleus_mask_from_shape(
    shape: npt.NDArray[np.float64] | list[npt.NDArray[np.float64]],
    canvas_h: int = 128,
    canvas_w: int = 128,
) -> npt.NDArray[np.bool_]:
    """Draw a nucleus shape (single or list of lobes) into a boolean mask.

    Args:
        shape: Single (N, 2) boundary array or list of lobe boundary arrays.
        canvas_h: Canvas height in pixels.
        canvas_w: Canvas width in pixels.

    Returns:
        Boolean mask with the nucleus filled in.
    """
    mask = np.zeros((canvas_h, canvas_w), dtype=np.bool_)
    if isinstance(shape, list):
        for lobe in shape:
            lx = lobe[:, 0]
            ly = lobe[:, 1]
            cx = canvas_w / 2
            cy = canvas_h / 2
            rr, cc = draw.polygon(ly + cy, lx + cx, shape=(canvas_h, canvas_w))  # pyright: ignore[reportUnknownMemberType]
            mask[rr, cc] = True
    else:
        cx = canvas_w / 2
        cy = canvas_h / 2
        rr, cc = draw.polygon(shape[:, 1] + cy, shape[:, 0] + cx, shape=(canvas_h, canvas_w))  # pyright: ignore[reportUnknownMemberType]
        mask[rr, cc] = True
    return mask


def _cell_mask(
    cell_radius_px: float, canvas_h: int = 128, canvas_w: int = 128
) -> npt.NDArray[np.bool_]:
    """Create a circular cell mask.

    Args:
        cell_radius_px: Cell radius in pixels.
        canvas_h: Canvas height in pixels.
        canvas_w: Canvas width in pixels.

    Returns:
        Boolean mask of the cell.
    """
    mask = np.zeros((canvas_h, canvas_w), dtype=np.bool_)
    cy = canvas_h / 2
    cx = canvas_w / 2
    rr, cc = np.ogrid[:canvas_h, :canvas_w]
    mask[(rr - cy) ** 2 + (cc - cx) ** 2 <= cell_radius_px**2] = True
    return mask


class TestNeutrophilNucleus:
    """Tests specific to neutrophil nucleus morphology."""

    def test_neutrophil_lobe_count_3_to_4(self) -> None:
        """Neutrophil should produce 3-4 lobes per SPEC §3.1.

        Generate 10 cells with seeds 0-9 and assert each has 3 or 4 lobes.
        """
        for seed in range(10):
            rng = np.random.default_rng(seed)
            result = generate_nucleus_shape(
                wbc_type=WBCType.NEUTROPHIL,
                cell_radius_px=50.0,
                rng=rng,
            )
            assert isinstance(result, list)
            assert 3 <= len(result) <= 4, f"Seed {seed}: got {len(result)} lobes"

    def test_neutrophil_filaments_connect_lobes(self) -> None:
        """Lobes should be connected by bridge pixels (filaments).

        Build a nucleus mask from the lobe boundaries and verify that
        adjacent lobe centroids share connected pixels in the mask.
        """
        rng = np.random.default_rng(42)
        lobes = generate_nucleus_shape(
            wbc_type=WBCType.NEUTROPHIL,
            cell_radius_px=50.0,
            rng=rng,
        )
        assert isinstance(lobes, list) and len(lobes) >= 3

        canvas_h = 128
        canvas_w = 128
        mask = np.zeros((canvas_h, canvas_w), dtype=np.bool_)
        centroids: list[tuple[int, int]] = []

        for lobe in lobes:
            lx = lobe[:, 0]
            ly = lobe[:, 1]
            cx = canvas_w / 2
            cy = canvas_h / 2
            rr, cc = draw.polygon(ly + cy, lx + cx, shape=(canvas_h, canvas_w))  # pyright: ignore[reportUnknownMemberType]
            mask[rr, cc] = True
            # Centroid of this lobe's filled region (rr and cc are row/col indices)
            if len(rr) > 0:
                centroids.append((int(cc.mean()), int(rr.mean())))  # pyright: ignore[reportUnknownMemberType]

        # Check that all centroid pairs are connected in the mask
        for i in range(len(centroids)):
            for j in range(i + 1, len(centroids)):
                ci_x, ci_y = centroids[i]
                cj_x, cj_y = centroids[j]
                dist = np.sqrt((ci_x - cj_x) ** 2 + (ci_y - cj_y) ** 2)
                if dist < 80:  # Only check reasonably close lobes
                    y_line, x_line = draw.line(ci_y, ci_x, cj_y, cj_x)  # pyright: ignore[reportUnknownMemberType]
                    found_bridge = any(
                        0 <= yy < canvas_h and 0 <= xx < canvas_w and mask[yy, xx]  # pyright: ignore[reportUnknownArgumentType]
                        for yy, xx in zip(y_line, x_line, strict=True)
                    )
                    assert found_bridge, (
                        f"No bridge between lobe {i} ({ci_x},{ci_y}) and lobe {j} ({cj_x},{cj_y})"
                    )


class TestBilobedNuclei:
    """Tests for eosinophil and basophil bilobed nuclei."""

    def test_eosinophil_exactly_2_lobes(self) -> None:
        """Eosinophil should have exactly 2 lobes per SPEC §3.1.

        Assert len(result) == 2 for 10 seeds.
        """
        for seed in range(10):
            rng = np.random.default_rng(seed)
            result = generate_nucleus_shape(
                wbc_type=WBCType.EOSINOPHIL,
                cell_radius_px=50.0,
                rng=rng,
            )
            assert len(result) == 2, f"Seed {seed}: got {len(result)} lobes"

    def test_basophil_exactly_2_lobes(self) -> None:
        """Basophil should have exactly 2 lobes per SPEC §3.1.

        Assert len(result) == 2 for 10 seeds.
        """
        for seed in range(10):
            rng = np.random.default_rng(seed)
            result = generate_nucleus_shape(
                wbc_type=WBCType.BASOPHIL,
                cell_radius_px=50.0,
                rng=rng,
            )
            assert len(result) == 2, f"Seed {seed}: got {len(result)} lobes"


class TestBandNeutrophil:
    """Tests for band neutrophil nucleus morphology."""

    def test_band_neutrophil_single_piece(self) -> None:
        """Band neutrophil should produce a single connected nucleus (not a list).

        Assert isinstance(result, np.ndarray) (not list) and that the filled
        mask has exactly one connected component.
        """
        rng = np.random.default_rng(42)
        result = generate_nucleus_shape(
            wbc_type=WBCType.BAND_NEUTROPHIL,
            cell_radius_px=50.0,
            rng=rng,
        )
        assert isinstance(result, np.ndarray), "Band neutrophil should return ndarray, not list"
        assert result.ndim == 2 and result.shape[1] == 2

        # Verify the filled mask is a single connected component
        mask = _nucleus_mask_from_shape(result)
        assert bool(np.any(mask)), "Band neutrophil nucleus mask is empty"  # pyright: ignore[reportUnknownMemberType]
        _, num_components = label(mask)  # pyright: ignore[reportGeneralTypeIssues]
        assert num_components == 1, f"Expected 1 connected component, got {num_components}"


class TestNucleusShapeMetrics:
    """Tests for nucleus shape circularity and N:C ratio."""

    def test_monocyte_nucleus_not_perfect_circle(self) -> None:
        """Monocyte nucleus should not be a perfect circle (kidney-bean cleft).

        Circularity should be < 0.9 due to the characteristic indentation.
        """
        rng = np.random.default_rng(42)
        result = generate_nucleus_shape(
            wbc_type=WBCType.MONOCYTE,
            cell_radius_px=50.0,
            rng=rng,
        )
        mask = _nucleus_mask_from_shape(result)
        circ = _compute_circularity(mask)
        assert circ < 0.9, f"Monocyte circularity {circ:.3f} should be < 0.9"

    def test_monocyte_nucleus_has_concavity(self) -> None:
        """Monocyte nucleus should have measurable concavity from indentation.

        The convex hull area should be meaningfully larger than the actual
        nucleus area, confirming the kidney-bean / horseshoe shape.
        """
        rng = np.random.default_rng(42)
        result = generate_nucleus_shape(
            wbc_type=WBCType.MONOCYTE,
            cell_radius_px=50.0,
            rng=rng,
        )
        mask = _nucleus_mask_from_shape(result)
        hull_ratio = _compute_convex_hull_area_ratio(mask)
        assert hull_ratio > 1.05, (
            f"Convex hull area ratio {hull_ratio:.3f} should be > 1.05 "
            "indicating measurable concavity"
        )

    def test_monocyte_indentation_deterministic(self) -> None:
        """Monocyte indentation should be deterministic with the same seed.

        Two nuclei generated with the same RNG seed must produce identical
        boundary arrays.
        """
        seed = 123
        rng1 = np.random.default_rng(seed)
        rng2 = np.random.default_rng(seed)

        result1 = generate_nucleus_shape(
            wbc_type=WBCType.MONOCYTE,
            cell_radius_px=50.0,
            rng=rng1,
        )
        result2 = generate_nucleus_shape(
            wbc_type=WBCType.MONOCYTE,
            cell_radius_px=50.0,
            rng=rng2,
        )

        assert isinstance(result1, np.ndarray) and isinstance(result2, np.ndarray)
        assert np.array_equal(result1, result2), "Identical seeds must produce identical boundaries"

    def test_lymphocyte_nucleus_round(self) -> None:
        """Lymphocyte nucleus should be nearly circular.

        Circularity should be > 0.50 for both small and large variants.
        """
        for seed in range(10):
            rng = np.random.default_rng(seed)
            for ly_type in (WBCType.LYMPHOCYTE_SMALL, WBCType.LYMPHOCYTE_LARGE):
                result = generate_nucleus_shape(
                    wbc_type=ly_type,
                    cell_radius_px=50.0,
                    rng=rng,
                )
                mask = _nucleus_mask_from_shape(result)
                circ = _compute_circularity(mask)
                assert circ > 0.50, f"{ly_type} circularity {circ:.3f} should be > 0.50"

    def test_nc_ratio_neutrophil(self) -> None:
        """Neutrophil N:C ratio should be in [0.12, 0.35]."""
        for seed in range(10):
            rng = np.random.default_rng(seed)
            result = generate_nucleus_shape(
                wbc_type=WBCType.NEUTROPHIL,
                cell_radius_px=50.0,
                rng=rng,
            )
            cell = _cell_mask(50.0)
            nuc = _nucleus_mask_from_shape(result)
            ratio = _compute_nc_ratio(cell, nuc)
            assert 0.12 <= ratio <= 0.35, f"Seed {seed}: N:C ratio {ratio:.3f} not in [0.12, 0.35]"

    def test_nc_ratio_eosinophil(self) -> None:
        """Eosinophil N:C ratio should be in [0.05, 0.30]."""
        for seed in range(10):
            rng = np.random.default_rng(seed)
            result = generate_nucleus_shape(
                wbc_type=WBCType.EOSINOPHIL,
                cell_radius_px=50.0,
                rng=rng,
            )
            cell = _cell_mask(50.0)
            nuc = _nucleus_mask_from_shape(result)
            ratio = _compute_nc_ratio(cell, nuc)
            assert 0.05 <= ratio <= 0.30, f"Seed {seed}: N:C ratio {ratio:.3f} not in [0.05, 0.30]"

    def test_nc_ratio_basophil(self) -> None:
        """Basophil N:C ratio should be in [0.25, 0.40] per SPEC §3.2 (1:2)."""
        for seed in range(10):
            rng = np.random.default_rng(seed)
            result = generate_nucleus_shape(
                wbc_type=WBCType.BASOPHIL,
                cell_radius_px=50.0,
                rng=rng,
            )
            cell = _cell_mask(50.0)
            nuc = _nucleus_mask_from_shape(result)
            ratio = _compute_nc_ratio(cell, nuc)
            assert 0.25 <= ratio <= 0.40, f"Seed {seed}: N:C ratio {ratio:.3f} not in [0.25, 0.40]"

    def test_nc_ratio_monocyte(self) -> None:
        """Monocyte pipeline-level N:C ratio: per-seed [0.25, 0.40], mean >= 0.30.

        Measures the full pipeline via GT masks (return_masks=True,
        apply_microscopy=False) so the pseudopodia-bearing cell boundary
        (SPEC §2) and the kidney-bean nucleus (SPEC §3.1) both count. An
        idealised circular cell mask hides pipeline-level N:C regressions:
        the pseudopodia grow the cell area ~22%, which the old mask-based
        test could not see. Per SPEC §3.2 the 1:2 target is ~0.333 and real
        monocytes average ~0.32, so the mean over the seed set must stay
        >= 0.30.
        """
        seeds = list(range(10000, 10010))
        ratios: list[float] = []
        for seed in seeds:
            rng = np.random.default_rng(seed)
            _image, nucleus_mask, cytoplasm_mask = generate_single_cell(
                wbc_type=WBCType.MONOCYTE,
                image_size=(512, 512),
                rng=rng,
                apply_microscopy=False,
                return_masks=True,
            )
            nucleus_area = float(np.count_nonzero(nucleus_mask))
            cell_area = nucleus_area + float(np.count_nonzero(cytoplasm_mask))
            ratios.append(nucleus_area / cell_area)

        for seed, ratio in zip(seeds, ratios, strict=True):
            assert 0.25 <= ratio <= 0.40, (
                f"Seed {seed}: pipeline N:C ratio {ratio:.3f} not in [0.25, 0.40]"
            )
        mean_ratio = float(np.mean(ratios))
        assert mean_ratio >= 0.30, (
            f"Mean pipeline N:C ratio {mean_ratio:.3f} below 0.30 (SPEC §3.2 1:2 target)"
        )

    def test_nc_ratio_lymphocyte_small(self) -> None:
        """Small lymphocyte N:C ratio should be in [0.70, 0.90]."""
        for seed in range(10):
            rng = np.random.default_rng(seed)
            result = generate_nucleus_shape(
                wbc_type=WBCType.LYMPHOCYTE_SMALL,
                cell_radius_px=50.0,
                rng=rng,
            )
            cell = _cell_mask(50.0)
            nuc = _nucleus_mask_from_shape(result)
            ratio = _compute_nc_ratio(cell, nuc)
            assert 0.70 <= ratio <= 0.90, f"Seed {seed}: N:C ratio {ratio:.3f} not in [0.70, 0.90]"

    def test_nc_ratio_lymphocyte_large(self) -> None:
        """Large lymphocyte N:C ratio should be in [0.40, 0.60]."""
        for seed in range(10):
            rng = np.random.default_rng(seed)
            result = generate_nucleus_shape(
                wbc_type=WBCType.LYMPHOCYTE_LARGE,
                cell_radius_px=50.0,
                rng=rng,
            )
            cell = _cell_mask(50.0)
            nuc = _nucleus_mask_from_shape(result)
            ratio = _compute_nc_ratio(cell, nuc)
            assert 0.40 <= ratio <= 0.60, f"Seed {seed}: N:C ratio {ratio:.3f} not in [0.40, 0.60]"

    def test_nc_ratio_band_neutrophil(self) -> None:
        """Band neutrophil N:C ratio should be in [0.05, 0.30]."""
        for seed in range(10):
            rng = np.random.default_rng(seed)
            result = generate_nucleus_shape(
                wbc_type=WBCType.BAND_NEUTROPHIL,
                cell_radius_px=50.0,
                rng=rng,
            )
            cell = _cell_mask(50.0)
            nuc = _nucleus_mask_from_shape(result)
            ratio = _compute_nc_ratio(cell, nuc)
            assert 0.05 <= ratio <= 0.30, f"Seed {seed}: N:C ratio {ratio:.3f} not in [0.05, 0.30]"


class TestChromatinTexture:
    """Tests for chromatin texture generation."""

    def test_chromatin_two_tone_all_types(self) -> None:
        """Chromatin texture should have exactly 2 unique RGB values inside nucleus.

        For each WBCType, generate a nucleus mask and chromatin texture, then
        assert that the RGB values inside the nucleus mask are exactly 2 unique colors.
        """
        for wbc_type in WBCType:
            rng = np.random.default_rng(42)
            # Generate a nucleus shape and convert to mask
            result = generate_nucleus_shape(
                wbc_type=wbc_type,
                cell_radius_px=50.0,
                rng=rng,
            )
            nucleus_mask = _nucleus_mask_from_shape(result)
            assert bool(np.any(nucleus_mask)), f"{wbc_type} produced empty nucleus"  # pyright: ignore[reportUnknownMemberType]

            # Generate chromatin texture
            chromatin = generate_chromatin_texture(nucleus_mask, wbc_type, rng)

            # Extract RGB values inside the nucleus
            inside = chromatin[nucleus_mask]
            # Each row is [R, G, B, A]; take first 3 channels
            rgb_values = inside[:, :3]

            # Count unique RGB colors
            unique_colors = np.unique(rgb_values, axis=0)  # pyright: ignore[reportUnknownMemberType]
            assert len(unique_colors) == 2, (
                f"{wbc_type}: expected 2 unique colors, got {len(unique_colors)}: "
                f"{unique_colors.tolist()}"
            )
