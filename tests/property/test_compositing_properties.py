from __future__ import annotations

"""Property-based tests for compositing and transform helpers.

Tests invariants of imaging helpers from cell_gen.imaging:
- alpha_over: shape, finiteness, channel ranges
- alpha_over_region: region-only modification
- resize_rgba: uint8 RGBA output, expected size
- resize_mask: boolean output, expected size
- rotate_rgba: uint8 RGBA output, shape preservation
- rotate_mask: boolean output, shape preservation

Uses small random arrays with fixed seeds for speed.
"""

import numpy as np  # noqa: E402

from cell_gen.imaging import (  # noqa: E402
    alpha_over,
    alpha_over_region,
    resize_mask,
    resize_rgba,
    rotate_mask,
    rotate_rgba,
)

_SEEDS: tuple[int, ...] = (0, 1, 2)


def _make_random_rgba(seed: int, h: int = 16, w: int = 16) -> np.ndarray:
    """Create a small random RGBA image with values in [0, 255].

    Args:
        seed: Random seed for reproducibility.
        h: Image height.
        w: Image width.

    Returns:
        Random RGBA image (h, w, 4) uint8.
    """
    rng = np.random.default_rng(seed=seed)
    return (rng.integers(0, 256, size=(h, w, 4), dtype=np.uint8)).copy()


def _make_random_bool_mask(seed: int, h: int = 16, w: int = 16) -> np.ndarray:
    """Create a small random boolean mask.

    Args:
        seed: Random seed for reproducibility.
        h: Mask height.
        w: Mask width.

    Returns:
        Random boolean mask (h, w).
    """
    rng = np.random.default_rng(seed=seed)
    return rng.random(size=(h, w)) > 0.5


# ---------------------------------------------------------------------------
# alpha_over properties
# ---------------------------------------------------------------------------


def test_alpha_over_output_shape() -> None:
    """alpha_over output shape matches input shape."""
    for seed in _SEEDS:
        src = _make_random_rgba(seed, 16, 16).astype(np.float64)
        dst = _make_random_rgba(seed + 100, 16, 16).astype(np.float64)
        result = alpha_over(src=src, dst=dst)
        assert result.shape == (16, 16, 4), f"Unexpected shape {result.shape} at seed {seed}"


def test_alpha_over_output_finite() -> None:
    """alpha_over output is finite."""
    for seed in _SEEDS:
        src = _make_random_rgba(seed, 16, 16).astype(np.float64)
        dst = _make_random_rgba(seed + 100, 16, 16).astype(np.float64)
        result = alpha_over(src=src, dst=dst)
        assert np.all(np.isfinite(result)), f"Non-finite values in alpha_over output at seed {seed}"


def test_alpha_over_alpha_channel_range() -> None:
    """Alpha channel stays within [0, 255]."""
    for seed in _SEEDS:
        src = _make_random_rgba(seed, 16, 16).astype(np.float64)
        dst = _make_random_rgba(seed + 100, 16, 16).astype(np.float64)
        result = alpha_over(src=src, dst=dst)
        alpha = result[:, :, 3]
        assert np.all(alpha >= 0) and np.all(alpha <= 255), (
            f"Alpha channel out of [0, 255] at seed {seed}: "
            f"min={float(alpha.min()):.2f}, max={float(alpha.max()):.2f}"
        )


def test_alpha_over_rgb_channel_range() -> None:
    """RGB channels stay within a sane numeric range [0, 255]."""
    for seed in _SEEDS:
        src = _make_random_rgba(seed, 16, 16).astype(np.float64)
        dst = _make_random_rgba(seed + 100, 16, 16).astype(np.float64)
        result = alpha_over(src=src, dst=dst)
        rgb = result[:, :, :3]
        assert np.all(rgb >= 0) and np.all(rgb <= 255), (
            f"RGB channels out of [0, 255] at seed {seed}"
        )


# ---------------------------------------------------------------------------
# alpha_over_region properties
# ---------------------------------------------------------------------------


def test_alpha_over_region_modifies_only_targeted_region() -> None:
    """alpha_over_region modifies only the targeted region."""
    h, w = 32, 32
    canvas = _make_random_rgba(0, h, w)
    original = canvas.copy()

    region_h, region_w = 8, 8
    y_off, x_off = 10, 10
    y_end = y_off + region_h
    x_end = x_off + region_w

    src = _make_random_rgba(1, region_h, region_w).astype(np.float64)
    dst = canvas[y_off:y_end, x_off:x_end].astype(np.float64)

    alpha_over_region(
        src=src,
        dst=dst,
        image=canvas,
        y_off=y_off,
        y_end=y_end,
        x_off=x_off,
        x_end=x_end,
    )

    # Pixels outside the region must be unchanged
    outside_mask = np.ones((h, w), dtype=bool)
    outside_mask[y_off:y_end, x_off:x_end] = False
    assert np.array_equal(canvas[outside_mask], original[outside_mask]), (
        "alpha_over_region modified pixels outside the targeted region"
    )

    # Pixels inside the region must be modified (src is non-zero)
    assert not np.array_equal(
        canvas[y_off:y_end, x_off:x_end], original[y_off:y_end, x_off:x_end]
    ), "alpha_over_region did not modify the targeted region"


# ---------------------------------------------------------------------------
# resize_rgba properties
# ---------------------------------------------------------------------------


def test_resize_rgba_returns_uint8_rgba() -> None:
    """resize_rgba returns uint8 RGBA output."""
    for seed in _SEEDS:
        img = _make_random_rgba(seed, 16, 16)
        result = resize_rgba(image=img, target_size=8)
        assert result.dtype == np.uint8, f"Expected uint8, got {result.dtype} at seed {seed}"
        assert result.shape[2] == 4, f"Expected 4 channels, got {result.shape[2]} at seed {seed}"


def test_resize_rgba_expected_canvas_size() -> None:
    """resize_rgba returns the expected canvas size (target_size * 2)."""
    for seed in _SEEDS:
        img = _make_random_rgba(seed, 16, 16)
        target = 8
        result = resize_rgba(image=img, target_size=target)
        expected = target * 2
        assert result.shape == (expected, expected, 4), (
            f"Expected ({expected}, {expected}, 4), got {result.shape} at seed {seed}"
        )


# ---------------------------------------------------------------------------
# resize_mask properties
# ---------------------------------------------------------------------------


def test_resize_mask_returns_boolean() -> None:
    """resize_mask returns boolean output."""
    for seed in _SEEDS:
        mask = _make_random_bool_mask(seed, 16, 16)
        result = resize_mask(mask=mask, target_size=8)
        assert result.dtype == np.bool_, f"Expected bool, got {result.dtype} at seed {seed}"


def test_resize_mask_expected_canvas_size() -> None:
    """resize_mask returns the expected canvas size (target_size * 2)."""
    for seed in _SEEDS:
        mask = _make_random_bool_mask(seed, 16, 16)
        target = 8
        result = resize_mask(mask=mask, target_size=target)
        expected = target * 2
        assert result.shape == (expected, expected), (
            f"Expected ({expected}, {expected}), got {result.shape} at seed {seed}"
        )


# ---------------------------------------------------------------------------
# rotate_rgba properties
# ---------------------------------------------------------------------------


def test_rotate_rgba_returns_uint8_rgba() -> None:
    """rotate_rgba returns uint8 RGBA output."""
    for seed in _SEEDS:
        img = _make_random_rgba(seed, 16, 16)
        result = rotate_rgba(image=img, angle=0.1)
        assert result.dtype == np.uint8, f"Expected uint8, got {result.dtype} at seed {seed}"
        assert result.shape[2] == 4, f"Expected 4 channels, got {result.shape[2]} at seed {seed}"


def test_rotate_rgba_preserves_shape() -> None:
    """rotate_rgba preserves input shape."""
    for seed in _SEEDS:
        img = _make_random_rgba(seed, 16, 16)
        result = rotate_rgba(image=img, angle=0.1)
        assert result.shape == img.shape, (
            f"Shape changed from {img.shape} to {result.shape} at seed {seed}"
        )


# ---------------------------------------------------------------------------
# rotate_mask properties
# ---------------------------------------------------------------------------


def test_rotate_mask_returns_boolean() -> None:
    """rotate_mask returns boolean output."""
    for seed in _SEEDS:
        mask = _make_random_bool_mask(seed, 16, 16)
        result = rotate_mask(mask=mask, angle=0.1)
        assert result.dtype == np.bool_, f"Expected bool, got {result.dtype} at seed {seed}"


def test_rotate_mask_preserves_shape() -> None:
    """rotate_mask preserves input shape."""
    for seed in _SEEDS:
        mask = _make_random_bool_mask(seed, 16, 16)
        result = rotate_mask(mask=mask, angle=0.1)
        assert result.shape == mask.shape, (
            f"Shape changed from {mask.shape} to {result.shape} at seed {seed}"
        )
