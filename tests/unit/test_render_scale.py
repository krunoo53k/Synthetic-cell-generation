from __future__ import annotations

import pytest

from cell_gen.config import DEFAULT_RENDER_SCALE
from cell_gen.types import RenderScale


def test_render_scale_to_px() -> None:
    """um_to_px converts microns to pixels by dividing by um_per_px."""
    scale = RenderScale(um_per_px=0.25)
    assert scale.to_px(1.0) == pytest.approx(4.0)
    assert scale.to_px(0.5) == pytest.approx(2.0)
    assert scale.to_px(10.0) == pytest.approx(40.0)


def test_render_scale_to_px_half_resolution() -> None:
    """Coarser scale (0.5 um/px) yields fewer pixels per micron."""
    scale = RenderScale(um_per_px=0.5)
    assert scale.to_px(1.0) == pytest.approx(2.0)
    assert scale.to_px(4.0) == pytest.approx(8.0)


def test_render_scale_rejects_zero_resolution() -> None:
    """um_per_px of 0.0 must raise ValueError."""
    with pytest.raises(ValueError, match="must be positive"):
        RenderScale(um_per_px=0.0)


def test_render_scale_rejects_negative_resolution() -> None:
    """Negative um_per_px must raise ValueError."""
    with pytest.raises(ValueError, match="must be positive"):
        RenderScale(um_per_px=-0.25)


def test_render_scale_is_frozen() -> None:
    """RenderScale is a frozen dataclass — attributes cannot be mutated."""
    scale = RenderScale(um_per_px=0.25)
    with pytest.raises(AttributeError):
        scale.um_per_px = 0.5  # type: ignore[misc]  # frozen dataclass rejects assignment


def test_render_scale_equality() -> None:
    """Two RenderScales with the same um_per_px are equal."""
    a = RenderScale(um_per_px=0.25)
    b = RenderScale(um_per_px=0.25)
    assert a == b


def test_render_scale_inequality() -> None:
    """Two RenderScales with different um_per_px are not equal."""
    a = RenderScale(um_per_px=0.25)
    b = RenderScale(um_per_px=0.5)
    assert a != b


def test_default_render_scale_matches_spec() -> None:
    """DEFAULT_RENDER_SCALE.um_per_px matches SPEC §8.1 (0.25 um/px)."""
    assert DEFAULT_RENDER_SCALE.um_per_px == pytest.approx(0.25)


def test_default_render_scale_positive() -> None:
    """DEFAULT_RENDER_SCALE must not raise on construction."""
    # Already constructed at module import; just verify it is usable.
    assert DEFAULT_RENDER_SCALE.to_px(1.0) == pytest.approx(4.0)
