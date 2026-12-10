"""Tests for vacuole-stage RNG stream isolation (PR #4 review finding).

The vacuole stage must never consume the caller's shared random stream:
adding, removing, or changing vacuoles (count, configuration, wobble
parameters) must not shift the realisation of any other pipeline stage
that shares the rng — granule placement and colour jitter, RBC
placement, or the global stain/noise/artifact passes in a blood smear.
Determinism is preserved via the spawned child generator: the same
parent rng yields the same vacuole list, including wobble parameters.
"""

from __future__ import annotations

import math

import numpy as np
import numpy.typing as npt
import pytest
from scipy import ndimage  # type: ignore[import-untyped]
from skimage import draw  # type: ignore[import-not-found, reportUnknownVariableType]

from cell_gen.composition import single_cell as single_cell_module
from cell_gen.composition.blood_smear import generate_blood_smear
from cell_gen.composition.single_cell import generate_single_cell
from cell_gen.config import (
    DEFAULT_RENDER_SCALE,
    VACUOLE_COUNT,
    VACUOLE_MEMBRANE_LOBE_COUNT_MAX,
    VACUOLE_MEMBRANE_LOBE_COUNT_MIN,
    VACUOLE_MEMBRANE_WOBBLE_MAX,
    VACUOLE_MEMBRANE_WOBBLE_MIN,
)
from cell_gen.granules.placement import GranulePosition
from cell_gen.types import BoolArray, RenderScale, WBCType
from cell_gen.vacuoles.render import Vacuole, generate_vacuoles

# Isolation tolerance for the smear-level test: the only pixels allowed to
# differ when the vacuole configuration changes are the vacuole footprints
# of the affected cells — a small fraction of the canvas. Pre-fix, the
# shared-stream leak changed ~100% of smear pixels.
_SMEAR_DIFF_FRACTION_MAX = 0.02
_SMEAR_DIFF_BBOX_MAX_PX = 256

# Extra margin (pixel dilation) applied around each vacuole placement
# ellipse when building the expected diff footprint. render_vacuoles only
# writes inside the placement ellipse (INSET * (1 + WOBBLE_MAX) <= 1), so
# a small margin is sufficient.
_FOOTPRINT_MARGIN_PX = 2


def _make_masks(h: int = 512, w: int = 512) -> tuple[BoolArray, BoolArray]:
    """Create a circular cell mask with a smaller central nucleus mask.

    Args:
        h: Mask height.
        w: Mask width.

    Returns:
        (cytoplasm_mask, nucleus_mask) boolean arrays.
    """
    cy, cx = h // 2, w // 2
    rr, cc = np.ogrid[:h, :w]
    cell_mask = (rr - cy) ** 2 + (cc - cx) ** 2 <= 100**2
    nucleus_mask = (rr - cy) ** 2 + (cc - cx) ** 2 <= 30**2
    return cell_mask, nucleus_mask


class TestParentStreamIsolation:
    """generate_vacuoles must not consume the parent rng's bit stream."""

    def test_generate_vacuoles_leaves_parent_stream_untouched(
        self, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        """Parent's subsequent draws are identical for any vacuole configuration.

        Probes the exact isolation property at unit level: with the same
        seed and the same pre-existing stream state, the parent rng's next
        draws after generate_vacuoles must be byte-identical whether 0, 1,
        or many vacuoles are generated.
        """
        cell_mask, nucleus_mask = _make_masks()

        def probe(
            seed: int, count_cfg: tuple[int, int]
        ) -> tuple[list[Vacuole], npt.NDArray[np.float64]]:
            """Run generate_vacuoles with a patched count config and probe the stream.

            Args:
                seed: Seed for the parent generator.
                count_cfg: VACUOLE_COUNT entry to install for MONOCYTE.

            Returns:
                (vacuole list, parent's 64 subsequent uniform draws).
            """
            monkeypatch.setitem(VACUOLE_COUNT, WBCType.MONOCYTE, count_cfg)
            rng = np.random.default_rng(seed)
            rng.uniform(size=17)  # simulate mid-pipeline stream state
            vacuoles = generate_vacuoles(
                cytoplasm_mask=cell_mask,
                nucleus_mask=nucleus_mask,
                wbc_type=WBCType.MONOCYTE,
                render_scale=DEFAULT_RENDER_SCALE,
                rng=rng,
            )
            draws = rng.uniform(size=64)
            return vacuoles, draws

        vac_none, draws_none = probe(7, (0, 0))
        vac_one, draws_one = probe(7, (1, 1))
        vac_many, draws_many = probe(7, (3, 15))

        # Sanity: the configurations actually produced different vacuole counts.
        assert len(vac_none) == 0
        assert len(vac_one) == 1
        assert len(vac_many) >= 2

        # The parent's bit stream must be identical in all three runs.
        assert np.array_equal(draws_none, draws_one)
        assert np.array_equal(draws_none, draws_many)


class TestGranuleRealisationIsolation:
    """Acceptance (a): granule realisation independent of vacuole count."""

    @staticmethod
    def _render_cell_with_spy(
        monkeypatch: pytest.MonkeyPatch,
        wbc_type: WBCType,
        count_cfg: tuple[int, int],
        seed: int,
    ) -> tuple[npt.NDArray[np.uint8], list[Vacuole], list[GranulePosition]]:
        """Render a cell, capturing vacuole specs and granule positions.

        Wraps generate_vacuoles and render_granules as imported into
        composition.single_cell so the test can assert on the stage
        inputs/outputs of a single full-pipeline run.

        Args:
            monkeypatch: pytest monkeypatch fixture.
            wbc_type: Cell type to render.
            count_cfg: VACUOLE_COUNT entry to install for the cell type.
            seed: Seed for the cell's rng.

        Returns:
            (image, captured vacuoles, captured granule positions).
        """
        monkeypatch.setitem(VACUOLE_COUNT, wbc_type, count_cfg)

        captured_vacuoles: list[list[Vacuole]] = []
        captured_positions: list[list[GranulePosition]] = []

        real_generate = single_cell_module.generate_vacuoles
        real_render = single_cell_module.render_granules

        def spy_generate(
            cytoplasm_mask: BoolArray,
            nucleus_mask: BoolArray,
            wbc_type: WBCType,
            render_scale: RenderScale,
            rng: np.random.Generator,
        ) -> list[Vacuole]:
            vacuoles = real_generate(
                cytoplasm_mask=cytoplasm_mask,
                nucleus_mask=nucleus_mask,
                wbc_type=wbc_type,
                render_scale=render_scale,
                rng=rng,
            )
            captured_vacuoles.append(vacuoles)
            return vacuoles

        def spy_render(
            image: npt.NDArray[np.uint8],
            positions: list[GranulePosition],
            wbc_type: WBCType,
            rng: np.random.Generator,
            nucleus_mask: npt.NDArray[np.bool_] | None = None,
        ) -> npt.NDArray[np.uint8]:
            captured_positions.append(list(positions))
            return real_render(
                image=image,
                positions=positions,
                wbc_type=wbc_type,
                rng=rng,
                nucleus_mask=nucleus_mask,
            )

        monkeypatch.setattr(single_cell_module, "generate_vacuoles", spy_generate)
        monkeypatch.setattr(single_cell_module, "render_granules", spy_render)

        image = generate_single_cell(
            wbc_type=wbc_type,
            image_size=(256, 256),
            rng=np.random.default_rng(seed),
            apply_microscopy=False,
        )
        assert captured_vacuoles and captured_positions
        return image, captured_vacuoles[0], captured_positions[0]

    @staticmethod
    def _vacuole_footprint(
        vacuoles: list[Vacuole], shape: tuple[int, ...]
    ) -> npt.NDArray[np.bool_]:
        """Build the pixel footprint of the placement ellipses of all vacuoles.

        Args:
            vacuoles: Captured vacuole specifications.
            shape: (height, width, ...) of the image.

        Returns:
            Boolean mask dilated by _FOOTPRINT_MARGIN_PX around each
            placement ellipse.
        """
        h, w = shape[:2]
        footprint = np.zeros((h, w), dtype=np.bool_)
        for vac in vacuoles:
            rx = int(np.ceil(vac.radius)) + 1
            ry = int(np.ceil(vac.radius * vac.aspect)) + 1
            rr, cc = draw.ellipse(  # type: ignore[reportUnknownMemberType]
                round(vac.y), round(vac.x), ry, rx, shape=(h, w)
            )
            footprint[rr, cc] = True
        return ndimage.binary_dilation(footprint, iterations=_FOOTPRINT_MARGIN_PX)

    def test_monocyte_granule_pixels_identical_with_and_without_vacuoles(
        self, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        """Same seed, 0 vs >= 2 vacuoles: only vacuole pixels may differ.

        Monocytes are configured with zero granules, so the test forces a
        small granule count via _GRANULE_COUNT_RANGES to make the
        granule-realisation assertion meaningful. Granule positions must
        be identical and every pixel outside the vacuole footprints must
        be byte-identical between the two runs. Pre-fix, the vacuole draws
        shifted the shared stream and changed granule colour jitter across
        the whole cytoplasm.
        """
        from cell_gen.granules import placement as placement_module

        # Force granules on monocytes (default config yields none).
        monkeypatch.setitem(
            placement_module._GRANULE_COUNT_RANGES, WBCType.MONOCYTE, ((3, 5), (0, 0))
        )

        seed = 1003  # monocyte golden seed

        img_no_vac, vacs_no, pos_no = self._render_cell_with_spy(
            monkeypatch, WBCType.MONOCYTE, (0, 0), seed
        )
        img_vac, vacs_vac, pos_vac = self._render_cell_with_spy(
            monkeypatch, WBCType.MONOCYTE, (3, 15), seed
        )

        # Precondition: the two runs really differ in vacuole count.
        assert len(vacs_no) == 0
        assert len(vacs_vac) >= 2

        # Granule placement realisation is identical (and non-vacuous).
        assert len(pos_no) >= 3
        assert pos_no == pos_vac

        # Every differing pixel lies inside a (dilated) vacuole footprint;
        # equivalently, all granule-region pixels are byte-identical.
        diff = np.any(img_no_vac != img_vac, axis=2)
        assert diff.any(), "test setup error: expected visible vacuoles"
        footprint = self._vacuole_footprint(vacs_vac, img_vac.shape)
        outside = diff & ~footprint
        assert not outside.any(), (
            f"{int(outside.sum())} px differ outside vacuole footprints "
            "(granule realisation leaked into the shared stream)"
        )

    def test_eosinophil_granule_pixels_identical_with_and_without_vacuole(
        self, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        """Same seed, no vacuole vs 1 vacuole: only vacuole pixels may differ.

        Reproduces the original leak scenario (eosinophil seed 1001
        golden diff: ~87% of changed pixels were granule-jitter shift far
        from the vacuole) with a seed that yields one vacuole post-fix.
        Eosinophils carry 50-100 granules whose per-granule colour jitter
        is drawn from the shared stream inside render_granules.
        """
        seed = 1002  # yields 1 vacuole with the default (0, 1) config

        img_no_vac, vacs_no, pos_no = self._render_cell_with_spy(
            monkeypatch, WBCType.EOSINOPHIL, (0, 0), seed
        )
        img_vac, vacs_vac, pos_vac = self._render_cell_with_spy(
            monkeypatch, WBCType.EOSINOPHIL, (0, 1), seed
        )

        # Precondition: the two runs really differ in vacuole count.
        assert len(vacs_no) == 0
        assert len(vacs_vac) == 1

        # Granule placement realisation is identical (and non-vacuous).
        assert len(pos_no) >= 50
        assert pos_no == pos_vac

        diff = np.any(img_no_vac != img_vac, axis=2)
        assert diff.any(), "test setup error: expected a visible vacuole"
        footprint = self._vacuole_footprint(vacs_vac, img_vac.shape)
        outside = diff & ~footprint
        assert not outside.any(), (
            f"{int(outside.sum())} px differ outside the vacuole footprint "
            "(granule realisation leaked into the shared stream)"
        )


class TestWobbleDeterminism:
    """Acceptance (b): wobble parameters deterministic across runs."""

    def test_wobble_parameters_deterministic_across_repeated_runs(self) -> None:
        """Same seed yields identical vacuole lists including wobble params."""
        cell_mask, nucleus_mask = _make_masks()

        def run(seed: int) -> list[Vacuole]:
            return generate_vacuoles(
                cytoplasm_mask=cell_mask,
                nucleus_mask=nucleus_mask,
                wbc_type=WBCType.MONOCYTE,
                render_scale=DEFAULT_RENDER_SCALE,
                rng=np.random.default_rng(seed),
            )

        first = run(123)
        second = run(123)
        assert first == second  # dataclass equality incl. wobble fields
        assert len(first) >= 2

    def test_wobble_parameters_within_configured_ranges(self) -> None:
        """Wobble amplitude/frequency/phase respect the SPEC §6 constants."""
        cell_mask, nucleus_mask = _make_masks()
        vacuoles = generate_vacuoles(
            cytoplasm_mask=cell_mask,
            nucleus_mask=nucleus_mask,
            wbc_type=WBCType.MONOCYTE,
            render_scale=DEFAULT_RENDER_SCALE,
            rng=np.random.default_rng(5),
        )
        assert len(vacuoles) >= 2
        for vac in vacuoles:
            assert (
                VACUOLE_MEMBRANE_WOBBLE_MIN <= vac.wobble_amplitude <= VACUOLE_MEMBRANE_WOBBLE_MAX
            )
            assert (
                VACUOLE_MEMBRANE_LOBE_COUNT_MIN
                <= vac.wobble_frequency
                <= VACUOLE_MEMBRANE_LOBE_COUNT_MAX
            )
            assert 0.0 <= vac.wobble_phase < 2.0 * math.pi

    def test_full_cell_image_deterministic_across_repeated_runs(self) -> None:
        """Repeated full-pipeline renders with the same seed are identical."""
        first = generate_single_cell(
            wbc_type=WBCType.MONOCYTE,
            image_size=(256, 256),
            rng=np.random.default_rng(1003),
            apply_microscopy=False,
        )
        second = generate_single_cell(
            wbc_type=WBCType.MONOCYTE,
            image_size=(256, 256),
            rng=np.random.default_rng(1003),
            apply_microscopy=False,
        )
        assert np.array_equal(first, second)


class TestSmearLevelIsolation:
    """Acceptance (c): smear cells are not re-randomised by vacuole changes."""

    def test_smear_vacuole_config_change_confined_to_vacuole_pixels(
        self, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        """Changing monocyte vacuole count only alters vacuole pixels in a smear.

        Two smears share seed, cell counts, and rbc count; only the
        monocyte vacuole configuration differs. Post-fix, the differing
        pixels are confined to the vacuole footprints (a small fraction of
        the canvas, confined to a window smaller than half its side).
        Pre-fix, the shared-stream leak changed ~100% of smear pixels
        (granule jitter, RBC placement, global stain/noise/artifacts).
        """
        counts: dict[WBCType, int] = {
            WBCType.NEUTROPHIL: 2,
            WBCType.MONOCYTE: 1,
        }

        smear_default = generate_blood_smear(
            image_size=(512, 512),
            cell_counts=counts,
            rbc_count=10,
            rng=np.random.default_rng(3001),
        )

        monkeypatch.setitem(VACUOLE_COUNT, WBCType.MONOCYTE, (0, 0))

        smear_no_vac = generate_blood_smear(
            image_size=(512, 512),
            cell_counts=counts,
            rbc_count=10,
            rng=np.random.default_rng(3001),
        )

        diff = np.any(smear_default != smear_no_vac, axis=2)
        fraction = float(diff.mean())
        assert 0.0 < fraction < _SMEAR_DIFF_FRACTION_MAX, (
            f"{100.0 * fraction:.1f}% of smear pixels differ — vacuole stage "
            "leaked into the shared stream"
        )

        rows = np.where(diff.any(axis=1))[0]
        cols = np.where(diff.any(axis=0))[0]
        assert int(rows.max() - rows.min()) < _SMEAR_DIFF_BBOX_MAX_PX
        assert int(cols.max() - cols.min()) < _SMEAR_DIFF_BBOX_MAX_PX
