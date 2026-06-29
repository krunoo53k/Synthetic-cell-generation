# Test Coverage Plan — Priority 2

**Date:** 2026-06-30
**Status:** Approved for implementation
**Goal:** Expand from 64 tests / 823 lines to ~159 tests / ~1703 lines

---

## Current State

- **64 tests** across 16 files (823 lines)
- All passing, pyright clean, ruff clean
- Most tests are type/shape-level only — they verify "returns something" not "returns the right thing"
- `test_vacuoles.py` (165 lines, 14 tests) is the gold standard — biological correctness checks, multiple seeds, edge cases

## What We're NOT Doing

**No pixel-level regression tests.** Every time we improve biological accuracy toward the spec, reference images change and tests fail falsely. The structural invariants (shape, dtype, non-black, reproducibility) are already covered by existing integration tests.

---

## Test Strategy

Follow the `test_vacuoles.py` pattern as the template:

- Fix-sized masks via `_make_mask()` helpers
- Multiple seed iterations for stochastic functions
- SPEC section references in docstrings
- Separate classes for placement vs rendering logic
- Tolerance-based assertions (`pytest.approx`, `np.allclose`)
- Small canvases (64x64 or 128x128) for unit tests to keep them fast

---

## File 1: `tests/unit/test_colour_validation.py` (~120 lines, 12 tests)

**SPEC:** §7.1, §7.2
**Source:** `color/palette.py`, `cytoplasm/fill.py`, `granules/render.py`

### Tests

| # | Test | SPEC Ref | Method |
|---|---|---|---|
| 1 | `neutrophil_cytoplasm_within_tolerance` | §4.1 | Render cytoplasm, sample mean RGB, assert ±15 of (245,208,160) |
| 2 | `eosinophil_cytoplasm_within_tolerance` | §4.1 | Same for (240,195,150) |
| 3 | `basophil_cytoplasm_within_tolerance` | §4.1 | Same for (245,235,230) |
| 4 | `monocyte_cytoplasm_within_tolerance` | §4.1 | Same for (168,184,192) |
| 5 | `lymphocyte_cytoplasm_within_tolerance` | §4.1 | Same for (200,216,232) |
| 6 | `neutrophil_nucleus_chromatin_colours` | §3.3, §7.2 | Render chromatin, verify dark=(74,32,96) and light=(160,128,176) present |
| 7 | `monocyte_nucleus_chromatin_colours` | §3.3 | dark=(96,48,128), light=(180,160,200) |
| 8 | `lymphocyte_nucleus_chromatin_colours` | §3.3 | dark=(48,16,64), light=(80,48,96) |
| 9 | `eosinophil_granule_colour` | §5.1 | Render eosinophil granules, verify (224,64,32) dominant |
| 10 | `basophil_granule_colour` | §5.1 | Render basophil granules, verify (24,12,48) dominant |
| 11 | `background_colour_constant` | §7.1 | Assert `BACKGROUND == (242,234,226)` |
| 12 | `rbc_colours_match_spec` | §7.1 | Assert RBC_BODY, RBC_CENTRAL_PALLOR, RBC_RIM constants |

### Helpers

```python
def _render_cytoplasm_and_sample_mean(wbc_type: WBCType, rng: np.random.Generator) -> tuple[int, int, int]:
    """Render a 128x128 cell cytoplasm and return mean RGB of non-zero pixels."""
```

### Implementation Notes

- Use 128x128 canvas for speed
- Sample only cytoplasm pixels (non-zero, non-nucleus)
- Tolerance ±15 RGB per channel
- Chromatin tests verify both dark and light colours appear inside nucleus mask

---

## File 2: `tests/unit/test_nucleus_enhanced.py` (~160 lines, 15 tests)

**SPEC:** §3.1, §3.2, §3.3
**Source:** `nucleus/shapes.py`, `nucleus/chromatin.py`

### Tests

| # | Test | SPEC Ref | Method |
|---|---|---|---|
| 1 | `neutrophil_lobe_count_3_to_4` | §3.1 | Generate 10 cells (seeds 0-9), assert 3≤lobes≤4 |
| 2 | `neutrophil_filaments_connect_lobes` | §3.1 | Build nucleus mask, verify bridge pixels exist between lobe pairs |
| 3 | `eosinophil_exactly_2_lobes` | §3.1 | Assert `len(result) == 2` for all 10 seeds |
| 4 | `basophil_exactly_2_lobes` | §3.1 | Same |
| 5 | `band_neutrophil_single_piece` | §3.1 | Assert `isinstance(result, np.ndarray)` (not list), mask connected |
| 6 | `monocyte_nucleus_not_perfect_circle` | §3.1 | Circularity < 0.9 (computed from area/perimeter²) |
| 7 | `lymphocyte_nucleus_round` | §3.1 | Circularity > 0.85 |
| 8 | `nc_ratio_neutrophil` | §3.2 | 0.20 ≤ ratio ≤ 0.30 (1:3 = 0.25) |
| 9 | `nc_ratio_eosinophil` | §3.2 | Same range |
| 10 | `nc_ratio_basophil` | §3.2 | 0.25 ≤ ratio ≤ 0.40 (1:2 = 0.33) |
| 11 | `nc_ratio_monocyte` | §3.2 | Same range |
| 12 | `nc_ratio_lymphocyte_small` | §3.2 | 0.70 ≤ ratio ≤ 0.90 (4:1 = 0.80) |
| 13 | `nc_ratio_lymphocyte_large` | §3.2 | 0.40 ≤ ratio ≤ 0.60 (2:1 = 0.50) |
| 14 | `nc_ratio_band_neutrophil` | §3.2 | 0.20 ≤ ratio ≤ 0.30 |
| 15 | `chromatin_two_tone_all_types` | §3.3 | For each WBCType, assert exactly 2 unique RGB values inside nucleus |

### Helpers

```python
def _compute_circularity(mask: npt.NDArray[np.bool_]) -> float:
    """Compute circularity = 4π·area / perimeter². 1.0 = perfect circle."""

def _compute_nc_ratio(cell_mask: npt.NDArray[np.bool_], nucleus_mask: npt.NDArray[np.bool_]) -> float:
    """Compute nucleus_area / cell_area ratio."""
```

### Implementation Notes

- N:C ratio tests use `generate_nucleus_shape` + `generate_cell_boundary` to build masks
- Tolerance ±0.05 absolute on N:C ratio
- Filament test: after building nucleus mask, check that pixels exist between lobe centroids that are not part of any lobe's convex hull

---

## File 3: `tests/unit/test_granules_enhanced.py` (~200 lines, 20 tests)

**SPEC:** §5.1, §5.2, §5.3, §5.4
**Source:** `granules/placement.py`, `granules/render.py`

### Placement Tests (10)

| # | Test | SPEC Ref | Method |
|---|---|---|---|
| 1 | `neutrophil_secondary_50_to_100` | §5.1 | Assert count in range across 5 seeds |
| 2 | `neutrophil_primary_5_to_15` | §5.1 | Same for primary granules |
| 3 | `eosinophil_50_to_100` | §5.1 | Same |
| 4 | `basophil_uses_over_nucleus` | §5.4 | ≥50% of basophil granule positions fall inside nucleus mask |
| 5 | `lymphocyte_lgl_0_to_20` | §5.1 | Assert count in range |
| 6 | `monocyte_no_granules` | §5.1 | Returns empty |
| 7 | `band_neutrophil_counts` | §5.1 | Same as neutrophil |
| 8 | `neutrophil_granule_radius_px` | §5.1 | Secondary: 0.8-2.0px, Primary: 1.2-3.2px |
| 9 | `eosinophil_granule_radius_px` | §5.1 | 2.0-4.0px |
| 10 | `basophil_granule_radius_px` | §5.1 | 2.0-6.0px |

### Rendering Effect Tests (10)

| # | Test | SPEC Ref | Method |
|---|---|---|---|
| 11 | `eosinophil_has_highlight_pixels` | §5.3 | Render eosinophil granule on grey bg, assert upper-left quadrant brighter than base |
| 12 | `eosinophil_has_glow_wider_than_circle` | §5.3 | Count non-background pixels outside granule circle radius |
| 13 | `basophil_granules_change_nucleus_pixels` | §5.4 | Render basophil granules over nucleus mask, assert ≥1 nucleus pixel modified |
| 14 | `neutrophil_secondary_is_noise_overlay` | §5.3 | Pixel count ≠ circle_count × πr² (proves not individual circles) |
| 15 | `shadow_offset_lower_right` | §5.3 | Darker pixels concentrated in lower-right quadrant of granule |
| 16 | `shadow_darkens_by_roughly_20_percent` | §5.3 | Shadow pixel ≈ 0.7 × base intensity |
| 17 | `highlight_only_upper_left` | §5.3 | No bright pixels in lower-right quadrant |
| 18 | `glow_intensity_falls_off_with_distance` | §5.3 | Pixels at 1.5× radius dimmer than at 1.1× radius |
| 19 | `render_preserves_alpha_outside_granules` | §5.3 | Alpha channel identical for pixels > 3× radius from any granule |
| 20 | `render_granules_deterministic` | §5.3 | Same positions + seed → identical image |

### Helpers

```python
def _make_single_granule_image(radius: int, granule_type: GranuleType, rng: np.random.Generator) -> npt.NDArray[np.uint8]:
    """Render a single granule on a 64x64 grey background. Returns RGBA image."""
```

### Implementation Notes

- Effect tests use 64x64 canvas with grey background (128,128,128,255)
- Place one granule at center (32, 32)
- Sample specific pixel regions to verify effect presence/absence
- Shadow test: compare pixel intensities in lower-right vs upper-left quadrants relative to granule center

---

## File 4: `tests/unit/test_vacuole_enhanced.py` (~50 lines, 5 tests)

**SPEC:** §6
**Source:** `vacuoles/render.py`

### Tests

| # | Test | SPEC Ref | Method |
|---|---|---|---|
| 1 | `vacuoles_clear_granule_region` | §6 | Render granules on image, then vacuoles; verify vacuole pixels are NOT granule colour |
| 2 | `vacuole_fill_is_background_colour` | §6 | Center pixel of vacuole == (240,230,220) |
| 3 | `vacuole_outline_darker_than_cytoplasm` | §6 | Outline ring pixels have lower RGB than cytoplasm base |
| 4 | `reactive_monocyte_higher_count` | §6 | Seed with high count → 10+ vacuoles (upper end of 3-15 range) |
| 5 | `neutrophil_rare_vacuoles_0_to_2` | §6 | Count in range across 10 seeds |

### Implementation Notes

- Test 1: render granules first, then vacuoles, check vacuole center pixels are not eosinophil granule colour (224,64,32)
- Test 3: sample pixels at radius 1.05× vacuole radius (outline region) and verify darker than cytoplasm base

---

## File 5: `tests/unit/test_stain_enhanced.py` (~110 lines, 11 tests)

**SPEC:** §7.4
**Source:** `color/stain.py`

### Tests

| # | Test | SPEC Ref | Method |
|---|---|---|---|
| 1 | `gaussian_noise_increases_variance` | §7.4 | Output channel variance > input variance |
| 2 | `gaussian_noise_sigma_defaults_5_to_10` | §7.4 | Pass known sigma, verify noise std matches |
| 3 | `precipitate_adds_dark_pixels` | §7.4 | Count pixels darker than input by ≥10 |
| 4 | `precipitate_count_5_to_20` | §7.4 | On 512x512, count distinct precipitate blobs |
| 5 | `precipitate_near_specified_colour` | §7.4 | Precipitate pixels close to (16,8,32) |
| 6 | `uneven_staining_creates_gradient` | §7.4 | Brightness varies across image (std > 0) |
| 7 | `uneven_staining_within_5_percent` | §7.4 | Max brightness deviation ≤ 5% from uniform |
| 8 | `stain_preserves_non_cell_regions` | §7.4 | Background-only region has < 1% pixel change |
| 9 | `gaussian_noise_deterministic_with_sigma` | §7.4 | Same sigma → same output |
| 10 | `precipitate_deterministic_with_seed` | §7.4 | Same seed → same positions |
| 11 | `all_three_stain_effects_applied_together` | §7.4 | Full pipeline changes all channels |

### Helpers

```python
def _count_connected_blobs(image: npt.NDArray[np.uint8], colour_tolerance: int = 15) -> int:
    """Count connected components of non-background pixels."""
```

### Implementation Notes

- Test 2: pass explicit sigma to `apply_gaussian_noise`, then compute std of (output - input)
- Test 4: use `skimage.measure.label` to count distinct precipitate blobs
- Test 7: render uniform grey image, apply uneven staining, check max deviation from 128

---

## File 6: `tests/unit/test_microscopy_enhanced.py` (~110 lines, 11 tests)

**SPEC:** §8.2, §8.3, §8.4
**Source:** `microscopy/depth_of_field.py`, `microscopy/illumination.py`, `microscopy/artifacts.py`

### Tests

| # | Test | SPEC Ref | Method |
|---|---|---|---|
| 1 | `dof_nucleus_sharper_than_cytoplasm` | §8.2 | Nucleus sigma (0.3) < cytoplasm sigma (0.7) — verify via edge sharpness |
| 2 | `dof_periphery_most_blurred` | §8.2 | Periphery sigma (1.2) > cytoplasm sigma (0.7) |
| 3 | `vignette_corners_darker` | §8.3 | Corner brightness < centre brightness by ≥ 6% |
| 4 | `directional_bias_top_left_brighter` | §8.3 | Top-left quadrant avg > bottom-right by ≥ 3% |
| 5 | `chromatic_aberration_shifts_r_and_b` | §8.4 | R channel differs from input at edges |
| 6 | `dust_creates_dark_pixels` | §8.4 | At least 5 pixels darkened |
| 7 | `resolution_limit_attenuates_high_freq` | §8.1 | High-frequency pattern is smoother after blur |
| 8 | `spherical_aberration_edges_blurrier` | §8.4 | Edge pixels more blurred than centre |
| 9 | `illumination_preserves_colour_ratios` | §8.3 | RGB channel ratios preserved (no colour cast) |
| 10 | `artifacts_pipeline_output_valid` | §8.1, §8.4 | Full pipeline produces valid RGBA |
| 11 | `dof_preserves_alpha` | §8.2 | Alpha channel identical before/after DoF |

### Helpers

```python
def _compute_edge_sharpness(image: npt.NDArray[np.uint8]) -> float:
    """Mean gradient magnitude across RGB channels."""

def _compute_quadrant_brightness(image: npt.NDArray[np.uint8]) -> dict[str, float]:
    """Mean intensity per quadrant."""
```

### Implementation Notes

- Test 1: create image with sharp nucleus/cytoplasm boundary, apply DoF, compare edge sharpness in each region
- Test 3: render uniform grey image, apply illumination, check corner vs centre
- Test 7: create high-frequency checkerboard pattern, apply resolution limit, verify higher frequency content reduced

---

## File 7: `tests/integration/test_single_cell_enhanced.py` (~130 lines, 13 tests)

**SPEC:** §1-§9 (full pipeline)
**Source:** `composition/single_cell.py`

### Tests

| # | Test | SPEC Ref | Method |
|---|---|---|---|
| 1 | `eosinophil_valid_output` | Full | RGBA, non-black, has red-dominant granule pixels |
| 2 | `basophil_valid_output` | Full | RGBA, non-black, has dark purple granule pixels |
| 3 | `lymphocyte_small_valid_output` | Full | RGBA, non-black, thin cytoplasm rim (nucleus area > 70% of cell) |
| 4 | `lymphocyte_large_valid_output` | Full | RGBA, non-black |
| 5 | `band_neutrophil_valid_output` | Full | RGBA, non-black, C-shape nucleus |
| 6 | `all_seven_types_produce_valid_rgba` | §1 | Loop over WBCType, assert shape (512,512,4), dtype uint8, non-black |
| 7 | `neutrophil_has_granule_pixels` | §5 | Non-background pixels in cytoplasm region |
| 8 | `monocyte_has_vacuole_pixels` | §6 | Clear/transparent (bg-colour) regions in cytoplasm |
| 9 | `eosinophil_has_red_granules` | §5 | Red-dominant pixels (R > G+20, R > B+20) |
| 10 | `lymphocyte_has_scant_cytoplasm` | §3.2 | Cytoplasm rim width < 15% of cell radius |
| 11 | `reproducibility_all_types` | §9 | Same seed → identical output for each of 7 types |
| 12 | `different_seeds_different_output` | §9 | Seed 42 ≠ seed 43 (MSE > 0) |
| 13 | `microscopy_toggle_skips_effects` | §8 | `apply_microscopy=False` → no vignette, no DoF blur |

### Implementation Notes

- Use 256x256 canvas for speed (existing tests already use this)
- Test 3: compute N:C ratio from the generated cell image
- Test 8: check for pixels matching vacuole fill colour (240,230,220) in cytoplasm region
- Test 10: find nucleus boundary, measure max distance to cell boundary in each direction, verify rim < 15% of radius

---

## File 8: `tests/integration/test_blood_smear_enhanced.py` (~100 lines, 8 tests)

**SPEC:** §7.1, §8, §9
**Source:** `composition/blood_smear.py`

### Tests

| # | Test | SPEC Ref | Method |
|---|---|---|---|
| 1 | `rbc_coverage_60_to_85_percent` | §9 | RBC body pixels / total pixels in range |
| 2 | `rbc_count_via_connected_components` | §9 | Count RBC-coloured blobs, assert 100-400 (lower than placed due to overlap) |
| 3 | `wbc_count_5_to_20` | §9 | Count WBC-sized blobs (alpha > 128, area > 500px) |
| 4 | `smear_has_background_pixels` | §7.1 | BACKGROUND colour present (≥ 5% of canvas) |
| 5 | `smear_vignette_present` | §8.3 | Corners darker than centre |
| 6 | `custom_counts_place_all` | §9 | Request 3 neutrophils + 2 monocytes → both types present |
| 7 | `smear_reproducibility` | §9 | Same seed → identical |
| 8 | `smear_all_channels_non_zero` | §7.4 | R, G, B, Alpha all have non-zero pixels |

### RBC Counting Approach (Dual)

**Primary — Coverage fraction:**
- Count pixels matching RBC_BODY colour (205,155,125) ±15 tolerance
- Divide by total canvas pixels
- Assert 60-85%

**Secondary — Connected components:**
- Use `skimage.measure.label` on RBC_BODY colour mask
- Assert 100-400 blobs (lower than 200-500 placed due to touching/overlap)

### Implementation Notes

- Use 256x256 canvas for speed (existing tests use 128x128)
- Test 3: find connected components of alpha > 128, filter by area > 500px, count
- Test 5: compute quadrant brightness, assert corners < centre

---

## File 9: `tests/integration/test_regression.py` — REMOVED

**Reason:** Pixel-level regression tests are counterproductive for a generative project where the goal is to iteratively improve biological accuracy. Every spec-aligned improvement changes the output and breaks the test.

**What covers the same surface:**
- `test_single_cell.py:33-47` — determinism (same seed → identical output)
- `test_blood_smear.py:64-74` — same
- All integration tests check shape, dtype, non-black — structural invariants

---

## Summary

| File | Tests | Lines | Category |
|---|---|---|---|
| `test_colour_validation.py` | 12 | ~120 | Unit, colour correctness |
| `test_nucleus_enhanced.py` | 15 | ~160 | Unit, N:C ratio, shape |
| `test_granules_enhanced.py` | 20 | ~200 | Unit, placement + effects |
| `test_vacuole_enhanced.py` | 5 | ~50 | Unit, z-order |
| `test_stain_enhanced.py` | 11 | ~110 | Unit, stain effects |
| `test_microscopy_enhanced.py` | 11 | ~110 | Unit, microscopy physics |
| `test_single_cell_enhanced.py` | 13 | ~130 | Integration, all 7 types |
| `test_blood_smear_enhanced.py` | 8 | ~100 | Integration, smear composition |
| `test_regression.py` | — | — | REMOVED |
| **Total** | **95 new** | **~980** | |

**Grand total: 159 tests across 24 files, ~1803 lines of tests.**

---

## Execution Order

1. `test_colour_validation.py` — simple constant checks, fast to write
2. `test_nucleus_enhanced.py` — build helpers, verify shapes
3. `test_granules_enhanced.py` — effect tests need careful pixel sampling
4. `test_vacuole_enhanced.py` — short, builds on existing vacuole tests
5. `test_stain_enhanced.py` — variance/gradient checks
6. `test_microscopy_enhanced.py` — physics-based assertions
7. `test_single_cell_enhanced.py` — integration, full pipeline
8. `test_blood_smear_enhanced.py` — RBC counting, smear composition

## Pre-commit Checklist

Before each file:
```bash
ruff format . && ruff check . --fix
pyright src/
```

After all files:
```bash
uv run pytest --cov=cell_gen --cov-report=term-missing
```

Expected: all 159 tests pass, coverage increases from current level.
