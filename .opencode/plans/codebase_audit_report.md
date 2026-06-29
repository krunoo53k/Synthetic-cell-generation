# Codebase Audit Report — Synthetic WBC Image Generator

**Date:** 2026-06-26
**Scope:** Full review of SPEC.md compliance, test quality, architecture, and code standards
**Files reviewed:** 30 source `.py` files, 16 test `.py` files, 3 design documents

---

## Part 1: SPEC Compliance Audit

### §1 Cell Size — Partially Compliant

| Cell Type | SPEC Mean Diameter (um) | Config Radius (um) | Derived Diameter (um) | Deviation |
|---|---|---|---|---|
| Neutrophil | 12.5 | 7.0 | 14.0 | +12% |
| Eosinophil | 14.0 | 7.5 | 15.0 | +7% |
| Basophil | 12.0 | 6.5 | 13.0 | +8% |
| Monocyte | 16.0 | 10.0 | 20.0 | +25% |
| Lymphocyte (small) | 8.0 | 5.0 | 10.0 | +25% |
| Lymphocyte (large) | 12.0 | 8.0 | 16.0 | +33% |

**Issue:** `config.py:55-63` defines `CELL_RADIUS_UM` values that do not match SPEC §1. The values appear to use a different scaling or are simply inconsistent. For example, monocyte mean diameter is 16 um per SPEC, so radius should be 8.0 um, but config has 10.0 um. This cascades into incorrect cell sizes throughout the pipeline.

**Missing:** No implementation of the 8% coefficient of variation (CV) for individual cell size variation described in SPEC §1. The `generate_single_cell` function uses a fixed 40% canvas fill target with no per-cell size jitter.

### §2 Cell Shape — Partially Compliant

**Implemented correctly:**
- Polar coordinate boundary generation: `r(θ) = R·(1 + perturbation(θ))` — `shapes/parametric.py:25-51`
- Perlin noise perturbation with configurable amplitude — `shapes/noise.py:12-45`
- All perturbation coefficients match SPEC §2 — `config.py:14-41`

**Missing:**
- **Monocyte pseudopodia** (SPEC §2: "add 2–4 pseudopodia, length 2–8 um, base width 1–3 um, tapering"). The perturbation function alone does not produce visible pseudopodial protrusions. This is a significant missing feature for monocyte realism.

**Minor:**
- `config.py:39` maps `LYMPHOCYTE_LARGE` to `LYMPHOCYTE_PERTURBATION` (0.03·sin(2θ) + noise). SPEC §2 says reactive lymphocytes should have "skirt-like irregularity" — a distinct perturbation pattern is not implemented.

### §3 Nucleus — Mostly Compliant

#### §3.1 Nuclear Shape

| Cell Type | SPEC Shape | Implementation | Status |
|---|---|---|---|
| Neutrophil | 3–4 ellipsoidal lobes + filaments | `shapes.py:97-148` — arc arrangement, `_bridge_lobes` for filaments | Correct |
| Eosinophil | Bilobed "spectacle" shape | `shapes.py:215-246` — 2 lobes with offset | Correct |
| Basophil | Bilobed/irregular, often obscured | Uses same bilobed as eosinophil; obscuration handled by granules | Correct |
| Monocyte | Folded/kidney-bean | `shapes.py:52-94` — perturbed ellipse + directional erosion | Correct |
| Lymphocyte | Round to slightly oval | `shapes.py:52-94` — perturbed circle | Correct |
| Band neutrophil | Continuous C-shape | `shapes.py:328-385` — Bézier curve with constant width | Correct |

**Issue:** `_bridge_lobes` at `nucleus/shapes.py:151` is marked `# pyright: ignore[reportUnusedFunction]` but IS used via renamed import in `single_cell.py:29-30`. The annotation is incorrect.

#### §3.2 N:C Ratio

`nucleus/shapes.py:68` computes `nucleus_radius = cell_radius_px * (nc_ratio**0.5)`. This correctly converts area ratios to radius ratios (e.g., 1:3 ratio → nucleus area = 25% of cell area → `r_nuc = r_cell * sqrt(0.25) = r_cell * 0.5`). The N:C ratios in `config.py:102-110` match SPEC §3.2 exactly.

#### §3.3 Chromatin Texture — Fully Compliant

`config.py:153-252` maps all chromatin parameters exactly to the SPEC §3.3 table:
- All four chromatin types (condensed_blocky, lacy_reticular, dense_compact, condensed)
- All scale/octave/weight/threshold parameters
- All dark/light RGB colours

`nucleus/chromatin.py:13-126` correctly implements the layered fractal noise approach with three spatial scales, normalization to [0,1], and thresholding.

### §4 Cytoplasm — Fully Compliant

| Feature | SPEC | Implementation | Status |
|---|---|---|---|
| Base colours | §4.1 table | `palette.py:24-59` CELL_PALETTE | Correct |
| Radial gradient | ±5-8% brightness | `fill.py:76-78` | Correct |
| Per-pixel noise | 3% variation | `fill.py:81` | Correct |
| Ground-glass (monocyte) | §4.2 | `texture.py:32-118` | Correct |
| Perinuclear Hof (lymphocyte) | §4.3, 30% prob, 2-5 um | `hof.py:23-137` | Correct |

### §5 Granules — Mostly Compliant

#### §5.1 Granule Parameters

`granules/placement.py:69-108` defines granule colours, radii, counts, and placement strategies that match SPEC §5.1:

| Cell Type | Secondary Count | Primary Count | Strategy | Status |
|---|---|---|---|---|
| Neutrophil | 80 (50-100 spec) | 10 (5-15 spec) | EVEN + SPARSE | Correct |
| Eosinophil | 75 (50-100 spec) | 0 | EVEN + EVEN | Correct |
| Basophil | 0 | 0 | OVER_NUCLEUS | Correct |
| Lymphocyte LGL | 0 | 0 (uses AZUROPHILIC) | SCATTERED | Correct |

**Note:** `config.py:257-265` has a `GRANULE_COUNT` dict that doesn't match SPEC, but it is overridden by `_GRANULE_COUNTS` in `placement.py:89-97`. The config value is dead code.

#### §5.2 Placement Strategies — Fully Compliant

All five strategies (`even`, `even_dense`, `sparse`, `clumped`, `scattered`) plus `over_nucleus` are implemented in `placement.py:257-480`. Poisson disc sampling is used for even distribution.

#### §5.3 Granule Rendering — Partially Compliant

| Effect | SPEC §5.3 | Implementation | Status |
|---|---|---|---|
| Filled circle/ellipse | Yes | `render.py:102-140` | Correct |
| Shadow | Darker area offset 0.5 px lower-right | `render.py:191-220` — annular ring (inner to outer radius) | **Deviation** |
| Highlight | White/light dot at 10 o'clock, 30% diameter, 0.3-0.5 opacity | `render.py:223-252` — upper-left quadrant, 50% radius, 40% opacity | Approximate |
| Glow | Outward Gaussian blur, 1 px radius, 0.3 opacity | `render.py:255-285` — radial gradient ring (1.0x to 1.6x radius) | **Deviation** |
| Secondary dust | Noise texture overlay | `render.py:143-188` — density map + threshold | Correct |

**Shadow deviation:** SPEC says "slightly darker area offset 0.5 px to lower-right". The implementation renders a shadow ring around the granule (annular region from 0.7r to 1.1r radius) rather than an offset shadow. This produces a different visual effect — a halo rather than a directional shadow.

**Glow deviation:** SPEC says "slight outward Gaussian blur, radius 1 px, opacity 0.3". The implementation renders a radial gradient ring from inner_r (1.0x radius) to outer_r (1.6x radius) with linearly fading intensity. This is a broader, more diffuse glow than a 1 px Gaussian blur.

#### §5.4 Nucleus Obscuration — Fully Compliant

Basophil granules use `OVER_NUCLEUS` placement strategy and are rendered over the nucleus mask.

### §6 Vacuoles — Fully Compliant

`vacuoles/render.py` implements all SPEC §6 requirements:
- Count: 3-15 for monocytes (config: `VACUOLE_COUNT`)
- Size: 1-8 um diameter → converted to pixels
- Shape: Slightly elliptical (aspect ratio 0.8-1.2)
- Fill: Background colour (240, 230, 220)
- Outline: 0.5 px, darker than cytoplasm
- Position: 60% periphery bias
- Z-order: Rendered after granules (in `single_cell.py:217-228`)

### §7 Wright-Giemsa Colour Palette — Mostly Compliant

#### §7.1 Background and RBC — Fully Compliant

All colours match SPEC §7.1 exactly:
- Background: (242, 234, 226) ✓
- RBC body: (205, 155, 125) ✓
- RBC central pallor: (220, 200, 185) ✓
- RBC rim: (180, 130, 100) ✓

#### §7.2 Per-Cell-Type Palette — Fully Compliant

All colours in `palette.py:24-59` match SPEC §7.2 table.

#### §7.4 Stain Artefacts — Fully Compliant

All three effects implemented in `color/stain.py`:
- Gaussian colour noise (σ = 5-10 per channel)
- Stain precipitate (5-20 specks, size 0.5-2 um, colour (16, 8, 32))
- Uneven staining (±5% brightness gradient)

**Dead code:** `palette.py:62-70` defines `GRANULE_PALETTE` with incorrect values (e.g., neutrophil granules listed as (160, 90, 50) which matches neither secondary nor primary granule colours). This constant is never imported or used anywhere in the codebase.

### §8 Microscopy Simulation — Partially Compliant

#### §8.1 Resolution — Fully Compliant

Target image sizes (512×512 single cell, 1024×1024 blood smear) match config. Resolution limit blur (σ = 0.4 px) implemented in `artifacts.py:30-52`.

#### §8.2 Depth of Field — Partially Compliant

SPEC §8.2 says: "build a per-pixel sigma map, then apply spatially-varying Gaussian blur using `scipy.ndimage.gaussian_filter`."

`depth_of_field.py:18-74` takes an approximation approach because scipy's `gaussian_filter` does not support per-pixel sigma values. Instead:
1. Build a sigma map (line 51-53) — correct
2. Normalize sigma values to [0,1] blend factors (line 56-58) — approximation
3. Apply maximum blur and blend back toward original (line 62-72) — approximation

This produces a reasonable approximation but is not the exact algorithm described in the spec. The nucleus (σ=0.3) will be less sharp than cytoplasm (σ=0.7), which is the correct relative behaviour.

#### §8.3 Illumination — Fully Compliant

All three effects implemented in `illumination.py:15-76`:
- Vignetting: 8% darker at corners (radial falloff) ✓
- Directional bias: Top-left 5% brighter ✓
- Centre-to-edge gradient: 3-5% brighter at centre ✓

#### §8.4 Optical Artefacts — Partially Compliant

| Artefact | SPEC | Implementation | Status |
|---|---|---|---|
| Chromatic aberration | R +0.5 px, B −0.5 px | `artifacts.py:55-105` — `np.roll(r, round(shift))` | **Imprecise** |
| Spherical aberration | σ_edge = σ_centre × (1 + d × 0.02) | `artifacts.py:108-155` | Correct |
| Dust/scratches | 5-15 dark pixels/lines, 1-3 px | `artifacts.py:158-212` | Correct |

**Chromatic aberration issue:** SPEC says shift by 0.5 px (sub-pixel). `np.roll(r, round(0.5))` rounds to 0 or 1 pixel shift. A true 0.5 px shift would require interpolation-based shifting, not integer array rolling.

### §9 Multi-Cell Blood Smear — Fully Compliant

`composition/blood_smear.py` implements:
- RBC background layer (200-500 count per §9)
- WBC placement with rejection sampling (≤20% overlap)
- Random rotation 0-360°
- Global microscopy effects after compositing

**Missing:** No test verifies the actual RBC count falls within 200-500 range.

### §10 Quality Checklist — What Passes / Fails

| Checklist Item | Status | Notes |
|---|---|---|
| Cell diameter within ±10% of mean | FAIL | `CELL_RADIUS_UM` values deviate by up to 33% from SPEC |
| N:C ratio matches §3.2 | PASS | Correctly computed via sqrt(area ratio) |
| Correct lobe count/shape | PASS | All 6 cell types produce correct nuclear morphology |
| Filaments in neutrophils | PASS | `_bridge_lobes` connects lobes |
| Chromatin pattern matches description | PASS | Two-tone thresholded noise produces correct patterns |
| Cytoplasm colour within ±15 RGB | PASS | Colours match §4.1 exactly |
| Ground-glass in monocytes | PASS | Implemented |
| Granule colour within ±20 RGB | PASS | Colours match §5.1 exactly |
| Granule distribution matches §5.2 | PASS | All strategies implemented |
| Refractile highlight on eosinophil | PARTIAL | Highlight exists but uses quadrant instead of 10 o'clock dot |
| Basophil granules obscure nucleus | PASS | OVER_NUCLEUS placement |
| 3-15 vacuoles in monocytes | PASS | Verified by tests |
| Vacuoles appear clear | PASS | Filled with background colour |
| Vacuoles above granules | PASS | Rendered after granules in pipeline |
| DoF blur creates 3D appearance | PASS | Spatially-varying blur implemented |
| Colours muted, no pure primaries | PASS | All colours are muted pastels |
| Stain artefacts present | PASS | Noise, precipitate, and gradient all applied |
| No features <0.2 um sharply resolved | PASS | Final σ=0.4 blur applied |

---

## Part 2: Test Quality Audit

### Test File Breakdown

#### `test_parametric.py` (37 lines) — Low Quality

| Test | What it checks | Missing |
|---|---|---|
| `test_generate_cell_boundary_returns_array` | Return type is ndarray, shape[1] == 2 | No verification of perturbation values |
| `test_generate_cell_boundary_positive_radius` | Mean distance ≈ 50px (30-70 range) | No per-type perturbation verification |
| `test_generate_cell_boundary_different_types` | Same point count for different types | No verification that shapes are actually different |

**Verdict:** Tests that the function returns something, not that it returns the *right* thing.

#### `test_nucleus.py` (48 lines) — Low Quality

| Test | What it checks | Missing |
|---|---|---|
| `test_generate_nucleus_shape_neutrophil_returns_list` | Returns list, len >= 2 | SPEC says 3-4 lobes, test accepts 2+ |
| `test_generate_nucleus_shape_monocyte_returns_array` | Returns ndarray, ndim==2 | No shape verification |
| `test_generate_nucleus_shape_all_types` | All types produce valid arrays | No biological correctness checks |

**Verdict:** Type-level tests only. No verification of lobe count, nucleus size, or shape characteristics.

#### `test_chromatin.py` (94 lines) — Good Quality

| Test | What it checks | Quality |
|---|---|---|
| `test_generate_chromatin_texture_returns_uint8` | Return type, dtype, shape | Good |
| `test_generate_chromatin_texture_respects_mask` | Zero outside nucleus mask | Good |
| `test_generate_chromatin_texture_alpha_outside_mask` | Alpha=0 outside mask | Good |
| `test_generate_chromatin_texture_two_tone` | Exactly 2 colours inside mask | Good |
| `test_generate_chromatin_texture_per_type_colours` | All 7 types use correct dark/light colours | **Excellent** |

**Verdict:** Best coverage in the nucleus module. Tests the two-tone property and per-type colour correctness.

#### `test_cytoplasm.py` (53 lines) — Low-Medium Quality

| Test | What it checks | Missing |
|---|---|---|
| `test_render_cytoplasm_returns_rgba` | Return type, dtype, shape | No colour verification |
| `test_render_cytoplasm_zero_in_nucleus` | Cytoplasm is zero in nucleus region | Good structural test |
| `test_apply_ground_glass_texture_preserves_shape` | Shape preservation | No amplitude verification |

**Verdict:** Missing colour validation and gradient verification.

#### `test_granules.py` (52 lines) — Low Quality

| Test | What it checks | Missing |
|---|---|---|
| `test_place_granules_neutrophil` | Returns list, len >= 50 | SPEC says 50-100 secondary + 5-15 primary; test only checks total >= 50 |
| `test_place_granules_excludes_nucleus` | No granule positions inside nucleus | Good |
| `test_render_granules_preserves_shape` | Shape preservation | No colour, effect, or rendering verification |

**Verdict:** Missing granule colour tests, rendering effect tests (shadow, highlight, glow), and placement strategy tests.

#### `test_vacuoles.py` (165 lines) — Excellent Quality ★

14 tests covering:
- Zero count for non-vacuole types
- Monocyte count range (3-15) across 10 seeds
- Large lymphocyte count (0-1) across 10 seeds
- Eosinophil/basophil return empty
- Vacuole positions within cytoplasm (not nucleus)
- 60% periphery bias (verifies >= 0.5 ratio)
- Radius range [2, 16] px
- Aspect ratio [0.8, 1.2]
- Determinism with same seed
- Empty cytoplasm returns empty list
- Render: shape preservation, pixel changes, empty list passthrough
- Render: RGBA support, alpha channel set to 255
- Render: fill colour matches palette

**Verdict:** This is the gold standard. Every other test file should follow this template.

#### `test_membrane.py` (32 lines) — Low Quality

| Test | What it checks | Missing |
|---|---|---|
| `test_render_nuclear_membrane_returns_rgba` | Return type, dtype, shape | No thickness verification |
| `test_render_nuclear_membrane_boundary_only` | Center is zero, boundary is non-zero | Good structural test |

#### `test_noise.py` (30 lines) — Good Quality

| Test | What it checks | Quality |
|---|---|---|
| `test_generate_perlin_noise_returns_array` | Shape matches theta, dtype is float64 | Good |
| `test_generate_perlin_noise_deterministic` | Same seed = same output | Good |
| `test_generate_perlin_noise_finite` | All values finite | Good |

#### `test_rbc.py` (54 lines) — Good Quality

| Test | What it checks | Quality |
|---|---|---|
| `test_generate_rbc_boundary_returns_correct_shape` | Shape (120,2), dtype float64 | Good |
| `test_generate_rbc_boundary_radius_correct` | Mean radius ≈ diameter/2 (±5%) | Good |
| `test_render_rbc_returns_rgba` | Shape (256,256,4), dtype uint8 | Good |
| `test_render_rbc_has_non_background_content` | Non-transparent pixels exist | Good |
| `test_render_rbc_with_rotation` | Rotation produces valid output | Good |

#### `test_stain.py` (31 lines) — Low Quality

All three tests only verify shape preservation. No verification that noise is applied, precipitate is added, or gradient is present.

#### `test_microscopy.py` (106 lines) — Low-Medium Quality

All tests only verify shape and alpha preservation. No tests for:
- Blur strength differences between regions
- Vignette darkness at corners
- Chromatic aberration channel shifts
- Dust/scratch presence

#### `test_single_cell.py` (47 lines) — Low Quality

| Test | What it checks | Missing |
|---|---|---|
| `test_generate_single_cell_neutrophil` | Shape (256,256,4), dtype uint8, non-black | No biological feature checks |
| `test_generate_single_cell_monocyte` | Same as neutrophil | No vacuole verification |
| `test_generate_single_cell_reproducible` | Same seed = identical output | Good |

**Missing:** No tests for eosinophil, basophil, lymphocyte (small/large), or band neutrophil. No colour verification, no granule count verification, no N:C ratio verification.

#### `test_blood_smear.py` (74 lines) — Low-Medium Quality

| Test | What it checks | Quality |
|---|---|---|
| `test_generate_blood_smear_returns_rgba` | Shape, dtype, non-black | Good |
| `test_generate_blood_smear_default_canvas_size` | 1024×1024 default | Good |
| `test_generate_blood_smear_wbc_count_in_range` | Has cells | Weak — doesn't count cells |
| `test_generate_blood_smear_all_wbc_types` | All 7 types produce valid output | Good |
| `test_generate_blood_smear_custom_cell_counts` | Custom counts work | Good |
| `test_generate_blood_smear_reproducibility` | Same seed = identical output | Good |

**Missing:** No RBC count verification (SPEC §9: 200-500). No WBC count verification (SPEC §9: 5-20).

### Test Coverage Summary

| Category | Tests Written | Tests Needed | Gap |
|---|---|---|---|
| Colour validation (§7) | 0 | ~10 | **Critical** |
| N:C ratio (§3.2) | 0 | 7 (one per type) | **Critical** |
| Granule effects (§5.3) | 0 | 5 | **High** |
| Vacuole z-order (§6) | 0 | 1 | **High** |
| DoF blur strength (§8.2) | 0 | 3 | **Medium** |
| Chromatin patterns (§3.3) | 0 | 2 | **Medium** |
| All 7 WBC types (§1) | 2 of 7 | 5 more | **High** |
| Regression tests (§5.3) | 0 | 7 | **High** |
| Lymphocyte features (§4.3) | 0 | 3 | **Medium** |
| RBC count (§9) | 0 | 1 | **Medium** |
| Pseudopodia (§2) | 0 | 1 | **Medium** |

---

## Part 3: Architecture & Code Quality

### Module Structure — Compliant

All modules follow AGENTS.md §2 layout. Each module maps to exactly one pipeline stage. No cross-concern merging detected.

### Type Annotations — Compliant

- `from __future__ import annotations` present in all modules ✓
- All public functions have typed parameters and return values ✓
- `__all__` lists defined in public modules ✓
- Shared types in `types.py` (RGB, RGBA, FloatArray, BoolArray, UInt8Array) ✓

### RNG Threading — Compliant

All stochastic functions accept `rng: np.random.Generator` parameter. No module-level `np.random.*` or `random.*` calls detected. ✓

### Naming Conventions — Compliant

- Modules: `snake_case` ✓
- Classes: `PascalCase` ✓
- Functions: `snake_case` ✓
- Constants: `UPPER_SNAKE_CASE` ✓
- Enums: `PascalCase` with `snake_case` members ✓
- Private: leading underscore ✓

### Docstrings — Compliant

All public functions have Google-style docstrings with Args, Returns, and optional Raises sections. ✓

### Magic Numbers — Partially Compliant

Most numeric constants are defined in `config.py` or as module-level constants. However:

| File | Issue |
|---|---|
| `nucleus/shapes.py:120` | Magic number `0.28` for lobe radius scaling |
| `nucleus/shapes.py:123` | Magic number `180-220` for arc span |
| `nucleus/shapes.py:127` | Magic number `0.55` for lobe offset |
| `nucleus/shapes.py:231` | Magic number `0.25` for bilobed offset |
| `nucleus/shapes.py:283` | Hardcoded canvas size `128, 128` |
| `granules/placement.py:292` | Magic number `10` for near-nucleus radius multiplier |
| `composition/single_cell.py:72` | Magic number `0.40` for target canvas fill |
| `microscopy/artifacts.py:90` | Magic number `0.3` for edge threshold |

### Dead Code

| File | Issue |
|---|---|
| `color/palette.py:62-70` | `GRANULE_PALETTE` dict — never imported or used |
| `shapes/convex.py` | `compute_convex_hull` and `compute_convexity_defect` — never imported or used |
| `nucleus/shapes.py:328` | `_generate_band_neutrophil` marked `reportUnusedFunction` but IS used in `generate_nucleus_shape` |

### Nested Loops (Performance Concern)

AGENTS.md §3.6 warns against nested `for` loops. The following modules use them:

| File | Location | Impact |
|---|---|---|
| `nucleus/chromatin.py:63` | `for ch in range(3)` | Minor — only 3 iterations |
| `nucleus/membrane.py:35-39` | Pixel-by-pixel membrane rendering | **High** — iterates over entire image for every pixel |
| `nucleus/membrane.py:57-65` | `_erosion` — nested loops | **High** — O(n²r²) per erosion call |
| `granules/render.py:119-140` | `_render_circle` — pixel-by-pixel | **High** — iterates over every granule's bounding box |
| `granules/render.py:202-220` | `_render_shadow` — pixel-by-pixel | **High** |
| `granules/render.py:234-252` | `_render_highlight` — pixel-by-pixel | **High** |
| `granules/render.py:266-285` | `_render_glow` — pixel-by-pixel | **High** |
| `color/stain.py:79-89` | `_apply_stain_precipitate` — pixel-by-pixel | Medium — only 5-20 specks |
| `color/stain.py:114-123` | `apply_uneven_staining` — pixel-by-pixel | **High** — iterates entire image |

The membrane rendering (`nucleus/membrane.py`) and granule rendering (`granules/render.py`) are the biggest performance concerns, as they use explicit nested loops where vectorized NumPy operations would be significantly faster.

---

## Part 4: Actionable Remediation Plan

### Priority 1 — Critical (Biological Correctness)

#### 1.1 Fix Cell Size Values
**File:** `config.py:55-63`
**Change:** Update `CELL_RADIUS_UM` to match SPEC §1 diameters / 2:
```
NEUTROPHIL: 6.25 (was 7.0)
EOSINOPHIL: 7.0 (was 7.5)
BASOPHIL: 6.0 (was 6.5)
MONOCYTE: 8.0 (was 10.0)
LYMPHOCYTE_SMALL: 4.0 (was 5.0)
LYMPHOCYTE_LARGE: 6.0 (was 8.0)
BAND_NEUTROPHIL: 6.25 (was 7.0)
```

#### 1.2 Implement Monocyte Pseudopodia
**File:** `nucleus/shapes.py` or new `nucleus/pseudopodia.py`
**Change:** Add pseudopodial protrusions to monocyte nucleus generation per SPEC §3.1:
- Generate 2-4 elongated protrusions from the perturbed ellipse boundary
- Each protrusion: length 2-8 um, base width 1-3 um, tapering to a point
- Use parametric curves or controlled boundary perturbation

#### 1.3 Implement 8% Size CV
**File:** `composition/single_cell.py`
**Change:** Add per-cell size jitter in `generate_single_cell`:
```python
size_cv = 0.08
cell_radius_px *= (1.0 + rng.normal(0, size_cv))
```

#### 1.4 Fix Shadow Rendering
**File:** `granules/render.py:191-220`
**Change:** Replace annular ring shadow with offset shadow:
- Offset shadow 0.5 px to lower-right of granule centre
- Render as darker pixels at the offset position with 0.2 opacity

#### 1.5 Fix Glow Rendering
**File:** `granules/render.py:255-285`
**Change:** Replace radial gradient ring with 1 px Gaussian blur glow:
- Use `scipy.ndimage.gaussian_filter` with σ=1 on a circle mask
- Apply at 0.3 opacity

### Priority 2 — High (Test Coverage)

#### 2.1 Add Colour Validation Tests
**File:** `tests/unit/test_colour.py` (new)
**Tests needed:**
- Neutrophil cytoplasm colour within ±15 RGB of (245, 208, 160)
- Eosinophil granule colour within ±20 RGB of (224, 64, 32)
- Basophil granule colour within ±20 RGB of (32, 16, 64)
- All cell type nucleus colours match SPEC §7.2
- Background colour matches (242, 234, 226)

#### 2.2 Add N:C Ratio Tests
**File:** `tests/unit/test_nucleus.py` (add)
**Tests needed:**
- For each of 7 WBC types, verify nucleus_area / cell_area matches §3.2 ratio

#### 2.3 Add Granule Effect Tests
**File:** `tests/unit/test_granules.py` (extend)
**Tests needed:**
- Eosinophil granules have highlight pixels (brighter than base colour)
- Eosinophil granules have glow pixels (wider than circle)
- Basophil granules render over nucleus (nucleus pixels changed)
- Neutrophil secondary granules use noise overlay (not individual circles)

#### 2.4 Add Vacuole Z-Order Test
**File:** `tests/unit/test_vacuoles.py` (add)
**Test:** Render granules first, then vacuoles; verify vacuole pixels override granule pixels

#### 2.5 Add Missing WBC Type Integration Tests
**File:** `tests/integration/test_single_cell.py` (extend)
**Tests needed:**
- Eosinophil, basophil, lymphocyte_small, lymphocyte_large, band_neutrophil
- Each should produce valid RGBA with non-black content

#### 2.6 Add Regression Tests
**File:** `tests/integration/test_regression.py` (new)
**Tests needed:**
- Save reference images for each cell type (PNG in repo)
- Assert pixel-level similarity within tolerance (e.g., MSE < 50)

### Priority 3 — Medium (Code Quality)

#### 3.1 Vectorize Membrane Rendering
**File:** `nucleus/membrane.py`
**Change:** Replace nested loops with vectorized NumPy operations:
```python
# Instead of pixel-by-pixel:
boundary = nucleus_mask & ~eroded
membrane[boundary] = color  # vectorized assignment
```

#### 3.2 Vectorize Granule Rendering
**File:** `granules/render.py`
**Change:** Replace pixel-by-pixel circle/shadow/highlight/glow rendering with:
- `skimage.draw.disk` for circle masks
- `scipy.ndimage.gaussian_filter` for glow
- Vectorized alpha compositing

#### 3.3 Vectorize Uneven Staining
**File:** `color/stain.py:114-123`
**Change:** Replace pixel loop with meshgrid-based vectorized computation:
```python
yy, xx = np.ogrid[:h, :w]
gradient = brightness_variation * (
    np.sin(freq_x * xx / w * 2 * np.pi + phase_x) +
    np.sin(freq_y * yy / h * 2 * np.pi + phase_y)
) / 2.0
```

#### 3.4 Clean Up Dead Code
**Files:** `color/palette.py:62-70`, `shapes/convex.py`
**Change:** Remove `GRANULE_PALETTE` constant and `convex.py` module (or use them if needed)

#### 3.5 Add Named Constants for Magic Numbers
**Files:** `config.py`, `nucleus/shapes.py`, `composition/single_cell.py`
**Change:** Extract magic numbers (0.28, 0.55, 0.40, etc.) into named constants in config.py

#### 3.6 Fix Chromatic Aberration Precision
**File:** `microscopy/artifacts.py:97-98`
**Change:** Use interpolation-based sub-pixel shift instead of `np.roll`:
```python
from scipy.ndimage import shift
r_shifted = shift(r, shift=round(shift), order=1)
```

### Priority 4 — Low (Nice to Have)

#### 4.1 Reactive Lymphocyte Perturbation
**File:** `config.py:29-31`
**Change:** Add distinct perturbation function for `LYMPHOCYTE_LARGE` with "skirt-like irregularity"

#### 4.2 Band Neutrophil Coverage
**File:** `tests/unit/test_nucleus.py`, `tests/integration/test_single_cell.py`
**Change:** Add tests specifically for band neutrophil nucleus shape

#### 4.3 Perinuclear Hof Tests
**File:** `tests/unit/test_cytoplasm.py` (extend)
**Change:** Add tests for Hof presence probability, size range, and colour lightening

---

## Appendix: Files Requiring Changes

| Priority | File | Change Type |
|---|---|---|
| 1.1 | `config.py` | Fix radius values |
| 1.2 | `nucleus/shapes.py` | Add pseudopodia |
| 1.3 | `composition/single_cell.py` | Add size CV |
| 1.4 | `granules/render.py` | Fix shadow |
| 1.5 | `granules/render.py` | Fix glow |
| 2.1 | `tests/unit/test_colour.py` | New file |
| 2.2 | `tests/unit/test_nucleus.py` | Add tests |
| 2.3 | `tests/unit/test_granules.py` | Extend |
| 2.4 | `tests/unit/test_vacuoles.py` | Add test |
| 2.5 | `tests/integration/test_single_cell.py` | Extend |
| 2.6 | `tests/integration/test_regression.py` | New file |
| 3.1 | `nucleus/membrane.py` | Vectorize |
| 3.2 | `granules/render.py` | Vectorize |
| 3.3 | `color/stain.py` | Vectorize |
| 3.4 | `color/palette.py`, `shapes/convex.py` | Remove dead code |
| 3.5 | `config.py`, `nucleus/shapes.py` | Add constants |
| 3.6 | `microscopy/artifacts.py` | Fix shift precision |
