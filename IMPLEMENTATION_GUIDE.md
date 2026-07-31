# IMPLEMENTATION_GUIDE.md — WBC Image Generator: Build Plan

This document describes **how** to build the generator phase by phase. It
contains the phased development plan, algorithm pseudocode, common pitfalls,
and the parameter tuning workflow.

For **what** the output must look like (parameters, colours, quality criteria),
see `SPEC.md`. For **process and tooling** rules, see `AGENTS.md`.

### Pseudocode conventions

All pseudocode in this document is illustrative. When translating to real code:

- Every stochastic function must accept `rng: np.random.Generator` and use
  it exclusively — never call `np.random.*` or `random.*` at module level.
  See `AGENTS.md §3.7`.
- All magic numbers must become named constants in `config.py` or the
  relevant module. See `AGENTS.md §3.6`.
- Module paths follow the structure in `AGENTS.md §2` — not the flat layout
  shown in older drafts.
- All code must pass Pyright strict and Ruff before committing.

---

## Phase 1 — Foundation

**Goal:** Basic cell shapes and correct base colours. Not realistic yet, but
the scaffolding is in place.

**Deliverable:** Round cells with round nuclei rendered in Wright-Giemsa
colours, saved as PNG.

### Step 1 — Project scaffolding

Create the directory layout from `AGENTS.md §2`. Install dependencies with
`uv sync --extra dev`. Run `pre-commit install`. Verify the Pyright and Ruff
hooks fire on a trivial `.py` file.

### Step 2 — Parametric shape generation (`shapes/parametric.py`)

Implement polar-coordinate boundary generation.

```python
# Illustrative — all constants must be named, rng must be passed explicitly
def generate_cell_boundary(
    wbc_type: WBCType,
    radius_px: float,
    rng: np.random.Generator,
    n_points: int = 360,
) -> npt.NDArray[np.float64]:
    """Return (n_points, 2) array of (x, y) boundary coordinates."""
    theta = np.linspace(0, 2 * np.pi, n_points, endpoint=False)
    perturbation = _compute_perturbation(wbc_type, theta, rng)
    r = radius_px * (1.0 + perturbation)
    x = r * np.cos(theta)
    y = r * np.sin(theta)
    return np.column_stack([x, y])
```

Perturbation coefficients live in `SPEC.md §2`. Implement one cell type
(neutrophil) first; add the others in subsequent commits.

### Step 3 — Basic cell rendering (`composition/single_cell.py`)

Draw the boundary polygon onto a canvas, flood-fill with the cytoplasm base
colour from `SPEC.md §4.1`. No nucleus or granules yet.

### Step 4 — Nucleus rendering (`nucleus/shapes.py`)

Implement a simple ellipse nucleus, positioned at the cell centre. Apply the
correct nucleus colour from `SPEC.md §7.2`. The full nuclear morphology (lobes,
chromatin) comes in Phase 2.

### Step 5 — Wright-Giemsa colour palette (`color/palette.py`)

Define all RGB constants from `SPEC.md §7` as typed `Final` constants. No
inline literals anywhere else.

```python
# color/palette.py
from typing import Final
from cell_gen.types import RGB

NEUTROPHIL_CYTOPLASM: Final[RGB] = (245, 208, 160)
NEUTROPHIL_NUCLEUS: Final[RGB] = (74, 32, 96)
# ... all values from SPEC §7.2
```

---

## Phase 2 — Nuclear Morphology

**Goal:** Realistic nuclear shapes and chromatin textures for all WBC types.

**Deliverable:** All five WBC types rendered with correct nuclear shape and
chromatin pattern. Side-by-side comparison with reference images passes the
nuclear checklist items in `SPEC.md §10`.

### Step 1 — Multi-lobed neutrophil nucleus (`nucleus/shapes.py`)

```python
def generate_segmented_nucleus(
    lobe_count: int,
    lobe_radius_px: float,
    canvas_shape: tuple[int, int],
    rng: np.random.Generator,
) -> npt.NDArray[np.bool_]:
    """Return boolean mask of segmented neutrophil nucleus.

    Lobes are arranged in an arc. Each lobe is an ellipse with slight
    random rotation. Lobes are connected by thin bridge regions.
    """
    mask = np.zeros(canvas_shape, dtype=bool)
    centres = _arrange_lobe_centres(lobe_count, lobe_radius_px, rng)
    for cx, cy, angle in centres:
        _draw_ellipse_into_mask(mask, cx, cy, lobe_radius_px, angle)
    mask = _bridge_lobes(mask, centres, filament_width_px=_FILAMENT_WIDTH_PX)
    return mask
```

Keep `_bridge_lobes` as a separate private function — this is where the logic
is concentrated and where bugs will appear.

### Step 2 — Monocyte nucleus (`nucleus/shapes.py`)

Use noise-deformed ellipse. Perturbation equation from `SPEC.md §3.1`.
Add deep indentation folds as a post-processing morphological erosion step
applied directionally.

### Step 3 — Chromatin texture (`nucleus/chromatin.py`)

Implement the layered fractal noise approach. Parameters from `SPEC.md §3.3`.

```python
def generate_chromatin_texture(
    mask: npt.NDArray[np.bool_],
    wbc_type: WBCType,
    rng: np.random.Generator,
) -> npt.NDArray[np.uint8]:
    """Return an (H, W, 4) uint8 RGBA image of chromatin texture.

    Pixels outside the nucleus mask have alpha=0; inside the nucleus,
    alpha=255. RGB values are either the dark or light chromatin colour.
    Chromatin parameters are looked up from config.py based on wbc_type.
    """
    params = CHROMATIN_PARAMS[wbc_type]  # typed dataclass from config.py
    h, w = mask.shape

    noise1 = _fractal_noise(w, h, params.scale1, params.octaves1, rng)
    noise2 = _fractal_noise(w, h, params.scale2, params.octaves2, rng)
    noise3 = _fractal_noise(w, h, params.scale3, params.octaves3, rng)

    combined = params.weight1 * noise1 + params.weight2 * noise2 + params.weight3 * noise3
    # Normalise to [0, 1]
    combined = (combined - combined.min()) / (combined.max() - combined.min())

    result = np.zeros((h, w, 4), dtype=np.uint8)
    dark = np.array(params.color_dark, dtype=np.uint8)
    light = np.array(params.color_light, dtype=np.uint8)
    mask_dark = combined > params.threshold
    for ch in range(3):
        result[:, :, ch] = np.where(mask_dark, dark[ch], light[ch])
    result[:, 3] = 255  # fully opaque inside nucleus
    result[~mask, 3] = 0  # alpha=0 outside nucleus

    return result
```

Note: avoid nested `for y in range(h): for x in range(w):` loops —
use NumPy boolean indexing as shown above. The loop version is ~100× slower
on a 512×512 canvas.

### Step 4 — Band neutrophil nucleus (`nucleus/shapes.py`)

Parametric Bézier curve with constant perpendicular width using
`skimage.draw.polygon` from the offset curves.

### Step 5 — Nuclear membrane (`nucleus/membrane.py`)

Draw the membrane as the boundary of the nucleus mask, dilated by 1 px and
coloured slightly darker than the chromatin edge colour. Apply slight noise
to the membrane outline to avoid a perfectly sharp computer-graphics edge.

---

## Phase 3 — Cytoplasm and Granules

**Goal:** Correct cytoplasm colour, texture, and granule rendering for all
WBC types.

**Deliverable:** All cell types pass the cytoplasm and granule checklist
items in `SPEC.md §10`.

### Step 1 — Cytoplasm fill and texture (`cytoplasm/fill.py`, `cytoplasm/texture.py`)

1. Create the cytoplasm mask: `cytoplasm_mask = cell_mask & ~nucleus_mask`
2. Fill with base colour from `SPEC.md §4.1`
3. Apply radial gradient (subtle — ±5–8% brightness from nucleus outward)
4. For monocytes, apply ground-glass texture per `SPEC.md §4.2`

### Step 2 — Granule placement (`granules/placement.py`)

```python
def place_granules(
    cytoplasm_mask: npt.NDArray[np.bool_],
    nucleus_mask: npt.NDArray[np.bool_],
    wbc_type: WBCType,
    render_scale: RenderScale,
    rng: np.random.Generator,
    nucleus_centre_px: tuple[float, float] | None = None,
) -> list[GranulePosition]:
    """Return granule positions within the cytoplasm.

    Args:
        cytoplasm_mask: Boolean mask of the cytoplasm region.
        nucleus_mask: Boolean mask of the nucleus region.
        wbc_type: Type of white blood cell (determines granule count,
            type, and placement strategy internally).
        render_scale: Render scale for pixel-to-micron conversions.
        rng: Seeded RNG for reproducibility.
        nucleus_centre_px: (x, y) centre of the nucleus in pixel coords.
            Required for sparse and peripheral placement strategies.
            Defaults to image centre if None.

    Returns:
        List of GranulePosition with pixel coordinates and per-granule radius.
    """
    # Count and strategy are determined from wbc_type via internal mappings
    # in placement.py (_GRANULE_COUNT_RANGES and _PLACEMENT_STRATEGIES).
    # See placement.py for the full implementation.
```

Each `_place_*` helper is a separate private function ≤ 30 lines.

### Step 3 — Granule rendering (`granules/render.py`)

Render each `GranulePosition` as a filled circle with optional shadow and
highlight per `SPEC.md §5.3`. Neutrophil secondary granules are rendered as
a noise texture overlay — not individual circles.

### Step 4 — Basophil nucleus obscuration

Place basophil granules using `PlacementStrategy.OVER_NUCLEUS`. Composite
granules on top of the nucleus layer so the nucleus disappears beneath them.
Verify: nucleus should be invisible at normal granule counts (`SPEC.md §5.4`).

### Step 5 — Lymphocyte features

Small lymphocyte: cytoplasm rim width ≈ 2–4 px; pale blue (`SPEC.md §4.1`).
LGL: add 5–15 azurophilic granules with `PlacementStrategy.SCATTERED`, skewed
toward the cell periphery.

---

## Phase 4 — Monocyte Vacuoles

**Goal:** Monocytes have clear, sharp-edged vacuoles that appear transparent.

**Deliverable:** Generated monocytes pass all vacuole checklist items in
`SPEC.md §10`.

### Step 1 — Vacuole generation (`vacuoles/render.py`)

```python
def generate_vacuoles(
    cytoplasm_mask: npt.NDArray[np.bool_],
    nucleus_mask: npt.NDArray[np.bool_],
    background_colour: RGB,
    rng: np.random.Generator,
) -> list[Vacuole]:
    """Generate vacuole specs. Caller composites them after granule layer."""
    count = int(rng.integers(_VACUOLE_COUNT_MIN, _VACUOLE_COUNT_MAX + 1))
    vacuoles: list[Vacuole] = []
    for _ in range(count):
        position = _sample_vacuole_position(cytoplasm_mask, nucleus_mask, rng)
        radius = rng.uniform(_VACUOLE_RADIUS_MIN_PX, _VACUOLE_RADIUS_MAX_PX)
        aspect = rng.uniform(0.8, 1.2)
        vacuoles.append(Vacuole(position=position, radius_px=radius, aspect=aspect))
    return vacuoles
```

### Step 2 — Vacuole rendering

Fill vacuoles with `background_colour` (clear appearance). Draw a 0.5 px
outline in a colour slightly darker than the cytoplasm. Composite vacuoles
**after** granules so they appear to clear away granule colour (`SPEC.md §6`).

---

## Phase 5 — Microscopy Simulation

**Goal:** Images look like they were photographed through a real brightfield
microscope at 1000×.

**Deliverable:** All microscopy checklist items in `SPEC.md §10` pass.

### Step 1 — Depth of field (`microscopy/depth_of_field.py`)

```python
def apply_depth_of_field(
    image: npt.NDArray[np.uint8],
    nucleus_mask: npt.NDArray[np.bool_],
    cytoplasm_mask: npt.NDArray[np.bool_],
    sigma_nucleus: float,
    sigma_cytoplasm: float,
    sigma_periphery: float,
) -> npt.NDArray[np.uint8]:
    """Apply spatially-varying Gaussian blur to simulate shallow depth of field.

    Blur sigma values come from SPEC §8.2. The nucleus is the focus plane.
    The image is RGBA — blur is applied only to RGB channels; alpha is
    preserved unchanged.

    Note: scipy.ndimage.gaussian_filter does not accept a per-pixel sigma map.
    The implementation uses a blend approach: apply the maximum (periphery)
    blur to the whole image, then blend back toward the original based on
    per-region sigma ratios.
    """
    # Blend-based workaround for per-pixel sigma (scipy limitation)
    # 1. Apply max blur (periphery sigma) to the entire image
    # 2. Compute blend factor per region:
    #    - nucleus: blend = 0 (keep original, most in focus)
    #    - cytoplasm: blend = sigma_cytoplasm / sigma_periphery
    #    - periphery/background: blend = 1 (fully blurred)
    # 3. result = (1 - blend) * original + blend * blurred
```

### Step 2 — Illumination (`microscopy/illumination.py`)

Apply vignetting, directional bias, and centre-to-edge gradient per
`SPEC.md §8.3`. Implement as a float32 multiplier map applied to the image
before converting back to uint8. Clamp output to [0, 255].

### Step 3 — Optical artefacts (`microscopy/artifacts.py`)

Implement chromatic aberration, spherical aberration, and dust/scratches
as described in `SPEC.md §8.4`. Each is a separate private function; the
public `apply_artifacts` function composes them in order.

### Step 4 — Resolution limit

After compositing all layers and before saving, apply a final mild Gaussian
blur (σ = 0.4 px) to simulate the optical resolution limit at 0.25 um/pixel.
Features smaller than 0.2 um should not be sharply resolved (`SPEC.md §8.1`).

### Step 5 — Stain variation

Apply Gaussian colour noise (σ = 5–10 per channel) and the low-frequency
stain gradient per `SPEC.md §7.4`. Add stain precipitate specks last.

---

## Phase 6 — Multi-Cell Blood Smear Composition

**Goal:** Compose a realistic blood smear image with multiple WBCs and RBCs.

**Deliverable:** Multi-cell images that pass visual inspection as plausible
blood smear photographs.

### Step 1 — RBC generation

RBCs are simpler than WBCs: round shape, salmon-pink fill with a circular
central pallor region (~35% of cell diameter), and slight edge darkening.
Implement in `shapes/parametric.py` and `composition/blood_smear.py`.

### Step 2 — Cell placement (`composition/blood_smear.py`)

```python
def compose_blood_smear(
    canvas_shape: tuple[int, int],
    rbc_count: int,
    wbc_specs: list[WBCSpec],
    rng: np.random.Generator,
) -> npt.NDArray[np.uint8]:
    """Compose a full blood smear image.

    Places RBCs first (background), then WBCs on top. Uses alpha-over
    compositing (Porter-Duff "over" operator) for proper blending of
    overlapping cells. All images are RGBA — the canvas starts with
    opaque background, and each cell is composited with its alpha channel.
    """
```

Use rejection sampling: generate a candidate position, check overlap with
existing cells using the alpha channel, accept if overlap < 20% of cell area.

Note: Each WBC is generated on a 256×256 offscreen canvas via
`generate_single_cell`, using an effective presentation scale for that
canvas, then resized to match its biological diameter in pixels before
being composited. This ensures correct physical dimensions regardless of
the final smear canvas size.

### Step 3 — Global effects

Apply the global illumination gradient and stain variation after compositing
all cells. These are different from the per-cell effects in Phase 5: they
model macro-level variation across the slide.

### Step 4 — Cell density control

Expose `wbc_count` and `rbc_count` as top-level parameters in `config.py`.
The blood smear composer must accept these rather than hard-coding values.

---

## Phase 7 — Validation and Tuning

**Goal:** Quantitatively validate generated output against reference images
and tune parameters until the quality checklist in `SPEC.md §10` passes.

### Step 1 — Reference image collection

Download real WBC images from publicly available datasets (Raabin-WBC,
CellaVision demo images). Organise into `data/real_images/<wbc_type>/`.
Aim for ≥ 20 images per cell type.

### Step 2 — Feature measurement

For both real and generated images, measure:

- Cell diameter (px → um)
- Nuclear diameter and shape (circularity, lobe count)
- Mean cytoplasm RGB in a central ring region
- Mean granule RGB and approximate count
- Chromatin texture entropy (use `skimage.measure.shannon_entropy`)

Use ImageJ/Fiji for real images; implement equivalent measurements in
`scripts/measure_features.py` for generated images.

### Step 3 — Parameter tuning workflow

1. Generate 20 cells of one type with current parameters.
2. Compute feature measurements for both real and generated sets.
3. Identify the feature with the largest relative error.
4. Adjust **one parameter** in `config/parameters.yaml`.
5. Regenerate. Remeasure. Compare.
6. Repeat until all features are within 10–15% of real measurements.
7. Move to the next cell type. Start with neutrophil — it is the most common
   and its distinguishing features (lobes, chromatin) set the baseline for
   the other granulocytes.

> **Important:** Tune one cell type at a time and one parameter at a time.
> Adjusting multiple parameters simultaneously makes it impossible to know
> which change caused which effect.

### Step 4 — Quality assessment

Run the full quality checklist from `SPEC.md §10` for each cell type.
Document results in `data/quality_assessment.md`. Record which features
are passing, which need further tuning, and which are deferred.

---

## Common Pitfalls

### 1 — Chromatin looks like noise, not chromatin

**Symptom:** The nucleus interior looks uniformly textured with no
structure. Chromatin clumps and parachromatin spaces are not distinguishable.

**Fix:** Ensure the threshold in `SPEC.md §3.3` is applied correctly. The
combined noise must be normalised to [0, 1] before thresholding. Use at
least three spatial scales — single-scale noise cannot produce the blocky
or lacy character of real chromatin.

### 2 — Granules too uniform

**Symptom:** All granules are exactly the same size and are distributed
in a perfectly regular grid.

**Fix:** Apply per-granule size jitter (coefficient of variation from
`SPEC.md §5.1`) using the `rng` parameter. Add position jitter on top of
the placement algorithm output.

### 3 — Colours too saturated

**Symptom:** Generated cells look like cartoon illustrations; colours are
vivid primaries rather than the muted, slightly faded tones of a real stain.

**Fix:** Real Wright-Giemsa colours are never pure primaries. Verify the
RGB values match `SPEC.md §7.2` exactly. Apply colour noise per `SPEC.md §7.4`
after base colour assignment. Check that image values are `uint8` and not
accidentally boosted during float conversion.

### 4 — Cells look too perfect

**Symptom:** All cells are identical spheres with no variation. The image
looks like a diagram, not a photograph.

**Fix:** Apply the 8% size CV from `SPEC.md §1`. Add noise to cell boundary
shapes per `SPEC.md §2`. Apply random rotation per `SPEC.md §9`. Vary the
nucleus position slightly off-centre.

### 5 — Depth of field wrong

**Symptom:** The image is uniformly sharp (everything in focus) or uniformly
blurred (nothing in focus).

**Fix:** Verify the sigma map is constructed correctly from three distinct
regions: nucleus, cytoplasm, and periphery. The nucleus region must use the
smallest sigma. Confirm `nucleus_mask` is non-empty before building the map.

### 6 — Basophil nucleus too visible

**Symptom:** The basophil nucleus is clearly visible through the granules,
which is biologically incorrect.

**Fix:** Granules must be composited on top of the nucleus layer. Verify
z-order in `composition/single_cell.py`. Increase granule count toward the
upper end of the range in `SPEC.md §5.1` if needed.

### 7 — Images look too clean (CGI appearance)

**Symptom:** The output looks computer-generated — no stain artefacts,
perfectly even illumination, no dust.

**Fix:** Ensure Phase 5 Steps 3 and 5 are both applied. Add stain precipitate
specks per `SPEC.md §7.4`. Apply vignetting per `SPEC.md §8.3`. The goal is
for a naive viewer to mistake the image for a real photograph.
