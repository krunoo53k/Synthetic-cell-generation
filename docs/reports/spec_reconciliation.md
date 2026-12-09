# Spec Reconciliation Report

**Generated:** 2026-07-31
**Task:** Reconcile contradictions between `SPEC.md`, `IMPLEMENTATION_GUIDE.md`, and the current codebase.
**Source of truth:** Current tested code behaviour, unless clearly wrong.

---

## Summary

| # | Contradiction | Documents Involved | Code Status | Resolution |
|---|---|---|---|---|
| C1 | Basophil granule size range | SPEC §5.1 vs `granules/placement.py` | Code is source of truth | Update SPEC |
| C2 | Spherical aberration formula | SPEC §8.4 vs `microscopy/artifacts.py` | Code is source of truth | Update SPEC |
| C3 | Granule placement API signature | IMPLEMENTATION_GUIDE vs `granules/placement.py` | Code is source of truth | Update GUIDE |
| C4 | Ground-glass frequency units | SPEC §4.2 vs `cytoplasm/texture.py` | Code is source of truth | Update SPEC |
| C5 | DoF per-pixel sigma implementation | IMPLEMENTATION_GUIDE vs `microscopy/depth_of_field.py` | Code is source of truth | Update GUIDE |
| C6 | Band neutrophil chromatin missing from SPEC | SPEC §3.3 vs `config.py` | Code is source of truth | Update SPEC |
| C7 | Granule placement pseudocode uses ChromatinType | IMPLEMENTATION_GUIDE vs `nucleus/chromatin.py` | Code is source of truth | Update GUIDE |
| C8 | Dead code: `GRANULE_RADIUS_UM` in config.py | `config.py` vs `granules/placement.py` | Code bug (not doc) | Document as follow-up issue |
| C9 | Blood smear single-cell generation canvas size | SPEC §8.1 vs `composition/blood_smear.py` | Implementation detail | Add note in GUIDE |
| C10 | Shadow offset integer rounding | SPEC §5.3 vs `granules/render.py` | Reasonable implementation | Minor — update SPEC |
| C11 | Blood smear canvas size note | IMPLEMENTATION_GUIDE vs `composition/blood_smear.py` | GUIDE had wrong size | Update GUIDE note |

---

## Detailed Findings

### C1 — Basophil granule size

**SPEC §5.1** states: `Basophil | 0.5–1.5 | 20–50 | Coarse, clumped | (20, 25, 80) | Low (matte) | Variable size (30–50% CV); placed over nucleus region`

**`granules/placement.py:99-100`**:
```python
GranuleType.BASOPHIL: 1.5,  # 0.75-2.25 um (50% CV) — coarse granules per SPEC §5.1
```

The code uses a base radius of 1.5 um with 50% CV, producing actual radii in the range 0.75–2.25 um. The SPEC range of 0.5–1.5 um is interpreted as radius, but the code's base value (1.5) already equals the upper end of the spec range, and the CV extends it further to 2.25 um.

**Recommendation:** Update SPEC §5.1 to clarify that sizes are radii and adjust the basophil range to match the implementation: `0.75–2.25 um radius (1.5–4.5 um diameter)`.

**Follow-up issue:** Code comment says "per SPEC §5.1" but the spec doesn't match. This should be fixed in both spec and code comment.

**Update (2026-12-09, basophil granule overhaul):** The baseline comparison
(`baseline-vs-dataset.md`, class verdict "Broken") found the um-based budget
rendered 9–27 px hard-edged semi-transparent discs at presentation scale —
~10× larger than real basophil granules (calibrated median equivalent radius
≈2.4 px at 360 px presentation scale, n=376 granules over 8 real images).
The implementation now supersedes the literal SPEC §5.1 basophil row:

- Radii are sampled directly in pixel space: `BASOPHIL_GRANULE_RADIUS_PX_MIN/MAX`
  = 1.2/3.5 px (`config.py`), replacing the 1.5 µm base + 50% CV budget.
- Count raised to 500–900 (from the literal 20–50) so the fine granules form
  a continuous punctate curtain.
- Rendering uses a soft punctate veil (`_render_soft_veil`, `granules/render.py`)
  with saturating opacity and per-granule jitter instead of hard-edged discs;
  veil opacity over the nucleus is attenuated by
  `BASOPHIL_GRANULE_NUCLEUS_ATTENUATION` = 0.65 so the nucleus stays faintly
  discernible (reconciles SPEC §5.4 "nucleus may be entirely invisible" with
  real basophils, where the nucleus remains visible beneath the granules).

The legacy `_GRANULE_RADIUS_UM`/`_GRANULE_SIZE_CV` basophil entries are kept
for table completeness but are unused. SPEC §5.1 should be updated accordingly
(open item, code is source of truth in the meantime).

---

### C2 — Spherical aberration formula

**SPEC §8.4** states:
```
Spherical aberration | Increase Gaussian σ toward image edges: σ_edge = σ_centre × (1 + d_from_centre × 0.02)
```

This describes a **linear** relationship between σ and distance from centre.

**`microscopy/artifacts.py:151`**:
```python
sigma_map = centre_sigma + (edge_sigma - centre_sigma) * normalised_dist**2
```

The code uses a **quadratic** relationship with normalised distance (0–1 range). The SPEC formula uses raw distance in pixels and a fixed factor of 0.02.

**Recommendation:** Update SPEC §8.4 to describe the actual implementation: `σ(r) = σ_centre + (σ_edge − σ_centre) × (r/R)²`, where r is normalised distance from centre and R is the image corner distance.

---

### C3 — Granule placement API signature

**IMPLEMENTATION_GUIDE Phase 3 Step 2** pseudocode:
```python
def place_granules(
    cytoplasm_mask, nucleus_mask, nucleus_centre_px, count, strategy, rng
) -> list[GranulePosition]:
```

**`granules/placement.py:142-149`**:
```python
def place_granules(
    cytoplasm_mask: npt.NDArray[np.bool_],
    nucleus_mask: npt.NDArray[np.bool_],
    wbc_type: WBCType,
    render_scale: RenderScale,
    rng: np.random.Generator,
    nucleus_centre_px: tuple[float, float] | None = None,
) -> list[GranulePosition]:
```

The implementation determines count and strategy internally from `wbc_type`, rather than accepting them as explicit parameters. This is a cleaner public API since callers don't need to know granule counts per type.

**Recommendation:** Update IMPLEMENTATION_GUIDE pseudocode to match the actual API.

---

### C4 — Ground-glass texture frequency units

**SPEC §4.2** states:
> Spatial frequency: 0.1–0.3 um per noise unit (very fine)

**`cytoplasm/texture.py:23-25`**:
```python
_GROUND_GLASS_PARAMS: Final[dict[WBCType, float]] = {
    WBCType.MONOCYTE: 0.25,  # 25% of image width = moderate frequency
}
```

The spec uses "um per noise unit" which is not a standard or implementable unit. The code uses "periods per image dimension" (0.25 means 0.25 cycles across the image width), which is the standard way to specify Perlin noise frequency.

**Recommendation:** Update SPEC §4.2 to describe the implementation accurately:
> Spatial frequency: ~0.25 periods per image dimension (moderate frequency, fine-grained appearance)

---

### C5 — DoF per-pixel sigma implementation

**IMPLEMENTATION_GUIDE Phase 5 Step 1** pseudocode:
```python
sigma_map = np.full(...)
sigma_map[cytoplasm_mask] = sigma_cytoplasm
sigma_map[nucleus_mask] = sigma_nucleus
result[:, :, ch] = gaussian_filter(image[:, :, ch].astype(np.float64), sigma=sigma_map)
```

This pseudocode suggests passing a per-pixel sigma array to `scipy.ndimage.gaussian_filter`. **This is not supported** — `gaussian_filter` accepts only a scalar sigma or a tuple of scalars, not a per-pixel sigma map.

**`microscopy/depth_of_field.py`** uses a blend workaround:
- Compute sigma for each region
- Apply the maximum blur (periphery sigma) to the whole image
- Blend back toward the original based on per-region sigma ratios

**Recommendation:** Update IMPLEMENTATION_GUIDE to note the scipy limitation and describe the blend workaround.

---

### C6 — Band neutrophil chromatin missing from SPEC §3.3

**SPEC §3.3** lists exactly 4 chromatin types:
- `condensed_blocky` (neutrophil, eosinophil)
- `lacy_reticular` (monocyte)
- `dense_compact` (lymphocyte)
- `condensed` (basophil)

**`config.py:305-318`** defines full `ChromatinParams` for `WBCType.BAND_NEUTROPHIL`:
```python
WBCType.BAND_NEUTROPHIL: ChromatinParams(
    scale1=0.5, octaves1=4,
    scale2=1.2, octaves2=3,
    scale3=3.0, octaves3=1,
    weight1=0.4, weight2=0.4, weight3=0.2,
    threshold=0.45,
    color_dark=(74, 32, 96),
    color_light=(90, 50, 110),
)
```

Band neutrophils use a lacy pattern (similar to monocyte but denser) with slightly different parameters. This is a real gap in the spec.

**Recommendation:** Add a row for band neutrophil chromatin to the SPEC §3.3 table.

---

### C7 — Chromatin texture function signature

**IMPLEMENTATION_GUIDE Phase 2 Step 3** pseudocode:
```python
def generate_chromatin_texture(
    mask: npt.NDArray[np.bool_],
    chromatin_type: ChromatinType,
    rng: np.random.Generator,
) -> npt.NDArray[np.uint8]:
```

**`nucleus/chromatin.py:15-19`**:
```python
def generate_chromatin_texture(
    nucleus_mask: BoolArray,
    wbc_type: WBCType,
    rng: np.random.Generator,
) -> UInt8Array:
```

The implementation takes `WBCType` and looks up params internally, rather than accepting a separate `ChromatinType` enum. There is no `ChromatinType` enum in the codebase — chromatin type is implicit in the WBC type.

**Recommendation:** Update IMPLEMENTATION_GUIDE pseudocode to match the actual API.

---

### C8 — Dead code: `GRANULE_RADIUS_UM` in config.py

**`config.py:326-331`**:
```python
GRANULE_RADIUS_UM: Final[dict[WBCType, float]] = {
    WBCType.NEUTROPHIL: 0.2,
    WBCType.EOSINOPHIL: 0.4,
    WBCType.BASOPHIL: 0.3,
    WBCType.BAND_NEUTROPHIL: 0.2,
}
```

This constant is **never referenced** anywhere in the codebase. The actual granule radii are defined in `granules/placement.py:_GRANULE_RADIUS_UM` (a module-private dict keyed by `GranuleType`).

**Recommendation:** This is a code bug, not a documentation contradiction. The dead constant should be removed. Document as a follow-up issue.

---

### C9 — Blood smear single-cell generation canvas size

**SPEC §8.1** states:
> Target image size (single cell) 512 × 512 px

**`composition/blood_smear.py:104`**:
```python
cell_img = single_cell.generate_single_cell(WBCType.MONOCYTE, rng=rng)
# ... then resized to biological diameter
```

The blood smear composer generates individual cells at the default single-cell size (512×512) but then resizes them to match the biological diameter in pixels. This is a performance optimization — cells are generated at full resolution and then scaled. There is no actual contradiction; the spec's 512×512 is the target canvas size, and the implementation achieves this after resizing.

**Recommendation:** Add a clarifying note in IMPLEMENTATION_GUIDE Phase 6 Step 2 about the resize step.

---

### C10 — Shadow offset integer rounding

**SPEC §5.3** states:
> Shadow: slightly darker area offset 0.5 px to lower-right, opacity 0.2

**`granules/render.py:268-269`**:
```python
shadow_offset_x = 1  # 0.5 px rounded to 1 px for integer coordinates
shadow_offset_y = 1
```

The spec says 0.5 px but the implementation rounds to 1 px because pixel coordinates are integers. This is a reasonable implementation choice — sub-pixel offsets would require interpolation which adds complexity for negligible visual difference.

**Recommendation:** Minor. Update SPEC §5.3 to note: "offset ~0.5–1 px (rounded to nearest integer pixel)".

---

### IMPLEMENTATION_GUIDE.md edits (continued)
5. Phase 6 Step 2: Update blood smear note from 512×512 to 256×256 offscreen canvas

---

## Edit Actions Required

### SPEC.md edits
1. §2: Add `BAND_NEUTROPHIL` perturbation entry (same as neutrophil)
2. §3.1: Add `BAND_NEUTROPHIL` row to nuclear shape table
3. §3.3: Add `condensed_lacy` row for band neutrophil chromatin
4. §4.2: Update ground-glass frequency description to match code
5. §5.1: Update basophil granule size to match code (0.75–2.25 um radius)
6. §5.3: Note integer rounding for shadow offset
7. §8.4: Update spherical aberration formula to quadratic model

### IMPLEMENTATION_GUIDE.md edits
1. Phase 2 Step 3: Update `generate_chromatin_texture` signature to use `WBCType`
2. Phase 3 Step 2: Update `place_granules` signature to use `wbc_type` and `render_scale`
3. Phase 5 Step 1: Update DoF pseudocode to note scipy limitation and describe blend workaround
4. Phase 6 Step 2: Add note about cell resize in blood smear composition

---

## Follow-up Issues (Code Changes Required)

1. **Remove dead `GRANULE_RADIUS_UM` constant** from `config.py` — it is never used. The authoritative granule radii are in `granules/placement.py:_GRANULE_RADIUS_UM`.

2. **Update code comment** in `granules/placement.py:100` — current comment says "per SPEC §5.1" but the spec range (0.5–1.5) doesn't match the implementation (0.75–2.25). After this reconciliation, the comment will be accurate.
