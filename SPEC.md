# SPEC.md — WBC Image Generator: Biological & Visual Requirements

This document defines **what** the generator must produce. It is the authoritative
reference for all parameter values, color constants, and quality criteria. When
there is any conflict between this file and pseudocode elsewhere, this file wins.

For **how** to build the generator, see `IMPLEMENTATION_GUIDE.md`.
For **process and tooling** rules, see `AGENTS.md`.

All numeric values marked `(um)` are in micrometers. The rendering resolution
is **0.25 um/pixel** (1000× brightfield equivalent), so 1 um = 4 pixels.

---

## §1. Cell Size

Biological size variation is modelled as a normal distribution. Apply an 8%
coefficient of variation (CV) to every individual cell generated.

| Cell type | Mean diameter (um) | Std dev (um) |
|---|---|---|
| Neutrophil | 12.5 | 1.0 |
| Eosinophil | 14.0 | 1.2 |
| Basophil | 12.0 | 0.8 |
| Monocyte | 16.0 | 1.5 |
| Lymphocyte (small) | 8.0 | 0.6 |
| Lymphocyte (large) | 12.0 | 1.0 |

Cell radius in pixels: `radius_px = (diameter_um / 2) / 0.25`

---

## §2. Cell Shape

Shape is defined in polar coordinates: `r(θ) = R · (1 + perturbation(θ))`

| Cell type | Perturbation function | Notes |
|---|---|---|
| Neutrophil | `0.05·sin(3θ) + 0.03·cos(5θ) + noise(amp=0.03)` | Slight undulations; small pseudopodial bumps |
| Eosinophil | `0.02·sin(2θ) + noise(amp=0.01)` | Very smooth, regular |
| Basophil | `0.04·sin(3θ) + noise(amp=0.03)` | Slightly irregular; granules obscure membrane |
| Monocyte | `0.15·sin(4θ) + 0.10·sin(7θ) + 0.08·cos(5θ) + noise(amp=0.08)` | Amoeboid; add 2–4 pseudopodia (length 2–8 um, base width 1–3 um, tapering) |
| Lymphocyte | `0.03·sin(2θ) + noise(amp=0.02)` | Smooth; reactive forms add skirt-like irregularity |
| Band neutrophil | `0.05·sin(3θ) + 0.03·cos(5θ) + noise(amp=0.03)` | Same perturbation as segmented neutrophil; continuous band shape overrides lobe structure |

Noise: Perlin/simplex noise, 3–6 octaves, persistence 0.3–0.7.

---

## §3. Nucleus

### §3.1 Nuclear Shape by Cell Type

| Cell type | Shape | Key parameters |
|---|---|---|
| Neutrophil (segmented) | 3–4 ellipsoidal lobes connected by thin filaments | Lobe size 3–6 um each; filament width 0.2–0.5 um (1–2 px); lobes arranged in arc |
| Neutrophil (band) | Continuous curved band, horseshoe or C-shape | Uniform thickness 2–4 um; rendered as parametric Bézier curve with constant width |
| Eosinophil | Bilobed ("spectacle" shape) | 2 lobes, 3–5 um each, connected by thin bridge |
| Basophil | Bilobed or irregular; often obscured | Explicit nucleus rendering optional — granules may cover it entirely |
| Monocyte | Folded, convoluted — kidney-bean, horseshoe, or brain-like | Noise-deformed ellipse: `r_nuc(θ) = R_nuc·(1 + 0.20·sin(3θ) + 0.15·sin(5θ) + 0.10·sin(7θ) + noise)` |
| Lymphocyte | Round to slightly oval | `r_nuc(θ) = R_nuc·(1 + 0.05·sin(2θ))` |
| Band neutrophil | Continuous curved band, horseshoe or C-shape | Same parameters as segmented neutrophil band form; chromatin uses `condensed_lacy` pattern |

Nuclear membrane: width 0.1–0.2 um (0.5–1 px), colour slightly darker than
the chromatin edge, slight irregularity (not perfectly smooth).

### §3.2 Nucleus-to-Cytoplasm (N:C) Ratio

| Cell type | Approximate N:C ratio |
|---|---|
| Neutrophil | 1:3 |
| Eosinophil | 1:3 |
| Basophil | 1:2 |
| Monocyte | 1:2 |
| Lymphocyte (small) | 4:1 (scant cytoplasm rim) |
| Lymphocyte (large) | 2:1 |

### §3.3 Chromatin Texture Parameters

Chromatin is rendered using **layered fractal noise** at three spatial scales,
combined and thresholded to produce a two-tone dark/light map.

Combined signal: `C = w₁·noise(scale₁, oct₁) + w₂·noise(scale₂, oct₂) + w₃·noise(scale₃, oct₃)`

Normalise C to [0, 1] then apply threshold: pixels above threshold → dark colour,
pixels below → light colour.

| Chromatin type | scale₁/oct₁ | scale₂/oct₂ | scale₃/oct₃ | weights (w₁/w₂/w₃) | threshold | Dark colour (RGB) | Light colour (RGB) |
|---|---|---|---|---|---|---|---|
| `condensed_blocky` (neutrophil, eosinophil) | 0.3 / 6 | 0.8 / 4 | 2.0 / 2 | 0.3 / 0.5 / 0.2 | 0.65 | (74, 32, 96) | (140, 100, 168) |
| `lacy_reticular` (monocyte) | 0.5 / 5 | 1.2 / 4 | 3.0 / 2 | 0.3 / 0.5 / 0.2 | 0.45 | (96, 48, 128) | (160, 132, 186) |
| `dense_compact` (lymphocyte) | 0.8 / 4 | 2.0 / 3 | 5.0 / 1 | 0.2 / 0.4 / 0.4 | 0.75 | (62, 26, 88) | (110, 72, 140) |
| `condensed` (basophil) | 0.3 / 6 | 0.8 / 4 | 2.0 / 2 | 0.3 / 0.5 / 0.2 | 0.60 | (74, 32, 96) | (160, 128, 176) |
| `condensed_lacy` (band neutrophil) | 0.5 / 4 | 1.2 / 3 | 3.0 / 1 | 0.4 / 0.4 / 0.2 | 0.45 | (74, 32, 96) | (90, 50, 110) |

> **Calibration note (baseline finding X1):** the light parachromatin tones for
> neutrophil/eosinophil/monocyte and the whole `dense_compact` pair are
> calibrated against the real blood-cell dataset — see
> `docs/reports/baseline-stain-saturation-x1.md`. Real nuclei read as dense,
> saturated purple (B > R > G), so the light tones are shifted to a more
> saturated purple and the lymphocyte dark tone is lifted from near-black
> (48, 16, 64) to (62, 26, 88). Thresholds (chromatin structure) and the
> basophil/band-neutrophil tones are unchanged.

Character descriptions (use these to validate output visually):

- **condensed_blocky:** Small, dark, sharp-edged clumps with pale parachromatin gaps. No smooth gradients.
- **lacy_reticular:** Interconnected chromatin strands forming a web with clear open spaces between.
- **dense_compact:** Predominantly dark mass with minimal visible internal structure.

---

## §4. Cytoplasm

### §4.1 Cytoplasm Colour by Cell Type

| Cell type | Base colour (RGB) | Notes |
|---|---|---|
| Neutrophil | (238, 190, 172) | Pale pink/salmon; subtle radial gradient (slightly lighter near nucleus) |
| Eosinophil | (236, 176, 164) | Pale pink, slightly more eosinophilic than neutrophil |
| Basophil | (232, 186, 180) | Pale pink; largely obscured by granules |
| Monocyte | (200, 168, 176) | Pale pink-mauve; slightly deeper tone at periphery |
| Lymphocyte (small) | (216, 188, 184) | Pale pink; thin rim only |
| Lymphocyte (large / reactive) | (208, 180, 184) | Slightly deeper pink; more abundant |

> **Calibration note (baseline finding X1):** the base colours above are
> calibrated against the real blood-cell dataset — see
> `docs/reports/baseline-stain-saturation-x1.md`. The original pale
> cream/yellow bases rendered cytoplasm systematically too desaturated
> (cytoplasm R−B spread well below the real ≈ 30–45), so each base is
> shifted toward the measured real eosinophilic-pink distribution while
> preserving stain polarity (§7.3) and each cell type's identity.

### §4.2 Monocyte Ground-Glass Texture

Apply high-frequency, low-amplitude Perlin noise over the monocyte cytoplasm:

- Spatial frequency: ~0.25 periods per image dimension (moderate frequency, fine-grained appearance)
- Amplitude: 10–15% RGB variation from base colour
- Result: uniform fine granularity — not clumped, not smooth

### §4.3 Perinuclear Hof (Lymphocytes)

Some lymphocytes show a pale Golgi zone adjacent to the nucleus:

- Shape: oval or round
- Size: 2–5 um
- Colour: 15–20% lighter than surrounding cytoplasm
- Frequency: present in ~30% of lymphocytes; position: random adjacency to nuclear membrane

---

## §5. Granules

### §5.1 Granule Parameters by Cell Type

| Cell type / granule | Size (um) | Count per cell | Distribution | Colour (RGB) | Refractility | Notes |
|---|---|---|---|---|---|---|
| Neutrophil — secondary (specific) | 0.2–0.5 | 50–100 | Even | (240, 220, 210) faint pinkish-lilac | None | "Dust-like"; render as texture overlay rather than individual dots |
| Neutrophil — primary (azurophilic) | 0.3–0.8 | 5–15 | Sparse, denser near nucleus | (96, 32, 80) reddish-purple | None | Distinct dark dots |
| Eosinophil | 0.5–1.0 | 50–100 | Even, densely packed | (224, 64, 32) brilliant red-orange | **High** | Uniform size (10–20% CV); specular highlight + glow |
| Basophil | 0.75–2.25 | 20–50 | Coarse, clumped | (20, 25, 80) dark navy blue | Low (matte) | Variable size (30–50% CV); placed **over** nucleus region |
| Lymphocyte LGL | 0.5–1.0 | 5–15 | Scattered, near periphery | (96, 32, 80) reddish-purple | None | Only in large granular lymphocytes |

Size CV = coefficient of variation for per-granule radius jitter.

### §5.2 Placement Strategies

| Strategy | Algorithm |
|---|---|
| `even` | Sample pixel positions uniformly from cytoplasm mask (excluding nucleus mask) |
| `even_dense` | Same as `even` but sample `count × 3` candidates and keep all within mask |
| `sparse` | 70% of granules placed within 5 um of nucleus centre; 30% anywhere in cytoplasm |
| `clumped` | Generate 3–5 cluster centres in cytoplasm; distribute granules around each centre with Gaussian spread (σ = 3 × granule_size_um) |
| `scattered` | Uniform random sample across full cytoplasm mask |

### §5.3 Granule Rendering

Every individual granule (except secondary neutrophil dust) is rendered as:

1. Filled circle/ellipse in granule colour
2. **Shadow:** slightly darker area offset 0.5–1 px (rounded to nearest integer pixel) to lower-right, opacity 0.2
3. **Highlight (refractile granules only):** white/light dot at 10 o'clock position, 30% of granule diameter, opacity 0.3–0.5
4. **Glow (eosinophil only):** slight outward Gaussian blur, radius 1 px, opacity 0.3

Neutrophil secondary granules: render as a low-amplitude fine noise layer in
faint pinkish-lilac over the cytoplasm rather than as individual circles.

### §5.4 Nucleus Obscuration

| Cell type | Granule placement relative to nucleus |
|---|---|
| Eosinophil | Granules may partially overlay nucleus boundary |
| Basophil | Granules placed **over** the nucleus region; nucleus may be entirely invisible |
| All others | Granules excluded from nucleus mask |

---

## §6. Vacuoles (Monocytes)

| Parameter | Value |
|---|---|
| Count per cell | 3–15 |
| Size | 1–8 um diameter |
| Shape | Slightly elliptical (aspect ratio 0.8–1.2) |
| Fill colour | Pale translucent fill (240, 230, 220) — clear/transparent appearance |
| Outline | 0.5 px, slightly darker than cytoplasm |
| Preferred position | 60% near periphery (outer third of cytoplasm); 40% random |
| Z-order | Rendered on top of granules (vacuoles clear away granule colour) |

Reactive monocytes: count and size at upper end of range.

---

## §7. Wright-Giemsa Colour Palette

### §7.1 Background and Red Blood Cells

| Element | Colour (RGB) | Notes |
|---|---|---|
| Slide background | (240, 222, 212) | Warm pale pink (calibrated — see note); add ±5 RGB variation across image |
| RBC body | (205, 155, 125) | Salmon-pink |
| RBC central pallor | (220, 200, 185) | Lighter centre (~35% of cell diameter) |
| RBC rim | (180, 130, 100) | Slightly darker edge |

> **Calibration note (baseline finding X1):** the slide background is
> calibrated warmer/pinker than the original near-white design value
> (242, 234, 226) — see `docs/reports/baseline-stain-saturation-x1.md`.
> Real smear fields read as warm pale pink, and the near-white background
> diluted every measured cytoplasm region toward white. RBC colours are
> unchanged.

### §7.2 Per-Cell-Type Palette Summary

| Cell type | Structure | Colour (RGB) |
|---|---|---|
| Neutrophil | Cytoplasm | (238, 190, 172) |
| Neutrophil | Nucleus | (74, 32, 96) |
| Neutrophil | Azurophilic granules | (96, 32, 80) |
| Eosinophil | Cytoplasm | (236, 176, 164) |
| Eosinophil | Nucleus | (80, 32, 112) |
| Eosinophil | Granules | (224, 64, 32) |
| Basophil | Cytoplasm | (232, 186, 180) |
| Basophil | Nucleus | (32, 16, 64) |
| Basophil | Granules | (20, 25, 80) |
| Monocyte | Cytoplasm | (200, 168, 176) |
| Monocyte | Nucleus | (96, 48, 128) |
| Monocyte | Vacuoles | (240, 230, 220) |
| Lymphocyte | Cytoplasm | (216, 188, 184) |
| Lymphocyte | Nucleus | (62, 26, 88) |
| Lymphocyte LGL | Azurophilic granules | (96, 32, 80) |

> **Calibration note (baseline finding X1):** cytoplasm bases and the
> lymphocyte nucleus are calibrated against the real blood-cell dataset —
> see `docs/reports/baseline-stain-saturation-x1.md`. The lymphocyte
> nucleus (62, 26, 88) replaces the near-black (48, 16, 64) so dense
> nuclei stay purple (B > R > G, §7.3). Nucleus tones for the other cell
> types, all granule colours, and the monocyte vacuole fill are unchanged.

### §7.3 Stain Polarity

| Cellular component | Stain affinity | Resulting colour |
|---|---|---|
| DNA / nucleus | Basophilic → methylene blue | Blue / purple |
| Cytoplasmic proteins | Acidophilic → eosin | Pink / red |
| Azurophilic granules | Azure dyes | Reddish-purple |
| Specific (secondary) granules | Neutral | Faint pink / lilac |

### §7.4 Colour Variation and Stain Artefacts

Apply to all regions after base colour assignment:

- **Gaussian colour noise:** σ = 5–10 per RGB channel (subtle variation)
- **Stain precipitate:** 5–20 random dark specks across image; size 0.5–2 um; colour (16, 8, 32); opacity 0.3–0.8
- **Uneven staining:** low-frequency gradient across image, ±5% brightness variation

---

## §8. Microscopy Simulation

### §8.1 Resolution

| Parameter | Value |
|---|---|
| Resolution | 0.25 um/pixel |
| Minimum resolvable feature | 0.2 um (features smaller than this must be blurred to 1 px) |
| Target image size (single cell) | 512 × 512 px |
| Target image size (blood smear) | 1024 × 1024 px or larger |
| Cell fraction of image width | 30–60% |

### §8.2 Depth of Field

At 1000× magnification, depth of field ≈ 1–2 um. The nucleus is the focus plane.

| Region | Gaussian blur σ (px) |
|---|---|
| Nucleus | 0.3 |
| Cytoplasm | 0.7 |
| Cell periphery / membrane | 1.2 |
| Background | 0.0 |

Implementation: because `scipy.ndimage.gaussian_filter` does not accept a
per-pixel sigma map, the implementation uses a blend workaround — apply the
maximum blur (periphery sigma) to the whole image, then blend back toward
the original based on per-region sigma ratios. See `IMPLEMENTATION_GUIDE.md
Phase 5 Step 1` for details.

### §8.3 Illumination

| Effect | Parameters |
|---|---|
| Vignetting | 8% darker at image corners; radial falloff |
| Directional bias | Top-left ~5% brighter than bottom-right |
| Centre-to-edge gradient | Centre 3–5% brighter than edges |

### §8.4 Optical Artefacts

| Artefact | Implementation |
|---|---|
| Chromatic aberration | R channel shifted +0.5 px right; B channel shifted −0.5 px left; apply only at high-contrast edges; σ = 0.2 |
| Spherical aberration | Quadratic radial model: `σ(r) = σ_centre + (σ_edge − σ_centre) × (r/R)²`, where r is normalised distance from image centre (0–1) and R is the corner distance |
| Dust / scratches | 5–15 random dark pixels or short lines; size 1–3 px; colour (0, 0, 0); opacity 0.5–1.0 |

---

## §9. Multi-Cell Blood Smear Composition

| Parameter | Value |
|---|---|
| RBC count | 200–500 per image |
| RBC diameter | 6–8 um |
| WBC count | 5–20 per image (typical differential smear density) |
| Cell orientation | Random rotation 0–360° per cell |
| Overlap | Minimal; cells may touch but not heavily overlap |
| Global illumination gradient | Applied after compositing all cells |

---

## §10. Quality Checklist

Use this checklist to validate generated output for each WBC type before
marking a pipeline stage complete. All items must pass.

### Dimensional accuracy
- [ ] Cell diameter within ±10% of the mean in §1
- [ ] N:C ratio matches §3.2

### Nuclear morphology
- [ ] Correct number of lobes / shape class (§3.1)
- [ ] Filaments visible in segmented neutrophils (§3.1)
- [ ] Nuclear membrane visible but delicate (§3.1)
- [ ] Chromatin pattern matches the character description in §3.3

### Cytoplasm
- [ ] Base colour within ±15 RGB of the values in §4.1
- [ ] Ground-glass texture present in monocytes (§4.2)
- [ ] Radial gradient subtle but visible

### Granules
- [ ] Colour within ±20 RGB of the values in §5.1
- [ ] Distribution strategy matches §5.2
- [ ] Refractile highlight present on eosinophil granules (§5.3)
- [ ] Basophil granules obscure nucleus (§5.4)

### Vacuoles (monocytes only)
- [ ] 3–15 vacuoles present (§6)
- [ ] Vacuoles appear clear / unstained (§6)
- [ ] Vacuoles rendered above granules (§6)

### Microscopy simulation
- [ ] DoF blur creates perceptible 3D appearance (§8.2)
- [ ] Colours are muted / not saturated; no pure-RGB primaries visible
- [ ] At least one stain artefact type present per image (§7.4)
- [ ] No features smaller than 0.2 um rendered sharply (§8.1)

### Overall
- [ ] Cell does not look like vector art or CGI
- [ ] Side-by-side comparison with a real image is plausible
