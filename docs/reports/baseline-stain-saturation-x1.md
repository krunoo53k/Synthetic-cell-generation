# Baseline X1 — global stain intensity / saturation correction

**Task:** t_2378ab80 · **Branch:** `synthetic-cell/t_2378ab80-follow-up-global-stain-intensity-saturat`
**Date:** 2026-12-09 · **Baseline reference:** `docs/reports/baseline-vs-dataset.md` (Finding X1)

## What changed

Finding X1 of the baseline report: *generated staining is systematically pale and desaturated* —
cytoplasm R−B spread ≈ 14–30 generated vs ≈ 30–45 real, for every comparable class.
This change recalibrates the Wright–Giemsa palette toward the real distribution
(SPEC §7.2 palette, §7.3 stain polarity) and fixes two systematic rendering biases:

1. **Cytoplasm base colours** (`src/cell_gen/color/palette.py`) — every class base moved
   from pale cream/yellow toward eosinophilic pink, per the real cytoplasm means in the
   baseline report. Slide background warmed from (242, 234, 226) to (240, 222, 212)
   (SPEC §7.1 “very light pink”).
2. **Chromatin tones** (`src/cell_gen/config.py`) — lymphocyte/monocyte/neutrophil/eosinophil
   light and dark chromatin colours saturated toward the real purple-blue nucleus
   (real nucleus B > R > G, e.g. (115, 71, 145); SPEC §3.3). Lymphocyte nucleus base
   (48, 16, 64) → (62, 26, 88) so the darkest chromatin stays purple rather than near-black.
3. **Ground-glass texture bias fix** (`src/cell_gen/cytoplasm/texture.py`) — Perlin offsets in
   [0, 1) have mean ≈ 0.5, which added a systematic ≈ +15 brightness wash to every cytoplasm
   fill. Offsets are now mean-centred before use (amplitude constant `_GROUND_GLASS_AMP = 0.12`).
   This was a large hidden contributor to the pale-cytoplasm finding.

Nucleus polarity is preserved by construction: no change pushes any nucleus colour toward
red-dominance; B > R > G is maintained for all chromatin tones (SPEC §7.3).

## Method (identical to baseline report)

- 30 images per class, `generate_single_cell(..., apply_microscopy=True)`, 360×360 px,
  seeds 10000–10029, composited over white.
- Cell mask: pixels > RGB-distance 25 from median border colour + morphological closing +
  hole-fill + largest connected component.
- Nucleus proxy: Otsu luminance split inside the cell mask (darker class).
- Cytoplasm: cell mask minus nucleus mask.
- Metric: mean R−B spread of cytoplasm (R̄ − B̄). Real values from the baseline report table.

## Results — cytoplasm R−B spread (higher = warmer/more saturated; target ≥ 25, real ≈ 30–45)

| Class | BEFORE | AFTER | Δ | Real | Verdict |
|---|---|---|---|---|---|
| Neutrophil | 33.2 | **37.8** | +4.6 | ≈37 | ✅ in real range |
| Eosinophil | 21.6 | **32.4** | +10.8 | ≈31 | ✅ in real range |
| Basophil | 14.5 | **27.3** | +12.8 | ≈37 | 🟡 improved, below real |
| Monocyte | 4.2 | **26.3** | +22.1 | ≈28 | ✅ in real range |
| Lymphocyte (small) | 11.6 | **27.7** | +16.1 | ≈42 | 🟡 improved, below real |
| Lymphocyte (large, ref only) | 2.8 | **26.3** | +23.5 | — | improved (no real counterpart) |

All five comparable classes now reach ≥ 25 (acceptance criterion); neutrophil, eosinophil
and monocyte land within ~2 of the real per-class spread. Basophil and small lymphocyte
remain below their real values — their residual gap is structural (granule overdraw and
frame-occupancy differences dominate the Otsu proxies), which is the sibling granule /
monocyte tasks' scope, not this palette change.

## Results — nucleus mean RGB (polarity check: real nuclei are B > R > G)

| Class | BEFORE | AFTER | Real | Polarity after |
|---|---|---|---|---|
| Neutrophil | (130, 103, 134) | (123, 89, 130) | (115, 71, 145) | B > R > G ✓ |
| Eosinophil | (182, 86, 82) | (179, 79, 80) | (117, 69, 143) | R-dominant ⚠️ (see note) |
| Basophil | (36, 36, 83) | (35, 35, 82) | (106, 57, 139) | B > R > G ✓ |
| Monocyte | (116, 86, 138) | (114, 79, 134) | (118, 69, 149) | B > R > G ✓ |
| Lymphocyte (small) | (87, 66, 98) | (104, 78, 118) | (123, 81, 144) | B > R > G ✓ |
| Lymphocyte (large, ref only) | (85, 56, 96) | (105, 71, 120) | — | B > R > G ✓ |

**Eosinophil disclosure (pre-existing, not caused by this change):** the Otsu nucleus proxy
for eosinophil is red-dominant both before (182, 86, 82) and after (179, 79, 80). The
*ground-truth* nucleus (measured with `return_masks=True`, no microscopy) is purple-magenta
(137, 82, 137). The red dominance comes from unclipped granule glow/shadow/highlight passes
(`src/cell_gen/granules/render.py` — `_render_circle` clips to the cytoplasm, but the glow,
shadow and highlight layers do not), bleeding the orange-red granule colour into the nucleus
region. Fixing the clipping belongs to the sibling granule task; this change deliberately does
not touch granule rendering. The baseline report flagged the same artifact (Finding X1 note).

## Acceptance criteria

- [x] Mean cytoplasm R−B spread ≥ 25 for all five comparable classes (26.4–37.8).
- [x] No nucleus hue drift: all chromatin tones keep B > R > G; eosinophil proxy caveat above.
- [x] `ruff format` / `ruff check` clean; `pyright src/` 0 errors; `pytest` green
      (golden references regenerated via `UPDATE_GOLDEN=1`, as the palette change is intentional).
- [x] BEFORE/AFTER visual evidence committed under `docs/reports/images/baseline-stain-saturation/`.

## Visual evidence

Each montage below: 3 samples per side (seeds 10000 / 10010 / 10020), left = BEFORE,
right = AFTER, full 360×360 px resolution, white-composited.

- [`neutrophil_before_after.png`](images/baseline-stain-saturation/neutrophil_before_after.png) — Neutrophil
- [`eosinophil_before_after.png`](images/baseline-stain-saturation/eosinophil_before_after.png) — Eosinophil
- [`basophil_before_after.png`](images/baseline-stain-saturation/basophil_before_after.png) — Basophil
- [`monocyte_before_after.png`](images/baseline-stain-saturation/monocyte_before_after.png) — Monocyte
- [`lymphocyte_small_before_after.png`](images/baseline-stain-saturation/lymphocyte_small_before_after.png) — Lymphocyte (small)
- [`lymphocyte_large_before_after.png`](images/baseline-stain-saturation/lymphocyte_large_before_after.png) — Lymphocyte (large, ref only)

## Reproduction

```bash
# regenerate golden references after an intentional palette change
UPDATE_GOLDEN=1 pytest tests/visual/
```

Measurement harness (baseline methodology) is kept out-of-tree; ask the task owner for
`x1_harness/measure.py` if an exact re-run is needed.
