# Basophil granule overhaul — BEFORE / AFTER evidence

Companion to the baseline report
(`docs/reports/baseline-vs-dataset.md` on branch
`synthetic-cell/t_49aa08e4-baseline-generated-vs-dataset-comparison`), which
verdicted basophils **Broken**: "large, smooth, hard-edged, semi-transparent
discs that stack like coins", with no membrane, cytoplasm or nucleus
resolvable, and an eosinophil nucleus measuring red-dominant (R > B > G)
instead of purple-blue.

All images: 360×360 single-cell renders, fixed seeds, identical capture
protocol before and after (`generate_single_cell`, `apply_microscopy=False`,
masks returned for measurement).

- `before/` — HEAD `7e1075a` (pre-change), captured 2026-12-09
- `after/` — this branch (basophil soft-veil granulation + nucleus-aware
  granule effects), captured 2026-12-09

## What changed

1. **Basophil granules** (`granules/placement.py`, `granules/render.py`,
   `config.py`): radii sampled in pixel space (1.2–3.5 px, calibrated from
   real dataset granules: median equivalent radius ≈2.4 px at this scale,
   n=376 over 8 real images) instead of 0.75–2.25 µm (9–27 px discs);
   count 500–900; new `soft_veil` render mode — truncated-Gaussian density
   accumulation with saturating opacity and per-granule jitter, replacing
   hard-edged semi-transparent discs. Veil opacity over the nucleus is
   attenuated (×0.65) so the nucleus stays faintly discernible.
2. **Nucleus bleed audit** (`granules/render.py`): circle bodies, shadows and
   highlights now skip nucleus pixels; the eosinophil glow blends but
   restores pre-glow pixel values inside the nucleus mask, so granule effects
   can no longer drag the nuclear hue towards the red granule colour.

## Measured metrics (mean RGB over masks, 360×360)

### Basophil

| seed | before cell | after cell | before nucleus | after nucleus |
|------|-------------|------------|----------------|---------------|
| 42 | (23.7, 27.7, 76.1) | (117.6, 107.8, 142.8) | (19.6, 23.9, 75.8) | (85.7, 66.7, 119.4) |
| 10000 | (32.0, 35.4, 85.0) | (112.6, 104.0, 140.0) | (25.1, 27.7, 80.3) | (81.1, 64.7, 117.2) |
| 10001 | (46.7, 49.2, 95.8) | (121.3, 110.6, 145.4) | (25.8, 29.0, 83.8) | (93.7, 72.8, 124.7) |
| 10002 | (32.3, 35.9, 85.6) | (131.6, 120.6, 153.4) | (21.0, 24.8, 77.1) | (107.2, 86.2, 136.5) |
| 10003 | (47.2, 48.7, 91.7) | (138.6, 126.7, 158.0) | (32.2, 32.7, 84.1) | (108.9, 86.9, 137.3) |

- Before: nucleus indistinguishable from cell (Δ ≈ 0–4/channel at seed 42) —
  both crushed to near-black by stacked opaque discs; fraction of cell pixels
  with mean luma < 80 was 0.88–0.99 (a solid dark mass).
- After: nucleus clearly darker than cytoplasm (Δ ≈ 23–41/channel at seed 42)
  beneath a punctate veil; dark fraction 0.17–0.27 (granular speckle, not a
  solid mass); granule-proxy count (connected components ≥4 px more than
  RGB-distance 60 from the cell mean) 58–102 vs 2–8 before; real basophils
  average ~75.
- Real-dataset reference tone: (106, 57, 139).

### Eosinophil nucleus hue (acceptance: B > R > G)

| seed | before nucleus | after nucleus |
|------|----------------|---------------|
| 42 | (154.3, 100.5, 138.2) — R > B > G ✗ | (138.6, 104.6, 156.4) — B > R > G ✓ |
| 10000 | (151.9, 102.8, 143.2) — R > B > G ✗ | (139.3, 105.4, 157.1) — B > R > G ✓ |
| 10001 | (150.8, 97.4, 136.2) — R > B > G ✗ | (135.1, 100.7, 153.1) — B > R > G ✓ |

Golden-image diffs localise the change: the eosinophil single-cell golden
differs from the old golden **only inside the nucleus** (mean abs diff 2.08
inside vs 0.00 outside); the basophil golden differs across the whole cell,
as intended.