# Synthetic Cell Image Generation

Deterministic, math-based generation of synthetic White Blood Cell (WBC) images — no deep learning, no neural networks. Just parametric equations, fractal noise, and optics simulation.

## Overview

This project generates photorealistic synthetic blood smear images using a fully deterministic, stage-by-stage rendering pipeline:

1. **Cell shape** — Parametric boundaries with per-type perturbation functions and Perlin noise.
2. **Nucleus** — Multi-lobed shapes (neutrophils), single/irregular shapes (monocytes), connected by filament bridges.
3. **Chromatin** — Layered fractal noise at three spatial scales, thresholded into dark/light patterns unique to each cell type.
4. **Cytoplasm** — Gradient fills with ground-glass texture via layered noise.
5. **Granules** — Poisson-disc sampling for even distribution, per-cell-type counts and sizes.
6. **Vacuoles** — Random placement within cytoplasm, excluded from nucleus.
7. **Wright-Giemsa staining** — Biologically accurate color palette with stain noise and precipitate.
8. **Microscopy simulation** — Depth-of-field blur, vignette, directional illumination, chromatic/spherical aberration, dust and scratches.
9. **Blood smear composition** — Multi-cell canvas with RBC background, non-overlapping placement, rotation.

### Supported cell types

| Type | Lobes | Granules | Vacuoles |
|---|---|---|---|
| Neutrophil | 3-4 | Yes (80-200) | Rare (0-2) |
| Eosinophil | 2 | Yes (50-100, large) | Rare |
| Basophil | 2 | Heavy (200-500) | No |
| Monocyte | Irregular | No | Common (3-15) |
| Lymphocyte (small) | 1 | Sparse | No |
| Lymphocyte (large) | 1 | Sparse (0-20) | Rare |
| Band neutrophil | U-shaped | Yes (80-200) | Rare (0-2) |

## Relationship to the upstream project

This is a complete rewrite from scratch of [krunoo53k/Artificial-cell-generation](https://github.com/krunoo53k/Artificial-cell-generation). The original served as a research prototype; this project is a robust, production-grade implementation built with:

- **Strict type safety** — Pyright in strict mode across the entire codebase.
- **Reproducible outputs** — Explicit `np.random.Generator` threading, no module-level randomness.
- **Biological accuracy** — Parameters sourced from hematology references, mapped to per-cell-type configs.
- **Modular pipeline** — Each stage (shapes, nucleus, chromatin, cytoplasm, granules, vacuoles, color, microscopy, composition) lives in its own module.
- **Full test coverage** — Unit tests for every algorithm, integration tests for the full pipeline per cell type, with ≥80% coverage.

## Installation

Requires **Python 3.11+** and [uv](https://github.com/astral-sh/uv) for dependency management.

```bash
# Clone the repo
git clone https://github.com/krunoo53k/Synthetic-cell-image-generation.git
cd Synthetic-cell-image-generation

# Install dependencies (including dev tools)
uv sync --extra dev
```

## Running

### Generate a demo set of images

```bash
uv run scripts/generate_demo.py
```

This produces:

- `outputs/single-neutrophil.png` through `outputs/single-band-neutrophil.png` — individual cell images at 512x512.
- `outputs/blood-smear.png` — a 1024x1024 blood smear canvas with all cell types and a red blood cell background.

All outputs are saved as RGBA PNG files in the `outputs/` directory.

### Interactive Web UI (Gradio)

A browser-based GUI is provided for exploring the generator without writing code:

```bash
uv sync --extra gui
uv run scripts/gui_app.py
```

This launches a local Gradio server at `http://localhost:7860` with four tabs:

- **Single Cell** — Pick a cell type, set seed/size, toggle microscopy effects. Generates one image.
- **Batch** — Generate N cells (1–20) of a single type displayed in a gallery.
- **Blood Smear** — Full smear with RBC background + WBC overlay. Per-type count sliders for each WBC type (0–50) and RBC count (0–2000). Leave all at zero for auto-generated balanced smear.
- **Quick Compare** — Checkbox group to select multiple cell types, generates one sample of each side by side.

All generated images save to `outputs/` with a timestamp.

<p align="center">
  <img src="assets/smear-example.png" alt="Synthetic blood smear with WBCs and RBCs" width="600">
</p>
<p align="center"><em>Example blood smear — neutrophils, lymphocytes, and monocytes among red blood cells.</em></p>

### Use as a library

```python
from cell_gen.composition.single_cell import generate_single_cell
from cell_gen.composition.blood_smear import generate_blood_smear
from cell_gen.types import WBCType
import numpy as np

rng = np.random.default_rng(seed=42)

# Single cell
cell_img = generate_single_cell(
    wbc_type=WBCType.NEUTROPHIL,
    image_size=(512, 512),
    rng=rng,
)  # Returns numpy array (H, W, 4) RGBA uint8

# Blood smear
smear = generate_blood_smear(
    image_size=(1024, 1024),
    cell_counts={
        WBCType.NEUTROPHIL: 3,
        WBCType.EOSINOPHIL: 2,
        WBCType.MONOCYTE: 1,
    },
    rng=rng,
)  # Returns numpy array (H, W, 4) RGBA uint8
```

### Run tests

```bash
uv run pytest --cov=cell_gen --cov-report=term-missing
```

### Run the full check suite

```bash
uv run ruff format . && uv run ruff check . --fix
uv run pyright src/
uv run pytest --cov=cell_gen
```

## Project structure

```
src/cell_gen/
├── shapes/        # Cell and nuclear boundary generation (parametric + noise)
├── nucleus/       # Nuclear shape, chromatin texture, membrane
├── cytoplasm/     # Cytoplasm fill, Hofmeister glow, ground-glass texture
├── granules/      # Granule placement (Poisson disc) and rendering
├── vacuoles/      # Vacuole placement and rendering
├── color/         # Wright-Giemsa palette, stain simulation
├── microscopy/    # DoF blur, illumination, optical artifacts
├── composition/   # Single-cell and blood smear canvas assembly
├── types.py       # Shared types, enums, dataclasses
└── config.py      # All generation parameters and defaults
```

## License

Licensed under the [GNU General Public License v3.0](./LICENSE.md).
