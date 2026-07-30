# Dependency Audit Report

**Date:** 2026-07-30
**Scope:** All Python dependencies declared in `pyproject.toml` and imported across `src/`, `scripts/`, and `tests/`.

---

## 1. Dependency Inventory

| Package | Import Name | Used In | Classification | Recommendation |
|---|---|---|---|---|
| `numpy>=1.26` | `numpy` (`np`) | `src/` (every module), `scripts/`, `tests/` | runtime | **keep** |
| `scipy>=1.12` | `scipy` (`scipy.ndimage`, `scipy.interpolate`) | `src/` (nucleus, microscopy, imaging, shapes, granules, composition) | runtime | **keep** |
| `scikit-image>=0.22` | `skimage` (`skimage.draw`, `skimage.transform`, `skimage.measure`, `skimage.morphology`) | `src/` (shapes, nucleus, cytoplasm, granules, vacuoles, composition, imaging), `tests/` | runtime | **keep** |
| `pillow>=10.0` | `PIL` (`PIL.Image`) | `scripts/` (all demo/generation scripts), `tests/` (visual tests) | runtime | **keep** |
| `perlin-numpy>=0.0.1` | `perlin_numpy` | `src/cell_gen/noise/fractal.py` (lazy import), `src/cell_gen/cytoplasm/texture.py` (via adapter) | runtime | **keep** |
| `opencv-python-headless>=4.9` | `cv2` | **nowhere** | unused | **remove** |
| `gradio>=5.0` | `gradio` (`gr`) | `scripts/gui_app.py` only | optional (gui extra) | **keep as optional** |
| `pyright>=1.1` | — (CLI tool) | Dev: type checking via `pyright src/cell_gen` | dev | **keep as dev** |
| `ruff>=0.4` | — (CLI tool) | Dev: linting/formatting via `ruff check` / `ruff format` | dev | **keep as dev** |
| `pytest>=8.0` | `pytest` | `tests/` (all test files, conftest) | test (dev extra) | **keep as dev** |
| `pytest-cov>=5.0` | `pytest_cov` (plugin) | `tests/` (coverage configuration) | test (dev extra) | **keep as dev** |
| `pre-commit>=3.7` | — (CLI tool) | Dev: `.pre-commit-config.yaml` hooks | dev | **keep as dev** |
| `hatchling` (build-system) | — (build backend) | Build: `pyproject.toml` build-system | build | **keep** |

---

## 2. Unused Dependencies

### `opencv-python-headless`

**Evidence:** A full scan of `src/`, `scripts/`, and `tests/` for the strings `cv2` and `opencv` (case-insensitive) returned zero matches. The package declares `opencv-python-headless>=4.9` as a runtime dependency in `pyproject.toml`, but no code in the repository imports `cv2` or references OpenCV in any form.

**Why it appears unused:** The dependency was likely added during early pipeline development when OpenCV may have been considered for image I/O or filtering. The pipeline was subsequently implemented using `scikit-image`, `scipy.ndimage`, and `PIL` instead.

**Removal safety:** Safe to remove. No code depends on it. Removing it from `[project.dependencies]` in `pyproject.toml` will not affect any module, script, or test.

---

## 3. Optional Dependencies

### GUI / Script-Only: `gradio`

`gradio` is imported only in `scripts/gui_app.py` (behind a try/except that raises a clear error if missing). It is not used by any module under `src/cell_gen/`. The package is already declared under `[project.optional-dependencies] gui`, which is the correct placement. No change needed.

### Recommended Optional Groups

The current `pyproject.toml` already defines two optional groups:

- `gui` — contains `gradio` (correct)
- `dev` — contains `pyright`, `ruff`, `pytest`, `pytest-cov`, `pre-commit` (correct)

No new optional groups are needed at this time. If future scripts require additional one-off tools (e.g., `matplotlib` for plotting), they should be added as a new optional group (e.g., `scripts` or `viz`).

---

## 4. Recommended `pyproject.toml` Changes

### Change 1: Remove `opencv-python-headless` from runtime dependencies

**File:** `pyproject.toml`
**Action:** Remove the line `"opencv-python-headless>=4.9",` from `[project.dependencies]`.

**Rationale:** The package is not imported anywhere in the repository. Removing it reduces the install surface for end users and eliminates a potential source of binary compatibility issues (OpenCV bundles heavy native libraries).

### No other changes required

The current `pyproject.toml` structure is already correct:
- Runtime dependencies contain only packages actually imported by `src/` (plus `pillow` which is used by scripts/tests and was explicitly protected by task rules).
- Optional `gui` group correctly isolates `gradio`.
- Optional `dev` group correctly contains all development tooling.
- Build-system section is intact.
- Tool configurations (pyright, ruff, pytest, coverage) are properly defined.

---

## 5. Summary

| Action | Count |
|---|---|
| Dependencies to keep as runtime | 5 (numpy, scipy, scikit-image, pillow, perlin-numpy) |
| Dependencies to keep as optional | 1 (gradio in `gui` extra) |
| Dependencies to keep as dev | 5 (pyright, ruff, pytest, pytest-cov, pre-commit) |
| Dependencies to remove | 1 (opencv-python-headless) |
| New optional groups needed | 0 |
| Structural changes to pyproject.toml | Remove one line from `[project.dependencies]` |
