# Changelog

All notable changes to this project will be documented in this file.

The format is based on [Keep a Changelog](https://keepachangelog.com/en/1.0.0/),
and this project adheres to [Semantic Versioning](https://semver.org/spec/v2.0.0.html).

## [0.2.0] — 2026-07-31

### Added
- **#50** Property-based tests for placement and compositing logic (`tests/property/`)
- **#51** Visual regression and golden image framework (`tests/visual/test_golden_images.py`)
- **#53** Monocyte pseudopodia and reactive lymphocyte skirt morphology
- **#54** Vacuole placement constraints — no overlap with other vacuoles and no extent outside the cell boundary
- **#58** Measurement and tuning workflow scripts in `scripts/`

### Changed
- **#44** Refactored `single_cell` into an explicit pipeline with a layered composition model
- **#45** Centralized compositing, resize, and rotate helpers into shared utilities
- **#46** Consolidated config module; removed duplicate private constants scattered across modules
- **#47** Defined a stable public API with canonical exports in `cell_gen.__init__`
- **#48** Isolated `perlin-numpy` dependency behind an adapter layer to ease future swaps
- **#52** Localized granule rendering hotspots to reduce recomputation during batch generation
- **#58** Added scripts for measurement-driven parameter tuning

### Fixed
- **#49** Restored Pyright strict mode for `src/cell_gen`; resolved all remaining type errors
- **#55** Reconciled contradictions between `SPEC.md` and `IMPLEMENTATION_GUIDE.md`
- **#56** Added pre-commit hooks, CI configuration, `.gitignore` hygiene, and version sync check
- **#68** Updated `demo_rbc_wbc_pair.py` to use shared RBC rendering helpers

### Removed
- **#57** Audited dependencies and removed unused packages from `pyproject.toml`

---

## [0.1.0] — Initial release

- Deterministic synthetic WBC image generation pipeline
- Cell shape, nucleus, cytoplasm, granules, vacuoles, stain simulation
- Per-cell-type parameterization for neutrophil, eosinophil, basophil, monocyte, lymphocyte
