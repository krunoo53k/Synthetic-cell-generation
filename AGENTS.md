# AGENTS.md — Artificial Cell Generation Project

This file governs how AI agents (and human contributors) must behave when working inside this repository. Every agent session must read this file before writing any code, opening any branch, or making any commit.

---

## 1. Project Overview

This project generates synthetic White Blood Cell (WBC) images using deterministic, math-based (non-deep-learning) techniques. The pipeline covers cell shape generation, nucleus generation, cytoplasm rendering, granule and vacuole placement, Wright-Giemsa color simulation, and optical/microscopy artifact simulation.

The implementation language is **Python**. All contributions must treat this as production-grade scientific software: reproducible, typed, tested, and traceable.

### Companion documents

| Document | Purpose |
|---|---|
| **[SPEC.md](./SPEC.md)** | Biological and visual requirements: per-cell-type parameters, Wright-Giemsa color palette, microscopy constants, quality checklist. The authoritative reference for *what* the output must look like. |
| **[IMPLEMENTATION_GUIDE.md](./IMPLEMENTATION_GUIDE.md)** | Phased build plan, algorithm pseudocode, common pitfalls, parameter tuning workflow. The reference for *how* to build it. |

Agents must read the relevant section of `SPEC.md` before implementing any pipeline stage, and must cite it by section in commit message bodies (e.g. `per SPEC §3.1`).

---

## 2. Repository Structure

```
artificial-cell-generation/
├── AGENTS.md
├── README.md
├── pyproject.toml          # Single source of truth for deps, tools, metadata
├── .pre-commit-config.yaml
├── src/
│   └── cell_gen/
│       ├── __init__.py
│       ├── shapes/         # Cell and nuclear boundary generation
│       │   ├── __init__.py
│       │   ├── parametric.py
│       │   ├── noise.py
│       │   └── convex.py
│       ├── nucleus/        # Nuclear shape, chromatin texture, membrane
│       │   ├── __init__.py
│       │   ├── shapes.py
│       │   ├── chromatin.py
│       │   └── membrane.py
│       ├── cytoplasm/      # Cytoplasm fill, gradients, ground-glass texture
│       │   ├── __init__.py
│       │   ├── fill.py
│       │   └── texture.py
│       ├── granules/       # Granule placement and rendering per cell type
│       │   ├── __init__.py
│       │   ├── placement.py
│       │   └── render.py
│       ├── vacuoles/       # Vacuole placement and rendering
│       │   ├── __init__.py
│       │   └── render.py
│       ├── color/          # Wright-Giemsa palette, stain simulation
│       │   ├── __init__.py
│       │   ├── palette.py
│       │   └── stain.py
│       ├── microscopy/     # DoF blur, illumination, optical artifacts
│       │   ├── __init__.py
│       │   ├── depth_of_field.py
│       │   ├── illumination.py
│       │   └── artifacts.py
│       ├── composition/    # Single-cell and multi-cell image assembly
│       │   ├── __init__.py
│       │   ├── single_cell.py
│       │   └── blood_smear.py
│       ├── types.py        # Shared type aliases, enums, dataclasses
│       └── config.py       # Generation parameters and defaults
├── tests/
│   ├── conftest.py
│   ├── unit/
│   │   └── test_*.py
│   └── integration/
│       └── test_*.py
├── scripts/                # One-off utility / benchmark scripts (not part of the package)
└── outputs/                # Generated images (git-ignored)
```

Every module maps to exactly one stage of the pipeline described in the design document. Do not merge concerns across modules.

---

## 3. Code Standards

### 3.1 Type Annotations — Pyright (Strict Mode)

**All code must pass Pyright in strict mode.** There are no exceptions.

- Every function parameter, return value, and class attribute must be explicitly annotated.
- Use `from __future__ import annotations` at the top of every module.
- Prefer built-in generics (`list[int]`, `dict[str, float]`, `tuple[int, ...]`) over `typing.List`, `typing.Dict`, etc. (Python 3.10+).
- Use `TypeAlias` for repeated complex types; define shared aliases in `src/cell_gen/types.py`.
- Use `dataclasses.dataclass` or `pydantic.BaseModel` for structured parameter objects — never pass long positional argument lists.
- Never use `Any` without an inline `# type: ignore[misc]` comment explaining why it is unavoidable.
- `Optional[X]` must be written as `X | None`.

```toml
# pyproject.toml
[tool.pyright]
pythonVersion = "3.11"
typeCheckingMode = "strict"
reportMissingImports = true
reportUnusedImport = true
reportUnusedVariable = true
```

### 3.2 Formatting — Ruff

All code is formatted and linted with **Ruff**. No other formatter (Black, isort, flake8) is used.

```toml
[tool.ruff]
line-length = 100
target-version = "py311"

[tool.ruff.lint]
select = [
    "E", "W",    # pycodestyle
    "F",         # pyflakes
    "I",         # isort
    "N",         # pep8-naming
    "UP",        # pyupgrade
    "ANN",       # flake8-annotations
    "B",         # flake8-bugbear
    "SIM",       # flake8-simplify
    "RUF",       # ruff-specific
]
ignore = ["ANN101", "ANN102"]  # self/cls annotations not required
```

Run before every commit:
```bash
ruff format .
ruff check . --fix
```

### 3.3 Static Analysis Gate

The CI pipeline (and pre-commit hook) must run **both** of these and fail on any error:

```bash
pyright src/
ruff check src/ tests/
```

### 3.4 Naming Conventions

| Construct | Convention | Example |
|---|---|---|
| Module | `snake_case` | `chromatin.py` |
| Class | `PascalCase` | `ChromatinTexture` |
| Function / method | `snake_case` | `generate_lobes()` |
| Constant | `UPPER_SNAKE_CASE` | `DEFAULT_CELL_RADIUS_UM` |
| Type alias | `PascalCase` | `NoiseLayers` |
| Enum | `PascalCase` members | `class WBCType(Enum): NEUTROPHIL = "neutrophil"` |
| Private | leading underscore | `_apply_threshold()` |

### 3.5 Docstrings

Every public function, class, and module must have a Google-style docstring.

```python
def generate_granule_positions(
    cytoplasm_mask: npt.NDArray[np.bool_],
    nucleus_mask: npt.NDArray[np.bool_],
    count: int,
    strategy: PlacementStrategy,
) -> list[GranulePosition]:
    """Generate granule positions within the cytoplasm using a given strategy.

    Args:
        cytoplasm_mask: Boolean mask of the full cell region.
        nucleus_mask: Boolean mask of the nucleus region to exclude.
        count: Target number of granules to place.
        strategy: Placement algorithm (Poisson, clustered, sparse-random).

    Returns:
        A list of GranulePosition dataclasses with pixel coordinates and radii.

    Raises:
        ValueError: If cytoplasm_mask and nucleus_mask have different shapes.
    """
```

### 3.6 No Magic Numbers

All numeric constants with physical or biological meaning must be named constants defined in `config.py` or the relevant module's top-level scope. Inline literals are only acceptable for indices (e.g., `array[0]`) and trivial arithmetic.

```python
# BAD
r = 6 + rng.uniform(-1, 1)

# GOOD
_NEUTROPHIL_RADIUS_UM: Final[float] = 7.0
_RADIUS_VARIATION_UM: Final[float] = 1.0
r = _NEUTROPHIL_RADIUS_UM + rng.uniform(-_RADIUS_VARIATION_UM, _RADIUS_VARIATION_UM)
```

### 3.7 Reproducibility

Every stochastic function must accept an explicit `rng: np.random.Generator` parameter — never call `np.random.*` or `random.*` module-level functions directly. This makes outputs fully reproducible by seeding at the call site.

```python
rng = np.random.default_rng(seed=42)
cell = generate_neutrophil(rng=rng)
```

### 3.8 Module Contracts

Each module must expose only what belongs in its public API. Keep internal helpers private (prefixed with `_`). Explicitly list public symbols in `__all__`.

---

## 4. Git Workflow

### 4.1 Branch Naming — Conventional Branches

Branches follow the pattern: `<type>/<short-kebab-description>`

| Type | When to use |
|---|---|
| `feat/` | New capability (new cell type, new pipeline stage) |
| `fix/` | Bug correction |
| `refactor/` | Code restructuring with no behavior change |
| `test/` | Adding or improving tests only |
| `docs/` | Documentation changes only |
| `chore/` | Tooling, dependencies, CI/CD, config |
| `perf/` | Performance improvement |
| `style/` | Formatting/lint changes only (no logic) |

Examples:
```
feat/eosinophil-granule-rendering
fix/monocyte-vacuole-overlap
refactor/chromatin-texture-layered-noise
test/nucleus-shape-parametric-coverage
chore/add-pyright-to-pre-commit
```

Branch from `main`. Never commit directly to `main`.

### 4.2 Commit Messages — Conventional Commits

All commits must follow the [Conventional Commits v1.0](https://www.conventionalcommits.org/) specification.

```
<type>(<scope>): <short imperative description>

[optional body — wrap at 72 chars]

[optional footer: BREAKING CHANGE: ..., Closes #N]
```

**Types:** `feat`, `fix`, `refactor`, `test`, `docs`, `chore`, `perf`, `style`

**Scopes** (use the module/subsystem name):

`shapes`, `nucleus`, `cytoplasm`, `granules`, `vacuoles`, `color`, `microscopy`, `composition`, `config`, `types`, `ci`, `deps`

**Rules:**
- Subject line: imperative mood, lowercase after the colon, no trailing period, ≤ 72 characters.
- Body: explain *what* and *why*, not *how*. Reference the relevant `SPEC.md` section (e.g. `per SPEC §3.1`) when implementing a pipeline stage.
- One logical change per commit. Do not batch unrelated changes.
- Breaking changes require `BREAKING CHANGE:` in the footer.

**Good examples:**
```
feat(granules): add Poisson disc sampling for eosinophil granule placement

Uses a dart-throwing algorithm to achieve the even distribution
described in the design doc (Section 5.B). Granule count defaults
to the biologically realistic range of 50-100.

Closes #14
```

```
fix(chromatin): correct threshold range for monocyte lacy pattern

Threshold was set at 0.6 (neutrophil range) instead of 0.4-0.5,
producing blocky chromatin instead of the reticular pattern.
```

```
refactor(nucleus): extract lobe-connection logic into _bridge_lobes()

No behavior change. Reduces cyclomatic complexity of
generate_segmented_nucleus() from 12 to 4.
```

**Bad examples (do not do this):**
```
updated stuff
WIP
fixed bug
add granules and also some colors and fix the blur
```

### 4.3 Pull Requests

- One PR per branch, one branch per coherent feature/fix.
- PR title must mirror the primary commit message format: `feat(granules): add Poisson disc sampling`.
- PR description must include:
  - What changed and why.
  - Which pipeline stage / design document section this implements or touches.
  - How to visually verify the output (e.g., sample image comparison).
- PRs must pass all CI checks before merge (Pyright, Ruff, pytest).
- Squash merge is preferred to keep `main` history clean; preserve the conventional commit message.

---

## 5. Testing

### 5.1 Framework

Use **pytest**. Test files live in `tests/unit/` and `tests/integration/`.

```toml
[tool.pytest.ini_options]
testpaths = ["tests"]
addopts = "--tb=short -q"
```

### 5.2 Coverage

Aim for ≥ 80% line coverage on `src/`. Use `pytest-cov`:

```bash
pytest --cov=cell_gen --cov-report=term-missing
```

### 5.3 What to Test

- **Unit tests:** Pure functions (noise generation, parametric equations, color mapping, granule placement algorithms). Use fixed seeds for any stochastic test.
- **Integration tests:** Full single-cell pipeline for each WBC type; assert output image shape, dtype, value range, and that key regions (nucleus, cytoplasm) contain the expected dominant color. All images are RGBA — check `(H, W, 4)` shape.
- **Regression tests:** Save a reference image per cell type (committed to the repo) and assert pixel-level similarity within a tolerance.

### 5.4 Test Naming

```
test_<unit>_<scenario>_<expected_outcome>
```

```python
def test_generate_segmented_nucleus_returns_correct_lobe_count() -> None: ...
def test_poisson_placement_excludes_nucleus_region() -> None: ...
def test_eosinophil_granule_color_within_expected_range() -> None: ...
```

---

## 6. Dependency Management

Use **uv** for dependency management. All dependencies are declared in `pyproject.toml`.

```toml
[project]
name = "cell-gen"
version = "0.1.0"
requires-python = ">=3.11"
dependencies = [
    "numpy>=1.26",
    "scipy>=1.12",
    "pillow>=10.0",
    "opencv-python-headless>=4.9",
    "scikit-image>=0.22",
    "perlin-numpy>=2.0",
    "pydantic>=2.0",
]

[project.optional-dependencies]
dev = [
    "pyright>=1.1",
    "ruff>=0.4",
    "pytest>=8.0",
    "pytest-cov>=5.0",
    "pre-commit>=3.7",
]
```

Install: `uv sync --extra dev`

---

## 7. Pre-Commit Hooks

`.pre-commit-config.yaml` must be present and all hooks must pass before any commit is accepted.

```yaml
repos:
  - repo: https://github.com/astral-sh/ruff-pre-commit
    rev: v0.4.10
    hooks:
      - id: ruff
        args: [--fix]
      - id: ruff-format

  - repo: local
    hooks:
      - id: pyright
        name: pyright
        entry: pyright src/
        language: system
        pass_filenames: false
        types: [python]

      - id: pytest-unit
        name: pytest (unit only)
        entry: pytest tests/unit/ -q
        language: system
        pass_filenames: false
```

Install hooks: `pre-commit install`

---

## 8. Agent Task Execution Protocol

When an AI agent is given a task in this repository, it must follow this sequence exactly:

1. **Read this file** (`AGENTS.md`) in full before doing anything else.
2. **Identify scope:** Determine which pipeline stage and module(s) the task touches. Read the relevant `SPEC.md` section. Reference spec section numbers in commit message bodies.
3. **Create a branch** from `main` using the correct `<type>/<description>` naming convention.
4. **Plan before coding:** Outline the functions/classes to be created or modified. Prefer small, focused functions (≤ 30 lines) with a single responsibility.
5. **Write types first:** Define or extend `types.py` and relevant dataclasses before implementing logic.
6. **Implement:** Write fully typed, documented, testable code following Section 3.
7. **Write tests** alongside implementation — not after.
8. **Run the full check suite locally:**
   ```bash
   ruff format . && ruff check . --fix
   pyright src/
   pytest --cov=cell_gen --cov-report=term-missing
   ```
   All must pass with zero errors before committing.
9. **Commit** with a Conventional Commits message. Each logical unit of change is a separate commit.
10. **Do not** modify files outside the scope of the task. If a necessary change is discovered in an unrelated module, open a separate branch for it.

---

## 9. What Agents Must Never Do

- Commit directly to `main`.
- Use `# type: ignore` without an explanatory comment.
- Introduce `Any` without justification.
- Use module-level random state (`np.random.rand()`, `random.random()`); always thread `rng` explicitly.
- Write functions longer than ~50 lines without a clear reason; prefer decomposition.
- Mix pipeline stages in one module (e.g., granule rendering logic inside chromatin texture code).
- Leave commented-out code in committed files.
- Add a dependency without updating `pyproject.toml`.
- Write a commit message that does not conform to the Conventional Commits format.
- Skip tests for new logic.
