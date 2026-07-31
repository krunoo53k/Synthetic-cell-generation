# Release Checklist — v0.2.0

Run every item below and mark it complete before merging to `main`.

---

## Pre-release

- [ ] All issues for v0.2.0 are resolved and merged:
  - #44, #45, #46, #47, #48, #50, #51, #52, #53, #54, #55, #56, #57, #58, #68
- [ ] `CHANGELOG.md` reflects all completed work for v0.2.0
- [ ] `pyproject.toml` version is `0.2.0`
- [ ] `src/cell_gen/__init__.py` `__version__` is `0.2.0`

## Verification

- [ ] **Full test suite passes**
  ```bash
  uv run python -m pytest -q
  ```

- [ ] **Visual golden tests pass**
  ```bash
  uv run python -m pytest tests/visual/ -q
  ```

- [ ] **Pyright strict check passes for `src/cell_gen`**
  ```bash
  uv run pyright src/cell_gen
  ```

- [ ] **Version sync script passes**
  ```bash
  uv run python scripts/check_version_sync.py
  ```

- [ ] **Dependency audit reviewed** (#57)
  - Confirm no unused packages remain in `pyproject.toml`
  - Confirm `uv lock` is clean

- [ ] **SPEC / IMPLEMENTATION_GUIDE reconciliation reviewed** (#55)
  - Confirm all contradictions noted in the issue are resolved
  - Confirm both documents reference the same constants and parameters

- [ ] **Demo scripts run successfully** (#68)
  ```bash
  uv run python scripts/demo_rbc_wbc_pair.py
  ```

- [ ] **No known dead constants or stale comments remain**
  - Grep for `DEPRECATED`, `TODO`, and `XXX` in `src/cell_gen/`
  - Confirm any found are either resolved or tracked as issues

## Post-release

- [ ] Tag release: `git tag v0.2.0`
- [ ] Push tag: `git push origin v0.2.0`
- [ ] Publish to PyPI (if applicable)
- [ ] Create GitHub release with `CHANGELOG.md` excerpt
