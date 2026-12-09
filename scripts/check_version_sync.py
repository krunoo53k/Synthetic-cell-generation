#!/usr/bin/env python3
"""Check that the package version in pyproject.toml matches __version__ in src/cell_gen/__init__.py.

Exit codes:
    0 - Versions match (or dynamic versioning is correctly configured).
    1 - Versions differ, or configuration is invalid.
"""

from __future__ import annotations

import re
import sys
import tomllib
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
PYPROJECT = ROOT / "pyproject.toml"
INIT_FILE = ROOT / "src" / "cell_gen" / "__init__.py"

_VERSION_LITERAL = re.compile(r'^__version__\s*=\s*["\']([^"\']+)["\']', re.MULTILINE)


def _read_pyproject_version() -> tuple[str | None, bool]:
    """Read the version from pyproject.toml.

    Returns:
        A tuple of (version_string_or_None, is_dynamic).
        If the version is declared dynamically, version_string is None and
        is_dynamic is True.
    """
    with PYPROJECT.open("rb") as f:
        data = tomllib.load(f)

    project = data.get("project", {})

    if "version" in project:
        return project["version"], False

    # Check for dynamic versioning
    dynamic = project.get("dynamic", [])
    if "version" in dynamic:
        return None, True

    return None, False


def _read_init_version() -> str | None:
    """Read __version__ from src/cell_gen/__init__.py.

    Returns:
        The version string if found, otherwise None.
    """
    if not INIT_FILE.exists():
        return None

    source = INIT_FILE.read_text(encoding="utf-8")
    match = _VERSION_LITERAL.search(source)
    if match:
        return match.group(1)
    return None


def main() -> int:
    """Run the version sync check.

    Returns:
        0 if versions match or dynamic config is valid, 1 otherwise.
    """
    if not PYPROJECT.exists():
        print(f"ERROR: {PYPROJECT} not found.", file=sys.stderr)
        return 1

    pyproject_version, is_dynamic = _read_pyproject_version()

    init_version = _read_init_version()

    if is_dynamic:
        if init_version is None:
            print(
                "ERROR: pyproject.toml declares dynamic versioning, but "
                f"{INIT_FILE.relative_to(ROOT)} does not define __version__.",
                file=sys.stderr,
            )
            return 1
        print(
            f"OK: Versioning is dynamic. __version__ in "
            f"{INIT_FILE.relative_to(ROOT)} = {init_version!r}. "
            "No static sync check needed."
        )
        return 0

    if pyproject_version is None:
        print(
            "ERROR: No version found in pyproject.toml [project] section "
            "and no dynamic versioning declared.",
            file=sys.stderr,
        )
        return 1

    if init_version is None:
        print(
            f"ERROR: {INIT_FILE.relative_to(ROOT)} does not define __version__.",
            file=sys.stderr,
        )
        return 1

    if pyproject_version != init_version:
        print(
            f"ERROR: Version mismatch!\n"
            f"  pyproject.toml: {pyproject_version!r}\n"
            f"  {INIT_FILE.relative_to(ROOT)}: {init_version!r}",
            file=sys.stderr,
        )
        return 1

    print(f"OK: Versions match ({pyproject_version!r}).")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
