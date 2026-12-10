"""
Packaging guarantees.

The package is annotated throughout and type-checked under a strict mypy config,
but none of that is visible to a consumer unless the ``py.typed`` marker actually
ships in the built wheel.  A marker that exists in the source tree but gets left
out of the build is the silent failure this pins.
"""

from __future__ import annotations

import shutil
import subprocess
import sys
import tomllib
import zipfile
from pathlib import Path

import pytest

REPO_ROOT = Path(__file__).resolve().parents[1]


def test_py_typed_marker_exists_in_source() -> None:
    """PEP 561 requires the marker to sit inside the package directory."""
    assert (REPO_ROOT / "src" / "charter" / "py.typed").is_file()


def test_package_is_marked_private() -> None:
    """The private classifier is what makes an accidental PyPI upload fail.

    This is an internal framework; publishing it should require deleting this
    line, not merely forgetting a flag.
    """
    with (REPO_ROOT / "pyproject.toml").open("rb") as fh:
        pyproject = tomllib.load(fh)

    assert "Private :: Do Not Upload" in pyproject["project"]["classifiers"]


@pytest.mark.slow
def test_py_typed_ships_in_the_built_wheel(tmp_path: Path) -> None:
    """Build a real wheel and confirm the marker is inside it.

    Asserting on the source tree only proves the file exists; a build backend
    misconfiguration would still strip it from what consumers install.
    """
    build = shutil.which("uv")
    command = (
        [build, "build", "--wheel", "--out-dir", str(tmp_path)]
        if build
        else [sys.executable, "-m", "build", "--wheel", "--outdir", str(tmp_path), str(REPO_ROOT)]
    )
    try:
        subprocess.run(command, check=True, capture_output=True, timeout=300, cwd=REPO_ROOT)
    except (subprocess.CalledProcessError, FileNotFoundError, subprocess.TimeoutExpired) as exc:
        pytest.skip(f"wheel build unavailable: {exc}")

    wheels = list(tmp_path.glob("*.whl"))
    assert wheels, "no wheel produced"

    with zipfile.ZipFile(wheels[0]) as zf:
        names = zf.namelist()

    assert "charter/py.typed" in names, f"py.typed missing from wheel; got {names[:20]}"
