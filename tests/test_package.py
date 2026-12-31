from __future__ import annotations

import importlib
import importlib.metadata
import subprocess
import sys

import pytest

import mackerelsky as m

DEPENDENCIES = [
    "act",
    "cmweather",
    "dynamical_catalog",
    "matplotlib",
    "metpy",
    "numpy",
    "pyart",
    "pydantic",
    "scipy",
    "siphon",
    "xarray",
    "yaml",
    "zarr",
]


def test_version() -> None:
    assert importlib.metadata.version("mackerelsky") == m.__version__


# Third-party packages may warn on import, which is not ours to fix.
@pytest.mark.filterwarnings("ignore")
@pytest.mark.parametrize("name", DEPENDENCIES)
def test_dependency_imports(name: str) -> None:
    assert importlib.import_module(name).__name__ == name


def test_import_leaves_heavy_packages_unloaded() -> None:
    code = (
        "import sys, mackerelsky; "
        "print(sorted({'act', 'pyart'}.intersection(sys.modules)))"
    )
    result = subprocess.run(
        [sys.executable, "-c", code], check=True, capture_output=True, text=True
    )
    assert result.stdout.strip() == "[]"
