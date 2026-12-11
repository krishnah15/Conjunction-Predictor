"""Smoke test: the package and its core dependencies import cleanly."""

import importlib

import pytest


@pytest.mark.parametrize(
    "module_name",
    ["conjunction", "numpy", "scipy", "sgp4", "pandas", "requests"],
)
def test_import(module_name: str) -> None:
    """Each required module imports without error."""
    assert importlib.import_module(module_name) is not None
