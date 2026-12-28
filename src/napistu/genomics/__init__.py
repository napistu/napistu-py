"""
Napistu genomics module.

This module provides utilities for interfacing with genomics data formats and methods.

Modules
--------
gsea:
    Utilities for applying gene set enrichment analysis (GSEA) to genomics data.
scverse_loading:
    Utilities for loading and working with scverse data - i.e., anndata and mudata objects.
"""

from __future__ import annotations

from importlib.metadata import PackageNotFoundError, version
from typing import Any

from napistu.utils.optional import import_mudata


def _configure_mudata_pull_on_update(
    mudata_module: Any, pull_on_update: bool = False
) -> None:
    """Disable implicit obs/var pulls on mudata 0.3 and 0.4."""
    if hasattr(mudata_module, "settings"):
        mudata_module.settings.pull_on_update = pull_on_update
        return
    if hasattr(mudata_module, "set_options"):
        mudata_module.set_options(pull_on_update=pull_on_update)


# Configure mudata to use new behavior and suppress warnings
# Lazy load mudata to avoid import errors if genomics extra is not installed
try:
    mudata = import_mudata()
    _configure_mudata_pull_on_update(mudata)
except ImportError:
    pass

try:
    __version__ = version("napistu")
except PackageNotFoundError:
    # package is not installed
    pass
