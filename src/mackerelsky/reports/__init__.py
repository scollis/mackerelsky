"""Turning a recipe into a report.

Importing this package registers every built-in part that a recipe can name.
"""

from __future__ import annotations

from .. import sources, transforms, views  # noqa: F401  pylint: disable=unused-import
from . import pdf
from .build import Report, build_report, write_report

__all__ = ["Report", "build_report", "pdf", "write_report"]
