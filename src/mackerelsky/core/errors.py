"""Errors raised by the core."""

from __future__ import annotations

from typing import TYPE_CHECKING

if TYPE_CHECKING:
    from collections.abc import Iterable


class MackerelskyError(Exception):
    """Base class for every error the package raises on purpose."""


class ProblemsError(MackerelskyError):
    """An error that lists every problem found, not only the first.

    Attributes
    ----------
    problems
        One plain sentence for each problem.
    """

    def __init__(self, subject: str, problems: Iterable[str]) -> None:
        self.problems = tuple(problems)
        lines = "".join(f"\n- {problem}" for problem in self.problems)
        super().__init__(f"{subject}:{lines}")


class DataModelError(ProblemsError):
    """A dataset does not follow the data model."""


class RecipeError(ProblemsError):
    """A recipe cannot be read or asks for something impossible."""


class RegistryError(MackerelskyError):
    """A name is unknown or already taken in a registry."""


class RunNotAvailableError(MackerelskyError):
    """No model run meets the request."""


class UnitsError(MackerelskyError):
    """A field has no unit, or one that does not fit its use."""
