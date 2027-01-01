"""The recipes that come with the package."""

from __future__ import annotations

import difflib
from pathlib import Path

from ..core.errors import MackerelskyError

_FOLDER = Path(__file__).parent


def packaged_recipes() -> dict[str, Path]:
    """List the packaged recipes by name."""
    return {path.stem: path for path in sorted(_FOLDER.glob("*.yml"))}


def find_recipe(name: str | Path) -> Path:
    """Return a recipe file, or the packaged recipe with this name.

    A file of your own comes first, so it can share a packaged recipe's name.

    Raises
    ------
    MackerelskyError
        If there is neither.
    """
    path = Path(name)
    if path.is_file():
        return path
    known = packaged_recipes()
    stem = path.stem if path.suffix in {".yml", ".yaml"} else str(name)
    if stem in known and path.parent == Path():
        return known[stem]
    close = difflib.get_close_matches(stem, known, n=1)
    hint = f"; did you mean {close[0]!r}?" if close else ""
    msg = f"There is no recipe file or packaged recipe called '{name}'{hint}"
    raise MackerelskyError(msg)
