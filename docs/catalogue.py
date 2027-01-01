"""Writes the page that lists every registered part and packaged recipe."""

from __future__ import annotations

import inspect
from typing import TYPE_CHECKING, Any

from mackerelsky import reports, sources, transforms, views  # noqa: F401
from mackerelsky.core.interfaces import OUTPUTS, SOURCES, TRANSFORMS, VIEWS
from mackerelsky.core.recipe import load_recipe
from mackerelsky.recipes import packaged_recipes

if TYPE_CHECKING:
    from collections.abc import Iterator, Mapping
    from pathlib import Path


def write_catalogue(path: Path) -> None:
    """Write the page, and leave it alone if nothing has changed."""
    text = "\n".join(_lines()) + "\n"
    if not path.exists() or path.read_text(encoding="utf-8") != text:
        path.write_text(text, encoding="utf-8")


def _lines() -> Iterator[str]:
    yield "# What is available"
    yield "\nEvery part that a recipe can use, listed from the code itself."
    yield "\n## Recipes\n"
    yield "Use one with `mackerelsky run NAME`.\n"
    recipes = {name: load_recipe(path) for name, path in packaged_recipes().items()}
    for name, recipe in recipes.items():
        yield f"- `{name}`: {recipe.title}. Uses "
        yield f"  {', '.join(f'`{entry.source}`' for entry in recipe.data.values())}."

    yield "\n## Sources\n"
    for name in SOURCES:
        info = SOURCES.get(name)().describe()
        hours = info.horizon.total_seconds() / 3600
        yield f"### `{name}`\n"
        yield f"{info.title}, {info.kind}. {info.credit}, {info.license}.\n"
        yield f"- Members: {info.members}"
        if hours:
            yield f"- Range: {hours:g} hours"
        yield f"- Variables: {_names(info.variables)}\n"

    examples = {
        step.name: step.settings
        for recipe in recipes.values()
        for part in (*recipe.data.values(), *recipe.pages)
        for step in (*getattr(part, "transforms", ()), *getattr(part, "views", ()))
    }
    for heading, registry in (("Transforms", TRANSFORMS), ("Views", VIEWS)):
        yield f"\n## {heading}\n"
        for name in registry:
            yield from _part(name, registry.get(name), examples.get(name, {}))
    yield "\n## Outputs\n"
    for name in OUTPUTS:
        yield f"- `{name}`: {_summary(OUTPUTS.get(name))}"


def _part(name: str, part: Any, example: Mapping[str, Any]) -> Iterator[str]:
    yield f"### `{name}`\n"
    yield f"{_summary(part)}\n"
    settings = [
        f"`{setting.name}`"
        + (" (required)" if setting.default is setting.empty else "")
        for setting in inspect.signature(part).parameters.values()
    ]
    yield f"- Settings: {', '.join(settings) or 'none'}"
    made = part(**{key: value for key, value in example.items() if key != "data"})
    yield f"- Needs: {_names(made.needs)}"
    if hasattr(made, "provides"):
        yield f"- Provides: {_names(made.provides)}"
    if getattr(made, "needs_members", False):
        yield "- Draws ensembles only"
    yield ""


def _names(needs: Any) -> str:
    """List names, where a nested set means any one of its members."""
    texts = [
        f"`{need}`"
        if isinstance(need, str)
        else " or ".join(f"`{option}`" for option in sorted(need))
        for need in needs
    ]
    return ", ".join(sorted(texts))


def _summary(part: Any) -> str:
    return (inspect.getdoc(part) or "").partition("\n\n")[0].replace("\n", " ")
