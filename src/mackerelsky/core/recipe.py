"""Reading and checking the YAML files that describe reports."""

from __future__ import annotations

import re
from collections.abc import Iterator, Mapping
from typing import TYPE_CHECKING, Annotated, Any, Literal

import pydantic
import yaml

from .errors import RecipeError, RegistryError
from .interfaces import (
    OUTPUTS,
    SOURCES,
    TRANSFORMS,
    VIEWS,
    Needs,
    SourceInfo,
    Transform,
    View,
    missing,
)
from .places import Place

if TYPE_CHECKING:
    from pathlib import Path

_SECRET = re.compile(
    r"(^|[_-]|api|app|application|access|private|user)key$|token|secret|passw",
    re.IGNORECASE,
)


class _Model(pydantic.BaseModel):
    model_config = pydantic.ConfigDict(extra="forbid", frozen=True)


class Step(_Model):
    """A transform or view with its settings.

    In YAML this is ``name: {setting: value}``, or only ``name``.
    """

    name: str
    settings: dict[str, Any] = pydantic.Field(default_factory=dict)

    @pydantic.model_serializer
    def _to_yaml(self) -> str | dict[str, Any]:
        return {self.name: self.settings} if self.settings else self.name

    @pydantic.model_validator(mode="before")
    @classmethod
    def _from_yaml(cls, value: Any) -> Any:
        if isinstance(value, str):
            return {"name": value}
        if isinstance(value, Mapping) and len(value) == 1:
            [(name, settings)] = value.items()
            return {"name": name, "settings": settings or {}}
        msg = "write this as 'name' or 'name: {setting: value}'"
        raise ValueError(msg)


class DataEntry(_Model):
    """One dataset: where it comes from and what is derived from it.

    ``hours`` counts from the report time, forwards for forecasts and backwards
    for observations.
    """

    source: str
    hours: Annotated[float, pydantic.Field(gt=0)]
    variables: Annotated[tuple[str, ...], pydantic.Field(min_length=1)]
    transforms: tuple[Step, ...] = ()
    run: Literal["latest"] | pydantic.AwareDatetime = "latest"
    max_age_hours: Annotated[float, pydantic.Field(gt=0)] | None = None
    required: bool = False


class PageEntry(_Model):
    """One page and the views on it."""

    title: str
    views: Annotated[tuple[Step, ...], pydantic.Field(min_length=1)]


class Recipe(_Model):
    """A whole report, as written in YAML."""

    version: Annotated[Literal[1], pydantic.Field(alias="schema")]
    title: str
    place: Place
    data: Annotated[dict[str, DataEntry], pydantic.Field(min_length=1)]
    pages: Annotated[tuple[PageEntry, ...], pydantic.Field(min_length=1)]
    outputs: Annotated[tuple[str, ...], pydantic.Field(min_length=1)]

    def to_yaml(self) -> dict[str, Any]:
        """Return the recipe as plain values, in the layout of a recipe file."""
        return self.model_dump(mode="json", by_alias=True, exclude_none=True)


def load_recipe(path: Path) -> Recipe:
    """Read a recipe file and check its layout.

    Raises
    ------
    RecipeError
        If the file is not valid YAML or does not have the recipe layout.
    """
    try:
        content = yaml.safe_load(path.read_text(encoding="utf-8"))
    except yaml.YAMLError as error:
        raise RecipeError(path.name, [f"this is not valid YAML: {error}"]) from error
    return parse_recipe(content, name=path.name)


def parse_recipe(content: object, *, name: str = "Recipe") -> Recipe:
    """Turn the content of a recipe file into a recipe.

    Raises
    ------
    RecipeError
        If the content does not have the recipe layout, or holds a secret.
    """
    secrets = [
        f"{where}: keep keys and passwords in environment variables"
        for where in _find_secrets(content)
    ]
    if secrets:
        raise RecipeError(name, secrets)
    try:
        return Recipe.model_validate(content)
    except pydantic.ValidationError as error:
        problems = [
            f"{'.'.join(map(str, item['loc'])) or 'file'}: {item['msg']}"
            for item in error.errors(include_url=False, include_input=False)
        ]
        raise RecipeError(name, problems) from None


def check_recipe(recipe: Recipe) -> None:
    """Check that every part exists and gets what it needs, before any download.

    Raises
    ------
    RecipeError
        If a part is unknown, or something it needs is not provided.
    """
    problems: list[str] = []
    available: dict[str, tuple[SourceInfo, set[str]] | None] = {}
    for name, entry in recipe.data.items():
        available[name] = _check_data(f"data.{name}", entry, problems)
    for number, page in enumerate(recipe.pages, start=1):
        for step in page.views:
            _check_view(f"page {number}, {step.name}", step, available, problems)
    problems += [
        f"outputs: {_unknown(OUTPUTS.get, name)}"
        for name in recipe.outputs
        if name not in OUTPUTS
    ]
    if problems:
        raise RecipeError(recipe.title, problems)


def _check_data(
    where: str, entry: DataEntry, problems: list[str]
) -> tuple[SourceInfo, set[str]] | None:
    """Return the source and all its variables, or None if they are unknown."""
    if entry.source not in SOURCES:
        problems.append(f"{where}: {_unknown(SOURCES.get, entry.source)}")
        return None
    info = SOURCES.get(entry.source)().describe()
    problems += [
        f"{where}: {entry.source} does not have {name!r}"
        for name in entry.variables
        if name not in info.variables
    ]
    have = set(entry.variables)
    for step in entry.transforms:
        transform: Transform | None = _build(TRANSFORMS, where, step, problems)
        if transform is None:
            return None
        problems += [
            f"{where}: {step.name} needs {need}"
            for need in missing(transform.needs, have)
        ]
        have |= transform.provides
    return info, have


def _check_view(
    where: str,
    step: Step,
    available: Mapping[str, tuple[SourceInfo, set[str]] | None],
    problems: list[str],
) -> None:
    settings = dict(step.settings)
    data = settings.pop("data", None)
    if not isinstance(data, list | dict) or not data:
        problems.append(f"{where}: list the datasets to draw under 'data'")
        return
    # A list gives every dataset the same job. A mapping gives each a role.
    roles = data if isinstance(data, dict) else {name: name for name in data}
    view: View | None = _build(
        VIEWS, where, Step.model_validate({step.name: settings}), problems
    )
    if view is None:
        return
    needs = view.needs
    if isinstance(needs, Mapping) and set(needs) != set(roles):
        problems.append(f"{where}: 'data' must name {', '.join(sorted(needs))}")
        return
    for role, name in roles.items():
        if name not in available:
            problems.append(f"{where}: there is no data called {name!r}")
            continue
        found = available[name]
        if found is None:  # Already reported under its own heading.
            continue
        info, have = found
        role_needs: Needs = needs[role] if isinstance(needs, Mapping) else needs
        problems += [
            f"{where}: {name} does not provide {need}"
            for need in missing(role_needs, have)
        ]
        if view.needs_members and info.members < 2:
            problems.append(f"{where}: {name} is not an ensemble")


def _build(registry: Any, where: str, step: Step, problems: list[str]) -> Any:
    """Make a transform or view, or report why it cannot be made."""
    if step.name not in registry:
        problems.append(f"{where}: {_unknown(registry.get, step.name)}")
        return None
    try:
        return registry.get(step.name)(**step.settings)
    except (TypeError, ValueError) as error:
        problems.append(f"{where}: the settings for {step.name} are wrong: {error}")
        return None


def _unknown(get: Any, name: str) -> str:
    try:
        get(name)
    except RegistryError as error:
        return str(error)
    return ""


def _find_secrets(content: object, where: str = "") -> Iterator[str]:
    if isinstance(content, Mapping):
        for key, value in content.items():
            path = f"{where}.{key}".lstrip(".")
            if _SECRET.search(str(key)):
                yield path
            yield from _find_secrets(value, path)
    elif isinstance(content, list):
        for number, value in enumerate(content):
            yield from _find_secrets(value, f"{where}.{number}")
