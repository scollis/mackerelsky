"""Building a report: fetch the data, derive fields, draw and write."""

from __future__ import annotations

import dataclasses
import datetime as dt
import logging
import re
from typing import TYPE_CHECKING, Any
from zoneinfo import ZoneInfo

import numpy as np
import yaml

from ..core.errors import MackerelskyError
from ..core.interfaces import OUTPUTS, SOURCES, TRANSFORMS, VIEWS, Page, Request, Style
from ..core.model import check_dataset
from ..core.recipe import Recipe, check_recipe
from ..core.runs import choose_run

if TYPE_CHECKING:
    from collections.abc import Mapping
    from pathlib import Path

    import xarray as xr
    from matplotlib.figure import Figure

    from ..core.recipe import DataEntry, Step

logger = logging.getLogger(__name__)


@dataclasses.dataclass(frozen=True, kw_only=True)
class Report:
    """A finished report, ready to be written.

    Parameters
    ----------
    recipe
        The recipe, with the exact model runs that were used filled in.
    now
        The report time.
    data
        The datasets that were drawn, by their name in the recipe.
    missing
        Why each of the other datasets is missing.
    pages
        The pages, in order.
    """

    recipe: Recipe
    now: dt.datetime
    data: Mapping[str, xr.Dataset]
    missing: Mapping[str, str]
    pages: tuple[Page, ...]


def build_report(
    recipe: Recipe, now: dt.datetime | None = None, *, as_of: bool = False
) -> Report:
    """Fetch and draw everything in a recipe.

    A dataset that cannot be fetched is left out and named in the notes, unless
    the recipe marks it as required or asks for an exact run.

    Parameters
    ----------
    recipe
        What to make.
    now
        The report time. Forecasts start here. Defaults to the current time.
    as_of
        ``now`` is in the past, so use only what was published by then.

    Raises
    ------
    RecipeError
        If the recipe asks for something impossible. This is checked before
        anything is downloaded.
    MackerelskyError
        If required data is missing, or there is nothing to draw.
    """
    check_recipe(recipe)
    now = now or dt.datetime.now(dt.UTC)
    data: dict[str, xr.Dataset] = {}
    missing: dict[str, str] = {}
    for name, entry in recipe.data.items():
        try:
            data[name] = _fetch(recipe, entry, now, as_of=as_of)
        except Exception as error:  # pylint: disable=broad-exception-caught
            # Each source can fail in its own way, such as a dropped connection.
            if entry.required or entry.run != "latest":
                msg = f"{name}: {error}"
                raise MackerelskyError(msg) from error
            logger.warning("%s is missing", name, exc_info=error)
            missing[name] = str(error) or type(error).__name__
    if not data:
        reasons = "; ".join(f"{name}: {why}" for name, why in missing.items())
        msg = f"None of the data could be fetched. {reasons}"
        raise MackerelskyError(msg)

    style = Style(timezone=recipe.place.timezone)
    pages = []
    for page in recipe.pages:
        figures: list[Figure] = []
        names: dict[str, None] = {}
        for step in page.views:
            roles = _roles(step)
            names |= dict.fromkeys(roles.values())
            figure = _draw(step, roles, data, style)
            if figure is not None:
                figures.append(figure)
        notes = [
            note
            for name in names
            for note in _notes(name, data, missing, now, style.timezone)
        ]
        pages.append(Page(title=page.title, figures=tuple(figures), notes=tuple(notes)))
    return Report(
        recipe=_with_runs(recipe, data),
        now=now,
        data=data,
        missing=missing,
        pages=tuple(pages),
    )


def write_report(report: Report, folder: Path, name: str) -> list[Path]:
    """Write the report in every format its recipe asks for.

    A copy of the recipe goes beside it, with the exact runs that were used, so
    that the report can be made again.

    Parameters
    ----------
    report
        What to write.
    folder
        Where to write it. It is created if needed.
    name
        The start of the file names. The place and the report time are added,
        and a number if there are such files already.

    Returns
    -------
    list of pathlib.Path
        The files, with the copy of the recipe last.
    """
    folder.mkdir(parents=True, exist_ok=True)
    stamp = f"{report.now.astimezone(dt.UTC):%Y%m%dT%H%MZ}"
    stem = first = f"{name}_{_slug(report.recipe.place.name)}_{stamp}"
    number = 1
    while (folder / f"{stem}.yml").exists():
        number += 1
        stem = f"{first}_{number}"
    heading = f"{report.recipe.title}: {report.recipe.place.name}"
    pages = [
        dataclasses.replace(page, title=f"{heading}\n{page.title}")
        for page in report.pages
    ]
    files = [
        OUTPUTS.get(output)().write(pages, folder / f"{stem}.{output}")
        for output in report.recipe.outputs
    ]
    copy = folder / f"{stem}.yml"
    copy.write_text(_recipe_copy(report, copy.name), encoding="utf-8")
    return [*files, copy]


def _fetch(
    recipe: Recipe, entry: DataEntry, now: dt.datetime, *, as_of: bool
) -> xr.Dataset:
    source = SOURCES.get(entry.source)()
    length = dt.timedelta(hours=entry.hours)
    past = source.describe().kind == "observation"
    request = Request(
        place=recipe.place,
        variables=frozenset(entry.variables),
        start=now - length if past else now,
        end=now if past else now + length,
        run=None if entry.run == "latest" else entry.run,
    )
    max_age = None
    if entry.max_age_hours is not None:
        max_age = dt.timedelta(hours=entry.max_age_hours)
    request = choose_run(source, request, now, max_age=max_age, as_of=as_of)
    ds = check_dataset(source.open(request))
    for step in entry.transforms:
        ds = check_dataset(TRANSFORMS.get(step.name)(**step.settings)(ds))
    return ds


def _roles(step: Step) -> dict[str, str]:
    """Return the datasets that a view draws, by role or by their own name."""
    data = step.settings["data"]
    return dict(data) if isinstance(data, dict) else {name: name for name in data}


def _draw(
    step: Step, roles: Mapping[str, str], data: Mapping[str, xr.Dataset], style: Style
) -> Figure | None:
    """Draw a view from the data there is, or nothing if that is not enough."""
    found = {role: data[name] for role, name in roles.items() if name in data}
    every_role_needed = isinstance(step.settings["data"], dict)
    if not found or (every_role_needed and len(found) < len(roles)):
        return None
    settings = {key: value for key, value in step.settings.items() if key != "data"}
    return VIEWS.get(step.name)(**settings).render(found, style)


def _notes(
    name: str,
    data: Mapping[str, xr.Dataset],
    missing: Mapping[str, str],
    now: dt.datetime,
    timezone: str,
) -> list[str]:
    if name in missing:
        return [f"MISSING: {name}. {missing[name]}"]
    ds = data[name]
    source = ds.attrs["source"]
    about = str(source)
    if "init_time" in ds.coords:
        run = _utc(ds["init_time"].values)
        age = (now - run).total_seconds() / 3600
        about += f": run of {run:%Y-%m-%d %H:%M} UTC, {age:.0f} hours old"
        if "step_end" in ds.coords and ds["step_end"].size:
            last = (ds["init_time"] + ds["step_end"]).values.max()
            end = _utc(last).astimezone(ZoneInfo(timezone))
            about += f", drawn to {end:%Y-%m-%d %H:%M %Z}"
    notes = [f"{about}. {ds.attrs['credit']}, {ds.attrs['license']}."]
    notes += [
        f"{source} {variable}: {ds[variable].attrs['comment']}."
        for variable in ds.data_vars
        if ds[variable].attrs.get("comment")
    ]
    return notes


def _with_runs(recipe: Recipe, data: Mapping[str, xr.Dataset]) -> Recipe:
    entries = {
        name: entry.model_copy(update={"run": _utc(data[name]["init_time"].values)})
        if name in data and "init_time" in data[name].coords
        else entry
        for name, entry in recipe.data.items()
    }
    return recipe.model_copy(update={"data": entries})


def _recipe_copy(report: Report, name: str) -> str:
    time = f"{report.now.astimezone(dt.UTC):%Y-%m-%dT%H:%M:%SZ}"
    lines = [f"Made by MackerelSky at {time}. To make this report again:"]
    lines.append(f"  mackerelsky run {name} --as-of {time}")
    for key, ds in report.data.items():
        if "dataset_version" in ds.attrs:
            lines.append(f"{key} dataset version: {ds.attrs['dataset_version']}")
    lines += [f"{key} was missing" for key in report.missing]
    header = "".join(f"# {line}\n" for line in lines)
    return header + yaml.safe_dump(
        report.recipe.to_yaml(), sort_keys=False, allow_unicode=True
    )


def _utc(time: Any) -> dt.datetime:
    seconds = (time - np.datetime64(0, "s")) / np.timedelta64(1, "s")
    return dt.datetime.fromtimestamp(float(seconds), dt.UTC)


def _slug(text: str) -> str:
    return re.sub(r"[^a-z0-9]+", "-", text.lower()).strip("-") or "place"
