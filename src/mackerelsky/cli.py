"""The ``mackerelsky`` command."""

from __future__ import annotations

import argparse
import datetime as dt
import logging
import re
import sys
from pathlib import Path
from typing import TYPE_CHECKING, Any

import yaml

from .core.errors import MackerelskyError, RecipeError
from .core.recipe import Recipe, load_recipe, parse_recipe
from .recipes import find_recipe, packaged_recipes
from .reports import build_report, write_report

if TYPE_CHECKING:
    from collections.abc import Mapping, Sequence


def main(arguments: Sequence[str] | None = None) -> int:
    """Run the command and return its exit status."""
    options = _parser().parse_args(arguments)
    logging.basicConfig(level=logging.INFO if options.verbose else logging.ERROR)
    try:
        if options.command == "recipes":
            for name, path in packaged_recipes().items():
                print(f"{name}: {load_recipe(path).title}")
            return 0
        return _run(options)
    except MackerelskyError as error:
        print(f"Error: {error}", file=sys.stderr)
        return 1


def change_recipe(
    recipe: Recipe,
    *,
    place: Mapping[str, Any] | None = None,
    runs: Mapping[str, str] | None = None,
    settings: Mapping[str, Any] | None = None,
) -> Recipe:
    """Return a recipe with some of its values replaced.

    Parameters
    ----------
    recipe
        The recipe to start from. It is not changed.
    place
        A new place, in the layout of a recipe file.
    runs
        An exact model run for some of the datasets.
    settings
        New values for settings of transforms and views. Each one is replaced
        wherever the recipe already sets it.

    Raises
    ------
    RecipeError
        If the recipe has no such dataset or setting, or a value is wrong.
    """
    content = recipe.to_yaml()
    problems = []
    if place:
        content["place"] = dict(place)
    for name, run in (runs or {}).items():
        if name in content["data"]:
            content["data"][name]["run"] = run
        else:
            problems.append(f"there is no data called {name!r}")
    steps = [
        step
        for part in (*content["data"].values(), *content["pages"])
        for step in (*part.get("transforms", ()), *part.get("views", ()))
        if isinstance(step, dict)
    ]
    for name, value in (settings or {}).items():
        places = [step for [step] in (s.values() for s in steps) if name in step]
        if not places or name == "data":
            problems.append(f"no step has a setting called {name!r}")
        for step in places:
            step[name] = value
    if problems:
        raise RecipeError(recipe.title, problems)
    return parse_recipe(content, name=recipe.title)


def _run(options: argparse.Namespace) -> int:
    path = find_recipe(options.recipe)
    place = None
    if options.place:
        name, latitude, longitude, timezone = options.place
        place = {
            "type": "point",
            "name": name,
            "latitude": latitude,
            "longitude": longitude,
            "timezone": timezone,
        }
    recipe = change_recipe(
        load_recipe(path),
        place=place,
        runs=dict(options.run),
        settings={name: yaml.safe_load(value) for name, value in options.set},
    )
    report = build_report(recipe, options.as_of, as_of=options.as_of is not None)
    for name, reason in report.missing.items():
        print(f"Warning: {name} is missing. {reason}", file=sys.stderr)
    # A saved copy of a recipe already has a place and a time in its name.
    name = re.sub(r"_[a-z0-9-]+_\d{8}T\d{4}Z(_\d+)?$", "", path.stem)
    for file in write_report(report, options.output, name):
        print(file)
    return 0


def _pair(text: str) -> tuple[str, str]:
    name, equals, value = text.partition("=")
    if not (name and equals and value):
        msg = f"write this as name=value, not {text!r}"
        raise argparse.ArgumentTypeError(msg)
    return name, value


def _time(text: str) -> dt.datetime:
    try:
        time = dt.datetime.fromisoformat(text)
    except ValueError:
        msg = f"{text!r} is not a time such as 2026-12-30T15:00Z"
        raise argparse.ArgumentTypeError(msg) from None
    if time.tzinfo is None:
        msg = f"{text!r} needs a time zone, such as Z for UTC"
        raise argparse.ArgumentTypeError(msg)
    if time > dt.datetime.now(dt.UTC):
        msg = f"{text!r} is in the future"
        raise argparse.ArgumentTypeError(msg)
    return time


def _parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="mackerelsky", description="Make forecast reports from YAML recipes."
    )
    commands = parser.add_subparsers(dest="command", required=True)
    listing = commands.add_parser("recipes", help="list the packaged recipes")
    run = commands.add_parser("run", help="make a report")
    for command in (listing, run):
        command.add_argument(
            "-v", "--verbose", action="store_true", help="say more about problems"
        )
    run.add_argument("recipe", help="a recipe file, or the name of a packaged one")
    run.add_argument(
        "-o",
        "--output",
        type=Path,
        default=Path(),
        metavar="FOLDER",
        help="where to write the report (default: the current folder)",
    )
    run.add_argument(
        "--place",
        nargs=4,
        metavar=("NAME", "LATITUDE", "LONGITUDE", "TIMEZONE"),
        help="use this point, such as 'Denver' 39.74 -104.99 America/Denver",
    )
    run.add_argument(
        "--set",
        type=_pair,
        action="append",
        default=[],
        metavar="SETTING=VALUE",
        help="replace a setting everywhere in the recipe, such as snow_ratio=20",
    )
    run.add_argument(
        "--run",
        type=_pair,
        action="append",
        default=[],
        metavar="DATA=TIME",
        help="use an exact model run, such as gefs=2026-12-31T00:00Z",
    )
    run.add_argument(
        "--as-of",
        type=_time,
        metavar="TIME",
        help="make the report as it would have been at this past time",
    )
    return parser
