from __future__ import annotations

import dataclasses
import datetime as dt
from typing import TYPE_CHECKING, Any

import numpy as np
import pytest
import yaml
from matplotlib.figure import Figure

from mackerelsky import cli
from mackerelsky.core.errors import MackerelskyError, RecipeError
from mackerelsky.core.interfaces import (
    OUTPUTS,
    SOURCES,
    TRANSFORMS,
    VIEWS,
    Page,
    Request,
    SourceInfo,
    Style,
)
from mackerelsky.core.places import Point
from mackerelsky.core.recipe import check_recipe, load_recipe, parse_recipe
from mackerelsky.recipes import find_recipe, packaged_recipes
from mackerelsky.reports import build_report, write_report
from mackerelsky.reports.pdf import Pdf

if TYPE_CHECKING:
    from collections.abc import Iterator, Mapping, Sequence
    from pathlib import Path

    import xarray as xr

NOW = dt.datetime(2026, 12, 31, 6, tzinfo=dt.UTC)
RUN = dt.datetime(2026, 12, 31, tzinfo=dt.UTC)


class Outside:
    """A source as another package would write it, with one run."""

    requests: list[Request]
    ds: xr.Dataset

    def describe(self) -> SourceInfo:
        return SourceInfo(
            title="Outside",
            kind="forecast",
            variables=frozenset({"snowfall", "temperature_2m"}),
            credit="Somebody",
            license="CC0",
            members=3,
        )

    def runs(self, now: dt.datetime) -> Sequence[dt.datetime]:
        del now
        return [RUN]

    def is_ready(self, run: dt.datetime, request: Request) -> bool:
        del request
        return run == RUN

    def open(self, request: Request) -> xr.Dataset:
        self.requests.append(request)
        return self.ds[sorted(request.variables)]


class Broken(Outside):
    def runs(self, now: dt.datetime) -> Sequence[dt.datetime]:
        del now
        msg = "the network is down"
        raise OSError(msg)


class Coldest:
    """A view as another package would write it."""

    needs = frozenset({"temperature_2m"})
    needs_members = False

    def render(self, data: Mapping[str, xr.Dataset], style: Style) -> Figure:
        figure = Figure(figsize=style.figure_size)
        lowest = [float(ds["temperature_2m"].min()) for ds in data.values()]
        figure.subplots().bar(list(data), lowest)
        figure.legend(["Lowest"], loc="outside upper left")
        return figure


@pytest.fixture(autouse=True)
def _outside(point: xr.Dataset) -> Iterator[None]:
    Outside.requests = []
    # The first step has no length, as sources leave it out.
    Outside.ds = point.isel(lead_time=slice(1, None))
    SOURCES.add("outside", Outside)
    SOURCES.add("broken", Broken)
    VIEWS.add("coldest", Coldest)
    yield
    SOURCES.remove("outside")
    SOURCES.remove("broken")
    VIEWS.remove("coldest")


def content(**data: dict[str, Any]) -> dict[str, Any]:
    entry = {"hours": 12, "variables": ["snowfall", "temperature_2m"]}
    return {
        "schema": 1,
        "title": "Test",
        "place": {
            "type": "point",
            "name": "Leadville, CO",
            "latitude": 39.22,
            "longitude": -106.32,
            "timezone": "America/Denver",
        },
        "data": {name: {**entry, **extra} for name, extra in data.items()},
        "pages": [
            {
                "title": "All",
                "views": [
                    {"coldest": {"data": list(data)}},
                    {"ensemble_heatmap": {"data": list(data)}},
                ],
            }
        ],
        "outputs": ["pdf"],
    }


GOOD = {"source": "outside"}
BAD = {"source": "broken"}


def test_parts_from_outside_make_a_report(tmp_path: Path) -> None:
    report = build_report(parse_recipe(content(good=GOOD)), NOW)
    [page] = report.pages
    assert len(page.figures) == 2
    [request] = Outside.requests
    assert (request.start, request.end, request.run) == (
        NOW,
        NOW + dt.timedelta(hours=12),
        RUN,
    )
    # The credit comes from the data, and 18 UTC is 11:00 in Leadville.
    assert page.notes == (
        (
            "synthetic: run of 2026-12-31 00:00 UTC, 6 hours old, "
            "drawn to 2026-12-31 11:00 MST. Made for tests, none."
        ),
    )

    pdf, copy = write_report(report, tmp_path / "new", "test")
    assert pdf.name == "test_leadville-co_20261231T0600Z.pdf"
    assert pdf.read_bytes().startswith(b"%PDF")
    assert pdf.read_bytes().count(b"/Type /Page ") == 2
    assert load_recipe(copy) == report.recipe
    assert report.recipe.data["good"].run == RUN
    assert "--as-of 2026-12-31T06:00:00Z" in copy.read_text(encoding="utf-8")
    again = write_report(report, tmp_path / "new", "test")
    assert again[1].name == "test_leadville-co_20261231T0600Z_2.yml"


def test_missing_data_is_named_and_the_rest_is_drawn(tmp_path: Path) -> None:
    report = build_report(parse_recipe(content(good=GOOD, bad=BAD)), NOW)
    assert report.missing == {"bad": "the network is down"}
    [page] = report.pages
    assert len(page.figures) == 2
    assert page.notes[-1] == "MISSING: bad. the network is down"
    _, copy = write_report(report, tmp_path, "test")
    assert "# bad was missing" in copy.read_text(encoding="utf-8")
    assert load_recipe(copy).data["bad"].run == "latest"


def test_page_without_any_data_still_says_so() -> None:
    recipe = content(good=GOOD, bad=BAD)
    recipe["pages"].append({"title": "Gone", "views": [{"coldest": {"data": ["bad"]}}]})
    report = build_report(parse_recipe(recipe), NOW)
    assert report.pages[1].figures == ()
    assert report.pages[1].notes == ("MISSING: bad. the network is down",)


@pytest.mark.parametrize(
    "extra", [{"required": True}, {"run": "2026-12-30T00:00Z"}], ids=str
)
def test_required_data_and_exact_runs_stop_the_report(extra: dict[str, Any]) -> None:
    source = BAD if "required" in extra else GOOD
    recipe = parse_recipe(content(good=GOOD, other={**source, **extra}))
    with pytest.raises(MackerelskyError, match=r"^other: "):
        build_report(recipe, NOW)


def test_nothing_to_draw() -> None:
    with pytest.raises(MackerelskyError, match="bad: the network is down"):
        build_report(parse_recipe(content(bad=BAD)), NOW)


def test_impossible_recipe_downloads_nothing() -> None:
    recipe = content(good=GOOD)
    recipe["pages"][0]["views"].append({"no_such_view": {"data": ["good"]}})
    with pytest.raises(RecipeError, match="no_such_view"):
        build_report(parse_recipe(recipe), NOW)
    assert not Outside.requests


def test_observations_look_back(
    monkeypatch: pytest.MonkeyPatch, observation: xr.Dataset
) -> None:
    info = dataclasses.replace(Outside().describe(), kind="observation")
    monkeypatch.setattr(Outside, "describe", lambda _: info)
    monkeypatch.setattr(Outside, "ds", observation)
    recipe = content(good={**GOOD, "variables": ["temperature_2m"]})
    recipe["pages"][0]["views"].pop()
    report = build_report(parse_recipe(recipe), NOW)
    [request] = Outside.requests
    assert (request.start, request.end) == (NOW - dt.timedelta(hours=12), NOW)
    assert report.pages[0].notes == ("synthetic. Made for tests, none.",)


def test_notes_name_the_snow_ratio(
    monkeypatch: pytest.MonkeyPatch, point: xr.Dataset
) -> None:
    ds = Outside.ds.rename(snowfall="precipitation")
    ds["precipitation"].attrs["units"] = "kg m-2"
    ds["frozen_fraction"] = ds["precipitation"] * 0 + 1
    ds["frozen_fraction"].attrs["units"] = "1"
    names = ["precipitation", "frozen_fraction", "temperature_2m"]
    info = dataclasses.replace(Outside().describe(), variables=frozenset(names))
    monkeypatch.setattr(Outside, "describe", lambda _: info)
    monkeypatch.setattr(Outside, "ds", ds)
    step = {"snowfall_from_precipitation": {"snow_ratio": 20}}
    recipe = content(good={**GOOD, "variables": names, "transforms": [step]})
    report = build_report(parse_recipe(recipe), NOW)
    assert "snow ratio of 20" in report.pages[0].notes[1]
    np.testing.assert_allclose(report.data["good"]["snowfall"], 0.01 * 20 / 1000)
    assert "snowfall" in point


def test_pdf_keeps_every_note(tmp_path: Path) -> None:
    figure = Figure(figsize=(10, 5.5), layout="constrained")
    figure.subplots()
    notes = tuple(f"Note {number}. " + "word " * 60 for number in range(20))
    path = Pdf().write(
        [Page(title="T", figures=(figure,), notes=notes)], tmp_path / "a"
    )
    assert path.read_bytes().startswith(b"%PDF")
    lowest = min(text.get_window_extent().y0 for text in figure.texts) / figure.dpi
    page = next(part for part in path.read_bytes().split(b"/MediaBox [")[1:] if part)
    height = float(page.split(b"]")[0].split()[3]) / 72
    # The figure, its heading and the margins fit above the lowest note.
    assert height > 5.5 - lowest + 0.9


def test_packaged_recipes_are_possible() -> None:
    assert "snow_chances_14day" in packaged_recipes()
    for path in packaged_recipes().values():
        check_recipe(load_recipe(path))


def test_find_recipe(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    packaged = packaged_recipes()["snow_chances_14day"]
    monkeypatch.chdir(tmp_path)
    assert find_recipe("snow_chances_14day.yml") == packaged
    own = tmp_path / "snow_chances_14day.yml"
    own.write_text("", encoding="utf-8")
    assert find_recipe("snow_chances_14day.yml").resolve() == own.resolve()
    with pytest.raises(MackerelskyError, match="did you mean 'snow_chances_14day'"):
        find_recipe("snow_chance_14day")


def test_change_recipe() -> None:
    recipe = load_recipe(find_recipe("snow_chances_14day"))
    place = Point(name="Denver", latitude=39.74, longitude=-104.99)
    changed = cli.change_recipe(
        recipe,
        place=place.model_dump(),
        runs={"gefs": "2026-12-31T00:00Z"},
        settings={"snow_ratio": 25, "thresholds_cm": [1, 2]},
    )
    assert changed.place == place
    assert changed.data["gefs"].run == RUN
    for name in ("gefs", "ens"):
        assert changed.data[name].transforms[0].settings["snow_ratio"] == 25
    assert changed.pages[1].views[1].settings["thresholds_cm"] == [1, 2]
    assert recipe.data["ens"].transforms[0].settings["snow_ratio"] == 15
    with pytest.raises(RecipeError) as error:
        cli.change_recipe(recipe, runs={"gfs": "latest"}, settings={"snow_ration": 1})
    assert len(error.value.problems) == 2


def test_command_makes_a_report(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    path = tmp_path / "mine.yml"
    path.write_text(yaml.safe_dump(content(good=GOOD, bad=BAD)), encoding="utf-8")
    place = ["--place", "Somewhere", "39.22", "-106.32", "UTC"]
    arguments = ["run", str(path), "-o", str(tmp_path), "--as-of", "2026-12-31T06:00Z"]
    assert cli.main([*arguments, *place, "--set", "variable=snowfall"]) == 1
    assert "no step has a setting called 'variable'" in capsys.readouterr().err
    assert cli.main([*arguments, *place, "--run", f"good={RUN.isoformat()}"]) == 0
    printed = capsys.readouterr()
    assert "bad is missing. the network is down" in printed.err
    copy = printed.out.splitlines()[1]
    assert copy.endswith("mine_somewhere_20261231T0600Z.yml")
    # The saved copy makes the same report again, without a longer name.
    assert cli.main(["run", copy, *arguments[2:]]) == 0
    assert "mine_somewhere_20261231T0600Z_2.pdf" in capsys.readouterr().out


def test_command_lists_recipes(capsys: pytest.CaptureFixture[str]) -> None:
    assert cli.main(["recipes"]) == 0
    assert "snow_chances_14day: Snow chances" in capsys.readouterr().out


@pytest.mark.parametrize(
    ("option", "value", "message"),
    [
        ("--as-of", "yesterday", "is not a time"),
        ("--as-of", "2026-12-30T15:00", "needs a time zone"),
        ("--as-of", "2999-01-01T00:00Z", "in the future"),
        ("--run", "gefs", "name=value"),
    ],
)
def test_wrong_options(
    option: str, value: str, message: str, capsys: pytest.CaptureFixture[str]
) -> None:
    with pytest.raises(SystemExit):
        cli.main(["run", "snow_chances_14day", option, value])
    assert message in capsys.readouterr().err


def test_every_builtin_part_is_registered() -> None:
    assert "pdf" in OUTPUTS
    assert "snowfall_from_precipitation" in TRANSFORMS
