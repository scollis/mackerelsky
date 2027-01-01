from __future__ import annotations

import copy
import datetime as dt
from typing import TYPE_CHECKING, Any

import pytest
import yaml

from mackerelsky.core.errors import RecipeError
from mackerelsky.core.interfaces import (
    OUTPUTS,
    SOURCES,
    TRANSFORMS,
    VIEWS,
    Needs,
    SourceInfo,
)
from mackerelsky.core.recipe import check_recipe, load_recipe, parse_recipe
from mackerelsky.recipes import find_recipe

if TYPE_CHECKING:
    from collections.abc import Callable, Mapping
    from pathlib import Path

EXAMPLE = find_recipe("snow_chances_14day")


def make_source(variables: str, members: int) -> Callable[[], Any]:
    class FakeSource:
        def describe(self) -> SourceInfo:
            return SourceInfo(
                title="Fake",
                kind="forecast",
                variables=frozenset(variables.split()),
                credit="",
                license="",
                members=members,
            )

    return FakeSource


class FakeSnowfall:
    needs: Needs = frozenset(
        {"precipitation", frozenset({"frozen_fraction", "precipitation_type"})}
    )
    provides = frozenset({"snowfall"})

    def __init__(self, *, snow_ratio: float) -> None:
        self.snow_ratio = snow_ratio


class FakeSeries:
    needs: Needs = frozenset({"temperature_2m"})
    needs_members = False


class FakeEnsemble:
    needs_members = True

    def __init__(self, *, variable: str, thresholds_cm: tuple[float, ...] = ()) -> None:
        self.needs: Needs = frozenset({variable})
        self.thresholds_cm = thresholds_cm


class FakeOverlay:
    needs: Mapping[str, Needs] = {
        "field": frozenset({"snowfall"}),
        "stations": frozenset({"temperature_2m"}),
    }
    needs_members = False


PARTS: list[tuple[Any, str, Any]] = [
    (
        SOURCES,
        "dynamical.hrrr_48h",
        make_source("snowfall temperature_2m wind_gust", 1),
    ),
    (
        SOURCES,
        "dynamical.gefs_35day",
        make_source("precipitation frozen_fraction temperature_2m", 31),
    ),
    (
        SOURCES,
        "dynamical.ecmwf_ens_15day",
        make_source("precipitation precipitation_type temperature_2m", 51),
    ),
    (TRANSFORMS, "snowfall_from_precipitation", FakeSnowfall),
    (VIEWS, "point_timeseries", FakeSeries),
    (VIEWS, "ensemble_heatmap", FakeEnsemble),
    (VIEWS, "exceedance_probability", FakeEnsemble),
    (VIEWS, "overlay", FakeOverlay),
    (OUTPUTS, "pdf", object),
]


@pytest.fixture
def _parts(monkeypatch: pytest.MonkeyPatch) -> None:
    for registry in (SOURCES, TRANSFORMS, VIEWS, OUTPUTS):
        monkeypatch.setattr(registry, "_items", {})
    for registry, name, item in PARTS:
        registry.add(name, item)


@pytest.fixture
def content() -> dict[str, Any]:
    loaded: dict[str, Any] = yaml.safe_load(EXAMPLE.read_text(encoding="utf-8"))
    return copy.deepcopy(loaded)


def layout_problems(content: object) -> str:
    with pytest.raises(RecipeError) as error:
        parse_recipe(content)
    return "\n".join(error.value.problems)


def check_problems(content: object) -> str:
    recipe = parse_recipe(content)
    with pytest.raises(RecipeError) as error:
        check_recipe(recipe)
    return "\n".join(error.value.problems)


@pytest.mark.usefixtures("_parts")
def test_example_from_the_design_passes() -> None:
    recipe = load_recipe(EXAMPLE)
    check_recipe(recipe)
    assert recipe.data["gefs"].transforms[0].settings == {"snow_ratio": 15}
    assert recipe.data["hrrr"].run == "latest"


def test_exact_run(content: dict[str, Any]) -> None:
    content["data"]["gefs"]["run"] = "2026-12-31T00:00Z"
    run = parse_recipe(content).data["gefs"].run
    assert run == dt.datetime(2026, 12, 31, tzinfo=dt.UTC)


def test_layout_problems_name_the_place(content: dict[str, Any]) -> None:
    content["place"]["latitude"] = 139
    content["data"]["gefs"]["hours"] = 0
    content["colour"] = "blue"
    found = layout_problems(content)
    assert "place.point.latitude" in found
    assert "data.gefs.hours" in found
    assert "colour" in found


@pytest.mark.parametrize("bad", [None, "text", [], {"schema": 2}])
def test_not_a_recipe(bad: object) -> None:
    assert layout_problems(bad)


def test_invalid_yaml(tmp_path: Path) -> None:
    path = tmp_path / "broken.yml"
    path.write_text("title: [", encoding="utf-8")
    with pytest.raises(RecipeError, match=r"broken\.yml"):
        load_recipe(path)


@pytest.mark.parametrize(
    "key", ["api_key", "applicationKey", "key", "password", "Token"]
)
def test_secrets_are_refused(content: dict[str, Any], key: str) -> None:
    content["pages"][0]["views"][0]["point_timeseries"][key] = "abc123"
    found = layout_problems(content)
    assert f"point_timeseries.{key}" in found
    assert "abc123" not in found


@pytest.mark.usefixtures("_parts")
def test_unknown_parts(content: dict[str, Any]) -> None:
    content["data"]["hrrr"]["source"] = "dynamical.hrrr_48"
    content["data"]["gefs"]["transforms"] = ["melt"]
    content["pages"][0]["views"] = [{"heatmap": {"data": ["ens"]}}]
    content["outputs"] = ["pfd"]
    found = check_problems(content)
    assert "did you mean 'dynamical.hrrr_48h'" in found
    assert "no transform called 'melt'" in found
    assert "no view called 'heatmap'" in found
    assert "did you mean 'pdf'" in found


@pytest.mark.usefixtures("_parts")
def test_missing_variables_are_named(content: dict[str, Any]) -> None:
    content["data"]["hrrr"]["variables"] = ["snowfall", "cloud_base"]
    content["data"]["gefs"]["variables"] = ["precipitation"]
    content["data"]["ens"]["transforms"] = []
    found = check_problems(content)
    assert "does not have 'cloud_base'" in found
    assert "needs frozen_fraction or precipitation_type" in found
    assert "ens does not provide snowfall" in found
    assert "hrrr does not provide temperature_2m" in found


@pytest.mark.usefixtures("_parts")
def test_required_setting(content: dict[str, Any]) -> None:
    content["data"]["gefs"]["transforms"] = ["snowfall_from_precipitation"]
    assert "snow_ratio" in check_problems(content)


@pytest.mark.usefixtures("_parts")
def test_ensemble_view_refuses_a_single_run(content: dict[str, Any]) -> None:
    settings = {"data": ["hrrr", "radar"], "variable": "snowfall"}
    content["pages"][0]["views"] = [{"ensemble_heatmap": settings}]
    found = check_problems(content)
    assert "hrrr is not an ensemble" in found
    assert "no data called 'radar'" in found


@pytest.mark.usefixtures("_parts")
def test_view_can_give_each_dataset_a_role(content: dict[str, Any]) -> None:
    good = {"overlay": {"data": {"field": "gefs", "stations": "hrrr"}}}
    content["pages"][0]["views"] = [good]
    check_recipe(parse_recipe(content))
    content["pages"][0]["views"] = [{"overlay": {"data": ["gefs"]}}, "overlay"]
    found = check_problems(content)
    assert "'data' must name field, stations" in found
    assert "list the datasets" in found
