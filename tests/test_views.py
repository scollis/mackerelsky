from __future__ import annotations

from typing import TYPE_CHECKING, Any

import numpy as np
import pytest
from matplotlib import dates as mdates
from matplotlib.figure import Figure

import mackerelsky.views  # noqa: F401  Registers the views.
from mackerelsky.core.amounts import running_total, totals_between
from mackerelsky.core.errors import MackerelskyError
from mackerelsky.core.interfaces import VIEWS, Style
from mackerelsky.views import display

if TYPE_CHECKING:
    from pathlib import Path

    import xarray as xr
    from matplotlib.lines import Line2D

STYLE = Style(timezone="America/Denver")
START = np.datetime64("2026-12-31T00:00", "ns")
SERIES = {"variables": ["snowfall", "temperature_2m"]}
CASES: list[tuple[str, dict[str, Any]]] = [
    ("point_timeseries", SERIES),
    ("ensemble_heatmap", {}),
    ("exceedance_probability", {"thresholds_cm": [5, 1]}),
]


def hours(*values: float) -> np.ndarray:
    return START + np.array(values) * np.timedelta64(1, "h")


def drawn(line: Line2D) -> np.ndarray:
    return np.asarray(line.get_ydata(), dtype=float)


@pytest.fixture
def steps(point: xr.Dataset) -> xr.Dataset:
    """Members that get 0, 1 and 2 cm in each of the four real steps."""
    ds = point.isel(lead_time=slice(1, None)).copy(deep=True)
    ds["snowfall"][:] = np.array([0.0, 0.01, 0.02])[:, None]
    return ds


def test_running_total(steps: xr.Dataset) -> None:
    total = running_total(steps, "snowfall")
    assert total.attrs["units"] == "m"
    assert (total["time"].values == hours(0, 3, 6, 12, 18)).all()
    np.testing.assert_allclose(total.sel(member=2), [0, 0.02, 0.04, 0.06, 0.08])
    steps["snowfall"][2, 1] = np.nan
    total = running_total(steps, "snowfall")
    assert total.isnull().sel(member=2).values.tolist() == [False, False] + [True] * 3


def test_totals_between_share_out_steps(steps: xr.Dataset) -> None:
    # 07:00 UTC cuts the step from 06:00 to 12:00 after one of its six hours.
    totals = totals_between(steps, "snowfall", hours(0, 7, 18))
    np.testing.assert_allclose(totals.sel(member=1), [0.02 + 0.01 / 6, 0.02 - 0.01 / 6])
    steps["snowfall"][1, 0] = np.nan
    totals = totals_between(steps, "snowfall", hours(0, 7, 18))
    assert totals.isnull().sel(member=1).values.tolist() == [True, False]


def test_local_days_follow_the_clock_change() -> None:
    edges = display.local_days(
        np.datetime64("2026-10-31T12:00", "ns"),
        np.datetime64("2026-11-02T12:00", "ns"),
        "America/Denver",
    )
    assert edges.astype("datetime64[h]").astype(str).tolist() == [
        "2026-10-31T12",
        "2026-11-01T06",
        "2026-11-02T07",
        "2026-11-02T12",
    ]


@pytest.mark.parametrize(("name", "settings"), CASES)
def test_every_view_draws(
    name: str, settings: dict[str, Any], steps: xr.Dataset, tmp_path: Path
) -> None:
    before = steps.copy(deep=True)
    view = VIEWS.get(name)(**settings)
    figure = view.render({"one": steps, "two": steps}, STYLE)
    assert isinstance(figure, Figure)
    figure.savefig(tmp_path / "view.png")
    assert steps.identical(before)


@pytest.mark.parametrize(("name", "settings"), CASES)
def test_only_points(name: str, settings: dict[str, Any], area: xr.Dataset) -> None:
    with pytest.raises(MackerelskyError, match="only forecasts at a point"):
        VIEWS.get(name)(**settings).render({"area": area}, STYLE)


def test_timeseries_shows_totals_in_chosen_units(steps: xr.Dataset) -> None:
    single = steps.sel(member=2, drop=True)
    style = Style(units={"snowfall": "in", "temperature_2m": "°F"})
    figure = VIEWS.get("point_timeseries")(**SERIES).render({"a": single}, style)
    snow, temperature = figure.axes
    assert drawn(snow.lines[0])[-1] == pytest.approx(8 / 2.54)
    assert drawn(temperature.lines[0])[0] == pytest.approx(23)
    assert snow.get_title(loc="left") == "Snowfall since the start (in)"
    assert not snow.collections


def test_timeseries_draws_median_and_band(steps: xr.Dataset) -> None:
    figure = VIEWS.get("point_timeseries")(**SERIES).render({"a": steps}, STYLE)
    assert drawn(figure.axes[0].lines[0])[-1] == pytest.approx(4)
    assert len(figure.axes[0].collections) == 1
    texts = [text.get_text() for text in figure.legends[0].get_texts()]
    assert texts == [
        "synthetic, 31 Dec 00:00 UTC run, 3 members",
        "Middle 80% of members",
    ]


def test_heatmap_sorts_members_and_splits_days(steps: xr.Dataset) -> None:
    shuffled = steps.isel(member=[2, 0, 1])
    figure = VIEWS.get("ensemble_heatmap")().render({"a": shuffled}, STYLE)
    values = figure.axes[0].collections[0].get_array()
    assert values is not None
    # Local midnight is 07:00 UTC.
    np.testing.assert_allclose(
        values, np.outer([0, 1, 2], [2 + 1 / 6, 2 - 1 / 6]), atol=1e-9
    )


def test_probability_counts_members(steps: xr.Dataset) -> None:
    view = VIEWS.get("exceedance_probability")(thresholds_cm=[4, 1])
    axes = view.render({"a": steps}, STYLE).axes[0]
    low, high = axes.lines
    np.testing.assert_allclose(drawn(low), [0, 200 / 3, 200 / 3, 200 / 3, 200 / 3])
    # Member 2 gets to exactly 4 cm in two steps, member 1 in four.
    np.testing.assert_allclose(drawn(high), [0, 0, 100 / 3, 100 / 3, 200 / 3])
    assert np.asarray(high.get_xdata())[-1] == mdates.date2num(hours(18)[0])


@pytest.mark.parametrize(
    ("name", "settings", "message"),
    [
        ("point_timeseries", {"variables": ["snow"]}, "unknown variables: snow"),
        ("point_timeseries", {"variables": "snowfall"}, "must be a list"),
        ("ensemble_heatmap", {"variable": "temperature_2m"}, "not an amount"),
        ("exceedance_probability", {}, "give thresholds_cm for snowfall"),
        ("exceedance_probability", {"thresholds_mm": [5]}, "give thresholds_cm"),
        (
            "exceedance_probability",
            {"variable": "precipitation", "thresholds_cm": [5]},
            "give thresholds_mm",
        ),
        ("exceedance_probability", {"thresholds_cm": [0]}, "values above 0"),
        ("exceedance_probability", {"thresholds_cm": [1, 2, 3, 4, 5]}, "one to four"),
    ],
)
def test_wrong_settings(name: str, settings: dict[str, Any], message: str) -> None:
    with pytest.raises(ValueError, match=message):
        VIEWS.get(name)(**settings)


def test_unknown_unit_and_too_many_datasets(steps: xr.Dataset) -> None:
    view = VIEWS.get("point_timeseries")(**SERIES)
    with pytest.raises(MackerelskyError, match="cannot become 'K'"):
        view.render({"a": steps}, Style(units={"snowfall": "K"}))
    with pytest.raises(MackerelskyError, match="3 datasets at most"):
        view.render(dict.fromkeys("abcd", steps), STYLE)
