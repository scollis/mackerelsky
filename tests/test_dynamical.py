from __future__ import annotations

import dataclasses
import datetime as dt
from pathlib import Path

import numpy as np
import pytest
import xarray as xr
import zarr

from mackerelsky.core.errors import MackerelskyError
from mackerelsky.core.interfaces import SOURCES, Request
from mackerelsky.core.places import Area, Point
from mackerelsky.core.runs import choose_run
from mackerelsky.sources.dynamical import (
    PRODUCTS,
    DynamicalSource,
    Opened,
    _nearest_cell,
)
from mackerelsky.testing import check_source

DATA = Path(__file__).parent / "data"
LEADVILLE = Point(name="Leadville airport", latitude=39.22, longitude=-106.32)
NOW = dt.datetime(2026, 12, 31, 20, tzinfo=dt.UTC)
HRRR, GEFS, ENS = PRODUCTS


def open_sample(name: str) -> Opened:
    [source] = [key for key, product in PRODUCTS.items() if product.dataset == name]
    path = DATA / f"{source.removeprefix('dynamical.')}.zarr.zip"
    with zarr.storage.ZipStore(path, mode="r") as store:
        ds = xr.open_zarr(store, consolidated=False, chunks=None).load()
    return Opened(ds, "sample")


def make_source(name: str) -> DynamicalSource:
    return DynamicalSource(PRODUCTS[name], open_sample)


def ask(name: str, hours: float, *variables: str) -> Request:
    return Request(
        place=LEADVILLE,
        variables=frozenset(variables) or PRODUCTS[name].info.variables,
        start=NOW,
        end=NOW + dt.timedelta(hours=hours),
    )


def raw_point(name: str, run: dt.datetime) -> xr.Dataset:
    ds = open_sample(PRODUCTS[name].dataset).dataset
    ds = ds.sel(init_time=np.datetime64(run.replace(tzinfo=None), "ns"))
    return ds.isel(
        {dim: 1 for dim in ("x", "y", "latitude", "longitude") if dim in ds.dims}
    )


@pytest.mark.parametrize(("name", "hours"), [(HRRR, 48), (GEFS, 336), (ENS, 336)])
def test_contract(name: str, hours: float) -> None:
    ds = check_source(make_source(name), ask(name, hours), NOW)
    assert abs(float(ds["latitude"]) - 39.22) < 0.13
    assert abs(float(ds["longitude"]) + 106.32) < 0.13
    assert ds.attrs["dataset_version"] == "sample"


def test_builtin_sources_are_registered() -> None:
    assert set(PRODUCTS) <= set(SOURCES)
    assert SOURCES.get(GEFS)().describe().members == 31


def test_half_filled_gefs_run_depends_on_the_request() -> None:
    source = make_source(GEFS)
    today, yesterday = source.runs(NOW)
    assert today - yesterday == dt.timedelta(days=1)
    assert choose_run(source, ask(GEFS, 336), NOW).run == today
    assert choose_run(source, ask(GEFS, 30 * 24), NOW).run == yesterday


def test_run_that_does_not_exist_is_not_ready() -> None:
    assert not make_source(HRRR).is_ready(NOW, ask(HRRR, 48))


def test_request_past_the_range_is_not_ready() -> None:
    source = make_source(HRRR)
    late = dataclasses.replace(
        ask(HRRR, 48),
        start=NOW + dt.timedelta(days=9),
        end=NOW + dt.timedelta(days=10),
    )
    assert not source.is_ready(source.runs(NOW)[0], late)


def test_short_range_ends_early_without_failing() -> None:
    source = make_source(HRRR)
    request = choose_run(source, ask(HRRR, 72, "temperature_2m"), NOW)
    assert request.run is not None
    last = source.open(request)["valid_time"].values[-1]
    end = request.run + dt.timedelta(hours=48)
    assert last == np.datetime64(end.replace(tzinfo=None), "ns")


@pytest.mark.parametrize("name", [GEFS, ENS])
def test_precipitation_total_matches_the_rates(name: str) -> None:
    # Work the total out hour by hour, across the change from 3 to 6 hour steps.
    source = make_source(name)
    request = choose_run(source, ask(name, 240, "precipitation"), NOW)
    assert request.run is not None
    raw = raw_point(name, request.run)["precipitation_surface"]
    lead = raw["lead_time"].values / np.timedelta64(1, "h")
    begin = (NOW - request.run) / dt.timedelta(hours=1)
    hours = np.arange(begin, begin + 240)
    steps = np.searchsorted(lead, hours + 0.5)
    expected = raw.isel(lead_time=steps).sum("lead_time") * 3600
    total = source.open(request)["precipitation"].sum("lead_time")
    assert float(total.max()) > 0
    np.testing.assert_allclose(total.values, expected.values, rtol=1e-5)


def test_frozen_fraction_has_no_marker_values() -> None:
    source = make_source(GEFS)
    request = choose_run(source, ask(GEFS, 336, "frozen_fraction"), NOW)
    assert request.run is not None
    raw = raw_point(GEFS, request.run)["percent_frozen_precipitation_surface"]
    assert float(raw.min()) < -1
    fraction = source.open(request)["frozen_fraction"]
    assert float(fraction.min()) >= 0
    assert float(fraction.max()) == 1
    assert bool(fraction.isnull().any())


def test_hrrr_winds_are_turned_to_true_north() -> None:
    source = make_source(HRRR)
    winds = ("wind_east_10m", "wind_north_10m")
    request = choose_run(source, ask(HRRR, 12, *winds), NOW)
    assert request.run is not None
    ds = source.open(request)
    raw = raw_point(HRRR, request.run).sel(lead_time=ds["lead_time"])
    # On this map the grid turns by sin(38.5°) for each degree from 97.5° W.
    turn = np.deg2rad(np.sin(np.deg2rad(38.5)) * (float(ds["longitude"]) + 97.5))
    u, v = raw["wind_u_10m"], raw["wind_v_10m"]
    east = u * np.cos(turn) + v * np.sin(turn)
    north = v * np.cos(turn) - u * np.sin(turn)
    np.testing.assert_allclose(ds["wind_east_10m"], east, atol=1e-3)
    np.testing.assert_allclose(ds["wind_north_10m"], north, atol=1e-3)
    assert float(abs(ds["wind_east_10m"] - u).max()) > 0.05


def test_hrrr_snowfall_is_depth_not_water() -> None:
    # Snow is much deeper than its water, so the two cannot be the same field.
    ds = open_sample(PRODUCTS[HRRR].dataset).dataset
    water = ds["precipitation_surface"] / 1000
    frozen = ds["percent_frozen_precipitation_surface"] > 95
    snowing = frozen & (ds["snowfall_surface"] > 0) & (water > 0)
    ratio = (ds["snowfall_surface"] / water).where(snowing)
    assert int(snowing.sum()) > 0
    assert 4 < float(ratio.median()) < 40


def test_download_is_reused() -> None:
    calls: list[str] = []

    def opener(name: str) -> Opened:
        calls.append(name)
        return open_sample(name)

    source = DynamicalSource(PRODUCTS[ENS], opener)
    source.open(choose_run(source, ask(ENS, 336), NOW))
    assert calls == [PRODUCTS[ENS].dataset]


def test_place_outside_the_model() -> None:
    source = make_source(HRRR)
    paris = Point(name="Paris", latitude=48.9, longitude=2.35)
    request = dataclasses.replace(ask(HRRR, 48), place=paris)
    with pytest.raises(MackerelskyError, match="Paris is outside"):
        source.is_ready(source.runs(NOW)[0], request)


def test_area_is_refused_clearly() -> None:
    source = make_source(GEFS)
    iowa = Area(name="Iowa", south=40.4, north=43.5, west=-96.6, east=-90.1)
    request = dataclasses.replace(ask(GEFS, 48), place=iowa)
    with pytest.raises(MackerelskyError, match="only points"):
        source.is_ready(source.runs(NOW)[0], request)


def test_open_needs_a_run() -> None:
    with pytest.raises(MackerelskyError, match="choose a model run"):
        make_source(GEFS).open(ask(GEFS, 48))


@pytest.mark.parametrize(("longitude", "index"), [(179.9, 0), (-179.8, 1), (0.1, 2)])
def test_longitude_wraps(longitude: float, index: int) -> None:
    ds = xr.Dataset(coords={"latitude": [0.0], "longitude": [-180.0, -179.75, 0.0]})
    place = Point(name="Sea", latitude=0, longitude=longitude)
    assert _nearest_cell(ds, place)["longitude"] == index


@pytest.mark.live
@pytest.mark.filterwarnings("ignore")
@pytest.mark.parametrize(("name", "hours"), [(HRRR, 48), (GEFS, 336), (ENS, 336)])
def test_live(name: str, hours: float) -> None:
    now = dt.datetime.now(dt.UTC)
    request = dataclasses.replace(
        ask(name, hours), start=now, end=now + dt.timedelta(hours=hours)
    )
    ds = check_source(SOURCES.get(name)(), request, now)
    assert ds.sizes.get("member", 1) == PRODUCTS[name].info.members
