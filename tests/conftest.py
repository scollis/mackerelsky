from __future__ import annotations

import datetime as dt
from typing import TYPE_CHECKING

import numpy as np
import pytest
import xarray as xr

if TYPE_CHECKING:
    from collections.abc import Callable

UTC = dt.UTC
ATTRS = {
    "source": "synthetic",
    "credit": "Made for tests",
    "license": "none",
    "fetched_at": "2026-12-31T00:00Z",
}
INIT = np.datetime64("2026-12-31T00:00", "ns")
# The step grows from 3 to 6 hours, as it does in the real ensembles.
LEAD = np.array([0, 3, 6, 12, 18], "timedelta64[h]").astype("timedelta64[ns]")
START = np.array([0, 0, 3, 6, 12], "timedelta64[h]").astype("timedelta64[ns]")


def _forecast_times(dim: str) -> dict[str, tuple[str, np.ndarray]]:
    return {
        "lead_time": (dim, LEAD),
        "valid_time": (dim, INIT + LEAD),
        "step_start": (dim, START),
        "step_end": (dim, LEAD),
    }


def point_forecast() -> xr.Dataset:
    shape = (3, LEAD.size)
    return xr.Dataset(
        {
            "snowfall": (("member", "lead_time"), np.full(shape, 0.01), {"units": "m"}),
            "temperature_2m": (
                ("member", "lead_time"),
                np.full(shape, -5.0),
                {"units": "degC"},
            ),
        },
        coords={
            "init_time": INIT,
            "member": [0, 1, 2],
            "latitude": 39.22,
            "longitude": -106.32,
            **_forecast_times("lead_time"),
        },
        attrs=ATTRS,
    )


def area_forecast() -> xr.Dataset:
    return xr.Dataset(
        {
            "precipitation": (
                ("lead_time", "y", "x"),
                np.ones((LEAD.size, 2, 4)),
                {"units": "kg m-2"},
            )
        },
        coords={
            "init_time": INIT,
            "y": [0.0, 3000.0],
            "x": [0.0, 3000.0, 6000.0, 9000.0],
            "spatial_ref": 0,
            **_forecast_times("lead_time"),
        },
        attrs=ATTRS,
    )


def route_forecast() -> xr.Dataset:
    times = _forecast_times("waypoint")
    return xr.Dataset(
        {"snowfall": ("waypoint", np.zeros(LEAD.size), {"units": "m"})},
        coords={
            "init_time": INIT,
            "time": times["valid_time"],
            "latitude": ("waypoint", np.linspace(39.0, 39.4, LEAD.size)),
            "longitude": ("waypoint", np.linspace(-106.5, -106.1, LEAD.size)),
            **times,
        },
        attrs=ATTRS,
    )


def point_observation() -> xr.Dataset:
    return xr.Dataset(
        {"temperature_2m": ("time", [-4.0, np.nan, -6.0], {"units": "degC"})},
        coords={
            "time": INIT + np.arange(3) * np.timedelta64(1, "h"),
            "latitude": 39.22,
            "longitude": -106.32,
        },
        attrs=ATTRS,
    )


def area_reference() -> xr.Dataset:
    return xr.Dataset(
        {"temperature_2m": (("y", "x"), np.zeros((2, 2)), {"units": "degC"})},
        coords={"y": [0.0, 1.0], "x": [0.0, 1.0], "spatial_ref": 0},
        attrs=ATTRS,
    )


SAMPLES: dict[str, Callable[[], xr.Dataset]] = {
    "point forecast": point_forecast,
    "area forecast": area_forecast,
    "route forecast": route_forecast,
    "point observation": point_observation,
    "area reference": area_reference,
}


@pytest.fixture(params=list(SAMPLES.values()), ids=list(SAMPLES))
def sample(request: pytest.FixtureRequest) -> xr.Dataset:
    make: Callable[[], xr.Dataset] = request.param
    return make()


@pytest.fixture
def point() -> xr.Dataset:
    return point_forecast()


@pytest.fixture
def area() -> xr.Dataset:
    return area_forecast()


@pytest.fixture
def route() -> xr.Dataset:
    return route_forecast()


@pytest.fixture
def observation() -> xr.Dataset:
    return point_observation()
