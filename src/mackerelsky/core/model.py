"""The xarray data model that every source and transform must follow."""

from __future__ import annotations

import dataclasses
from typing import TYPE_CHECKING, Literal

import numpy as np

from .errors import DataModelError
from .registry import Registry

if TYPE_CHECKING:
    import xarray as xr

REQUIRED_ATTRS = ("source", "credit", "license", "fetched_at")
"""Attributes that say where the data came from."""


@dataclasses.dataclass(frozen=True, kw_only=True)
class Variable:
    """One quantity, with the units it is stored in.

    Parameters
    ----------
    name
        The MackerelSky name.
    units
        Units in storage, written exactly as they appear in the attributes.
    standard_name
        The CF standard name, where one exists.
    step
        ``"instant"`` for a value at a moment, or ``"amount"`` for a total
        over a time step. Amounts need ``step_start`` and ``step_end``.
    valid_range
        Lowest and highest possible values. Values outside it are usually a
        missing-data marker that was not turned into NaN.
    """

    name: str
    units: str
    standard_name: str | None = None
    step: Literal["instant", "amount"] = "instant"
    valid_range: tuple[float, float] = (-np.inf, np.inf)


VARIABLES: Registry[Variable] = Registry("variable")
"""Every quantity the package knows. Additions can register more."""


def add_variable(variable: Variable) -> Variable:
    """Register a quantity under its own name."""
    VARIABLES.add(variable.name, variable)
    return variable


for _variable in (
    Variable(
        name="temperature_2m",
        units="degC",
        standard_name="air_temperature",
        valid_range=(-100, 70),
    ),
    Variable(
        name="wind_east_10m",
        units="m s-1",
        standard_name="eastward_wind",
        valid_range=(-150, 150),
    ),
    Variable(
        name="wind_north_10m",
        units="m s-1",
        standard_name="northward_wind",
        valid_range=(-150, 150),
    ),
    Variable(
        name="wind_gust",
        units="m s-1",
        standard_name="wind_speed_of_gust",
        valid_range=(0, 150),
    ),
    Variable(
        name="precipitation",
        units="kg m-2",
        standard_name="precipitation_amount",
        step="amount",
        valid_range=(0, 2000),
    ),
    Variable(
        name="snowfall",
        units="m",
        standard_name="thickness_of_snowfall_amount",
        step="amount",
        valid_range=(0, 10),
    ),
    Variable(name="frozen_fraction", units="1", valid_range=(0, 1)),
    Variable(name="precipitation_type", units="1", valid_range=(0, 254)),
):
    add_variable(_variable)


def check_dataset(ds: xr.Dataset, *, check_values: bool = False) -> xr.Dataset:
    """Return the dataset unchanged if it follows the data model.

    A dataset is one of three kinds. A forecast has a single ``init_time`` and
    a ``lead_time``. An observation has only ``time``. Reference data, such as
    terrain, has no time at all. Each can sit on a point, an area or a route.

    Dimensions beyond the ones the model names, such as height, are allowed
    when they have a coordinate.

    Parameters
    ----------
    ds
        The dataset to check.
    check_values
        Also look for values outside each variable's valid range. This reads
        the data, so it is off by default.

    Raises
    ------
    DataModelError
        If anything is wrong. The message lists every problem.
    """
    problems = [*_check_place(ds), *_check_time(ds), *_check_attrs(ds)]
    problems += [
        f"dimension {str(dim)!r} has no coordinate"
        for dim in ds.dims
        if dim not in {"y", "x", "waypoint"} and dim not in ds.coords
    ]
    for name in ds.data_vars:
        problems += _check_variable(ds, str(name), check_values=check_values)
    if problems:
        subject = f"Data from {ds.attrs.get('source', 'an unnamed source')}"
        raise DataModelError(subject, problems)
    return ds


def _check_place(ds: xr.Dataset) -> list[str]:
    if "waypoint" in ds.dims:
        return [
            f"a route needs {name!r} along 'waypoint'"
            for name in ("time", "latitude", "longitude")
            if name not in ds.coords or ds[name].dims != ("waypoint",)
        ]
    if "y" in ds.dims or "x" in ds.dims:
        problems = [
            f"an area needs the dimension {dim!r}"
            for dim in ("y", "x")
            if dim not in ds.dims
        ]
        if "spatial_ref" not in ds.coords:
            problems.append("an area needs its map projection in 'spatial_ref'")
        return problems
    return [
        f"a point needs a single {name!r}"
        for name in ("latitude", "longitude")
        if name not in ds.coords or ds[name].ndim != 0
    ]


def _check_time(ds: xr.Dataset) -> list[str]:
    problems: list[str] = []
    route = "waypoint" in ds.dims
    if "init_time" in ds.coords or "lead_time" in ds.coords:
        if "init_time" not in ds.coords or ds["init_time"].ndim != 0:
            problems.append("a forecast needs a single 'init_time'")
        dim = "waypoint" if route else "lead_time"
        if "lead_time" not in ds.coords or ds["lead_time"].dims != (dim,):
            problems.append(f"a forecast needs 'lead_time' along {dim!r}")
        if "time" in ds.dims:
            problems.append("a forecast uses 'lead_time', not a 'time' dimension")
        if not problems:
            valid_time = ds["init_time"] + ds["lead_time"]
            if "valid_time" not in ds.coords:
                problems.append("a forecast needs 'valid_time'")
            elif not np.array_equal(ds["valid_time"], valid_time):
                problems.append("'valid_time' is not 'init_time' plus 'lead_time'")
    problems += [
        f"{dim!r} must increase without repeats"
        for dim in ("lead_time", "time")
        if dim in ds.dims and dim in ds.coords and not _increasing(ds[dim])
    ]
    return problems


def _check_attrs(ds: xr.Dataset) -> list[str]:
    return [
        f"the attribute {name!r} is missing"
        for name in REQUIRED_ATTRS
        if not ds.attrs.get(name)
    ]


def _check_variable(ds: xr.Dataset, name: str, *, check_values: bool) -> list[str]:
    if name not in VARIABLES:
        return [f"{name!r} is not a registered variable"]
    variable = VARIABLES.get(name)
    problems = []
    units = ds[name].attrs.get("units")
    if units != variable.units:
        problems.append(f"{name!r} is in {units!r}, not {variable.units!r}")
    if variable.step == "amount":
        problems += _check_steps(ds, name)
    if check_values:
        low, high = variable.valid_range
        outside = int(((ds[name] < low) | (ds[name] > high)).sum())
        if outside:
            problems.append(f"{name!r} has {outside} values outside {low} to {high}")
    return problems


def _check_steps(ds: xr.Dataset, name: str) -> list[str]:
    if "step_start" not in ds.coords or "step_end" not in ds.coords:
        return [f"{name!r} is an amount, so it needs 'step_start' and 'step_end'"]
    start, end = ds["step_start"], ds["step_end"]
    if start.dims != end.dims or not set(start.dims) <= set(ds[name].dims):
        return [f"the time steps do not line up with {name!r}"]
    problems = []
    # A step of zero length is allowed: a run's first step has no history.
    if bool((end < start).any()):
        problems.append("a time step ends before it starts")
    # Waypoints can share a step, so only a time axis must not overlap.
    if start.dims in {("lead_time",), ("time",)} and bool(
        (start.values[1:] < end.values[:-1]).any()
    ):
        problems.append("time steps overlap, so their amounts would be counted twice")
    return problems


def _increasing(values: xr.DataArray) -> bool:
    data = values.values
    return bool((data[1:] > data[:-1]).all())
