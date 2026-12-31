"""Contract checks that every part must pass, including contributed ones."""

from __future__ import annotations

import dataclasses
from typing import TYPE_CHECKING

import numpy as np

from .core.model import check_dataset
from .core.runs import choose_run

if TYPE_CHECKING:
    import datetime as dt

    import xarray as xr

    from .core.interfaces import Request, Source


def check_source(source: Source, request: Request, now: dt.datetime) -> xr.Dataset:
    """Check that a source keeps its promises, and return the data it gave.

    Raises
    ------
    AssertionError, DataModelError
        If it does not.
    """
    info = source.describe()
    assert info.title, "a source needs a title"
    assert info.credit, "a source needs a credit"
    assert info.license, "a source needs a licence"
    assert request.variables <= info.variables, "ask only for variables it offers"
    if info.kind == "forecast":
        runs = list(source.runs(now))
        assert runs == sorted(runs, reverse=True), "runs must be newest first"
        assert all(run <= now for run in runs), "runs must not be in the future"
        future = dataclasses.replace(request, run=None)
        request = choose_run(source, future, now)

    ds = check_dataset(source.open(request), check_values=True)
    assert set(ds.data_vars) == request.variables, "return exactly what was asked"
    assert ds.sizes.get("member", 1) == ds.get("member", np.zeros(1)).size
    if "step_start" in ds.coords and "init_time" in ds.coords:
        starts = ds["init_time"] + ds["step_start"]
        ends = ds["init_time"] + ds["step_end"]
        low, high = (
            np.datetime64(time.replace(tzinfo=None) - time.utcoffset(), "ns")  # type: ignore[operator]
            for time in (request.start, request.end)
        )
        assert bool((starts >= low).all()), "steps must not begin before the request"
        assert bool((ends <= high).all()), "steps must not end after the request"
    return ds
