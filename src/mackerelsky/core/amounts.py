"""Adding up amounts that are stored per time step."""

from __future__ import annotations

from typing import TYPE_CHECKING

import numpy as np
import xarray as xr

if TYPE_CHECKING:
    from numpy.typing import NDArray


def running_total(ds: xr.Dataset, name: str) -> xr.DataArray:
    """Add up an amount from the first step on.

    The result is zero where the first step starts, then has one value at the
    end of each step. A missing step makes all later totals missing.

    Returns
    -------
    xarray.DataArray
        The totals along ``time``, in UTC without a time zone.
    """
    total = ds[name].cumsum("lead_time", skipna=False)
    start = xr.zeros_like(total.isel(lead_time=[0]))
    total = xr.concat(
        [start, total], "lead_time", coords="minimal", compat="override"
    ).drop_vars(["lead_time", "valid_time", "step_start", "step_end"], errors="ignore")
    total = total.rename(lead_time="time").assign_coords(time=_bounds(ds))
    return total.assign_attrs(ds[name].attrs)


def totals_between(
    ds: xr.Dataset, name: str, edges: NDArray[np.datetime64]
) -> xr.DataArray:
    """Add up an amount between each pair of neighbouring times.

    A step that crosses an edge is shared out by time, as if it fell evenly.

    Returns
    -------
    xarray.DataArray
        One total per period, along ``period``.
    """
    begins = (ds["init_time"] + ds["step_start"]).values[:, None]
    ends = (ds["init_time"] + ds["step_end"]).values[:, None]
    low, high = edges[None, :-1], edges[None, 1:]
    overlap = np.minimum(ends, high) - np.maximum(begins, low)
    share = np.maximum(overlap / (ends - begins), 0)
    weights = xr.DataArray(share, dims=("lead_time", "period"))
    # Multiplying keeps missing steps missing, but only in their own periods.
    return (
        (ds[name].drop_vars("lead_time") * weights)
        .where(weights > 0, 0)
        .sum("lead_time", skipna=False)
        .assign_attrs(ds[name].attrs)
    )


def _bounds(ds: xr.Dataset) -> NDArray[np.datetime64]:
    """List the start of the first step and the end of every step."""
    first = ds["step_start"].values[:1]
    times: NDArray[np.datetime64] = ds["init_time"].values + np.concatenate(
        [first, ds["step_end"].values]
    )
    return times
