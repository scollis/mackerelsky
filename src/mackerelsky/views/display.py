"""Units, colours and axes that the built-in views share."""

from __future__ import annotations

import datetime as dt
from typing import TYPE_CHECKING
from zoneinfo import ZoneInfo

import numpy as np
from matplotlib import dates as mdates

from ..core.errors import MackerelskyError
from ..core.model import VARIABLES

if TYPE_CHECKING:
    from collections.abc import Sequence

    import xarray as xr
    from matplotlib.axes import Axes
    from numpy.typing import NDArray

    from ..core.interfaces import Style

INK = "#191919"
MUTED = "#666666"
GRID = "#e7e7e7"
BASELINE = "#c2c2c2"
SERIES = ("#257de0", "#f47230", "#00b894")
"""Colours for different datasets, in order. They stay apart for readers with
colour blindness only up to three."""
BLUES = ("#cce3fd", "#9dc8f7", "#6aabf1", "#338ced", "#2370cd", "#1757ac", "#0e3d7e")
"""One hue from light to dark, for amounts."""

# For each stored unit: the display units, each with a factor and an offset.
# The first one is used unless the style says otherwise.
_UNITS: dict[str, dict[str, tuple[float, float]]] = {
    "m": {"cm": (100, 0), "in": (1 / 0.0254, 0), "mm": (1000, 0), "m": (1, 0)},
    "kg m-2": {"mm": (1, 0), "in": (1 / 25.4, 0), "cm": (0.1, 0)},
    "degC": {"°C": (1, 0), "°F": (1.8, 32)},
    "m s-1": {"m/s": (1, 0), "km/h": (3.6, 0), "mph": (3600 / 1609.344, 0)},
}
_LABELS = {
    "temperature_2m": "Temperature",
    "precipitation": "Precipitation",
    "snowfall": "Snowfall",
    "wind_gust": "Wind gust",
}


def label(name: str) -> str:
    """Return a readable name for a variable."""
    return _LABELS.get(name, name.replace("_", " ").capitalize())


def unit(name: str, style: Style) -> str:
    """Return the unit to show a variable in."""
    stored = VARIABLES.get(name).units
    options = _UNITS.get(stored, {stored: (1, 0)})
    chosen = style.units.get(name, next(iter(options)))
    if chosen not in options:
        msg = f"{name} cannot be shown in {chosen!r}; use {', '.join(options)}"
        raise MackerelskyError(msg)
    return chosen


def convert(values: xr.DataArray, name: str, to: str) -> xr.DataArray:
    """Convert stored values to a display unit."""
    stored = VARIABLES.get(name).units
    factor, offset = _UNITS.get(stored, {}).get(to, (1, 0))
    return values * factor + offset


def run_label(ds: xr.Dataset) -> str:
    """Name a dataset, its run and how many members it has."""
    text = str(ds.attrs["source"])
    if "init_time" in ds.coords:
        run = ds["init_time"].values.astype("datetime64[m]").item()
        text += f", {run.day} {run:%b %H:%M} UTC run"
    if "member" in ds.dims:
        text += f", {ds.sizes['member']} members"
    return text


def time_axis(axes: Axes, start: np.datetime64, end: np.datetime64, zone: str) -> None:
    """Set up a time axis in local time, over exactly this period."""
    tz = ZoneInfo(zone)
    axes.set_xlim(mdates.date2num(start), mdates.date2num(end))
    days = (end - start) / np.timedelta64(1, "D")
    if days <= 3:
        axes.xaxis.set_major_locator(mdates.HourLocator([0, 6, 12, 18], tz=tz))
        axes.xaxis.set_major_formatter(mdates.DateFormatter("%H:%M\n%a %d %b", tz=tz))
    else:
        axes.xaxis.set_major_locator(
            mdates.DayLocator(interval=1 if days <= 8 else 2, tz=tz)
        )
        axes.xaxis.set_major_formatter(mdates.DateFormatter("%a\n%d %b", tz=tz))


def day_axis(axes: Axes, start: np.datetime64, end: np.datetime64, zone: str) -> None:
    """Set up a time axis that names whole local days in their middle."""
    edges = mdates.date2num(local_days(start, end, zone))
    middles = ((edges[:-1] + edges[1:]) / 2)[1:-1]
    every = 1 if len(middles) <= 8 else 2
    names = mdates.DateFormatter("%a\n%d %b", tz=ZoneInfo(zone))
    axes.set_xlim(edges[0], edges[-1])
    axes.set_xticks(middles[::every], [names(middle) for middle in middles[::every]])


def clean(axes: Axes, title: str) -> None:
    """Give a panel its title, a light grid and no frame."""
    axes.set_title(title, loc="left", color=INK, fontsize=11)
    axes.set_axisbelow(True)
    axes.grid(visible=True, axis="y", color=GRID, linewidth=0.8)
    axes.tick_params(colors=MUTED, labelsize=9, length=0)
    for side in ("top", "right", "left"):
        axes.spines[side].set_visible(False)
    axes.spines["bottom"].set_color(BASELINE)


def local_days(
    start: np.datetime64, end: np.datetime64, zone: str
) -> NDArray[np.datetime64]:
    """List the start, each local midnight in between, and the end, in UTC."""
    tz = ZoneInfo(zone)
    first, last = (
        time.astype("datetime64[s]").item().replace(tzinfo=dt.UTC).astimezone(tz)
        for time in (start, end)
    )
    days: Sequence[dt.date] = [
        first.date() + dt.timedelta(days=number)
        for number in range(1, (last.date() - first.date()).days + 1)
    ]
    midnights = [
        np.datetime64(
            dt.datetime.combine(day, dt.time(), tz)
            .astimezone(dt.UTC)
            .replace(tzinfo=None),
            "ns",
        )
        for day in days
    ]
    inside = [time for time in midnights if start < time < end]
    return np.array([start, *inside, end], dtype="datetime64[ns]")
