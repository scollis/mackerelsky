"""Views of forecasts at one point."""

from __future__ import annotations

from typing import TYPE_CHECKING

import numpy as np
from matplotlib import dates as mdates
from matplotlib import ticker
from matplotlib.colors import BoundaryNorm, LinearSegmentedColormap, ListedColormap
from matplotlib.figure import Figure
from matplotlib.patches import Patch

from ..core.amounts import running_total, totals_between
from ..core.errors import MackerelskyError
from ..core.interfaces import VIEWS, Needs
from ..core.model import VARIABLES
from . import display

if TYPE_CHECKING:
    from collections.abc import Mapping, Sequence

    import xarray as xr
    from matplotlib.axes import Axes

    from ..core.interfaces import Style

LOW, HIGH = 0.1, 0.9
"""The part of the ensemble that a shaded band covers."""
TRACE = 0.1
"""Totals below this, in display units, are left blank on a heatmap."""
_LEVELS = {
    "cm": (TRACE, 1, 2, 5, 10, 20, 40),
    "mm": (TRACE, 1, 2, 5, 10, 20, 40),
    "in": (TRACE, 0.5, 1, 2, 4, 8, 16),
    "m": (TRACE / 100, 0.01, 0.02, 0.05, 0.1, 0.2, 0.4),
}


@VIEWS.register("point_timeseries")
class PointTimeseries:
    """One panel per variable, with a line for each dataset.

    Amounts are drawn as the running total from the start of the forecast, so
    that models with different time steps can be compared. An ensemble is drawn
    as its median, with a band over the middle 80% of its members.

    Parameters
    ----------
    variables
        What to draw, from top to bottom.
    """

    needs_members = False

    def __init__(
        self,
        variables: Sequence[str] = ("snowfall", "temperature_2m", "wind_gust"),
    ) -> None:
        self.variables = _names(variables)

    @property
    def needs(self) -> Needs:
        """Variables every dataset must have."""
        return frozenset(self.variables)

    def render(self, data: Mapping[str, xr.Dataset], style: Style) -> Figure:
        """Draw the figure from datasets keyed by name."""
        _check(data)
        if len(data) > len(display.SERIES):
            msg = f"point_timeseries can compare {len(display.SERIES)} datasets at most"
            raise MackerelskyError(msg)
        figure = Figure(figsize=style.figure_size, layout="constrained")
        panels = figure.subplots(len(self.variables), sharex=True, squeeze=False)[:, 0]
        for axes, name in zip(panels, self.variables, strict=True):
            unit = display.unit(name, style)
            amount = VARIABLES.get(name).step == "amount"
            title = f"{display.label(name)}{' since the start' if amount else ''}"
            display.clean(axes, f"{title} ({unit})")
            for color, ds in zip(display.SERIES, data.values(), strict=False):
                values = running_total(ds, name) if amount else _at_valid_time(ds, name)
                _line(axes, display.convert(values, name, unit), ds, color)
            if amount:
                # A dry forecast still needs a scale that shows it is dry.
                axes.set_ylim(0, max(axes.get_ylim()[1], 1))
        start, end = _period(data)
        display.time_axis(panels[-1], start, end, style.timezone)
        handles, labels = panels[0].get_legend_handles_labels()
        if any("member" in ds.dims for ds in data.values()):
            handles.append(Patch(color=display.MUTED, alpha=0.2, linewidth=0))
            labels.append("Middle 80% of members")
        figure.legend(
            handles,
            labels,
            loc="outside upper left",
            ncols=2,
            frameon=False,
            labelcolor=display.MUTED,
        )
        return figure


@VIEWS.register("ensemble_heatmap")
class EnsembleHeatmap:
    """The total on each local day for every member of each ensemble.

    Each row is one member, sorted by its total so that the spread is easy to
    see. The first and last columns are narrower when they cover part of a day.

    Parameters
    ----------
    variable
        The amount to draw.
    """

    needs_members = True

    def __init__(self, variable: str = "snowfall") -> None:
        self.variable = _amount(variable)

    @property
    def needs(self) -> Needs:
        """Variables every dataset must have."""
        return frozenset({self.variable})

    def render(self, data: Mapping[str, xr.Dataset], style: Style) -> Figure:
        """Draw the figure from datasets keyed by name."""
        _check(data)
        unit = display.unit(self.variable, style)
        levels = _LEVELS[unit]
        colors = ListedColormap(display.BLUES[:-1]).with_extremes(
            under="white", over=display.BLUES[-1], bad=display.BASELINE
        )
        norm = BoundaryNorm(levels, colors.N)
        figure = Figure(figsize=style.figure_size, layout="constrained")
        panels = figure.subplots(len(data), sharex=True, squeeze=False)[:, 0]
        for axes, ds in zip(panels, data.values(), strict=True):
            start, end = _period({"": ds})
            edges = display.local_days(start, end, style.timezone)
            totals = totals_between(ds, self.variable, edges)
            order = np.argsort(totals.sum("period").values, kind="stable")
            values = display.convert(totals, self.variable, unit)
            rows = values.transpose("member", "period").values[order]
            display.clean(axes, display.run_label(ds))
            axes.grid(visible=False)
            mesh = axes.pcolormesh(
                mdates.date2num(edges),
                np.arange(len(order) + 1),
                rows,
                cmap=colors,
                norm=norm,
            )
            for midnight in mdates.date2num(edges[1:-1]):
                axes.axvline(midnight, color=display.GRID, linewidth=0.8)
            axes.set_yticks([])
            axes.set_ylabel("Members, least\nto most", color=display.MUTED, fontsize=9)
        display.day_axis(panels[-1], *_period(data), style.timezone)
        colorbar = figure.colorbar(mesh, ax=list(panels), extend="both", ticks=levels)
        colorbar.ax.yaxis.set_major_formatter(ticker.FormatStrFormatter("%g"))
        colorbar.ax.tick_params(colors=display.MUTED, labelsize=9, length=0)
        colorbar.outline.set_visible(False)
        colorbar.set_label(
            f"{display.label(self.variable)} each day ({unit})", color=display.MUTED
        )
        return figure


@VIEWS.register("exceedance_probability")
class ExceedanceProbability:
    """The share of members whose running total has reached each threshold.

    This is the raw share of members. It is not calibrated against
    observations.

    Parameters
    ----------
    variable
        The amount to draw.
    thresholds_cm, thresholds_mm
        The totals to look for. Give one of the two, centimetres for snowfall
        and millimetres for precipitation.
    """

    needs_members = True

    def __init__(
        self,
        variable: str = "snowfall",
        *,
        thresholds_cm: Sequence[float] = (),
        thresholds_mm: Sequence[float] = (),
    ) -> None:
        self.variable = _amount(variable)
        self.unit = "cm" if variable == "snowfall" else "mm"
        given, other = thresholds_cm, thresholds_mm
        if self.unit == "mm":
            given, other = other, given
        if other or not given:
            msg = f"give thresholds_{self.unit} for {variable}"
            raise ValueError(msg)
        self.thresholds = sorted({float(value) for value in given})
        if self.thresholds[0] <= 0 or len(self.thresholds) > 4:
            msg = f"thresholds_{self.unit} takes one to four values above 0"
            raise ValueError(msg)

    @property
    def needs(self) -> Needs:
        """Variables every dataset must have."""
        return frozenset({self.variable})

    def render(self, data: Mapping[str, xr.Dataset], style: Style) -> Figure:
        """Draw the figure from datasets keyed by name."""
        _check(data)
        figure = Figure(figsize=style.figure_size, layout="constrained")
        panels = figure.subplots(len(data), sharex=True, sharey=True, squeeze=False)
        ramp = LinearSegmentedColormap.from_list("blues", display.BLUES[2:])
        shades = ramp(np.linspace(0, 1, max(len(self.thresholds), 2)))
        for axes, ds in zip(panels[:, 0], data.values(), strict=True):
            display.clean(axes, display.run_label(ds))
            total = running_total(ds, self.variable)
            total = display.convert(total, self.variable, self.unit)
            for threshold, shade in zip(self.thresholds, shades, strict=False):
                # Sums of steps can miss a round threshold by a rounding error.
                reached = (total >= threshold - 1e-6).where(total.notnull())
                chance = 100 * reached.mean("member", skipna=False)
                axes.step(
                    mdates.date2num(chance["time"].values),
                    chance.values,
                    where="post",
                    color=shade,
                    linewidth=2,
                    label=f"{threshold:g} {self.unit} or more",
                )
            axes.set_ylim(0, 102)
            axes.set_yticks([0, 25, 50, 75, 100])
            axes.yaxis.set_major_formatter(ticker.PercentFormatter(decimals=0))
        display.time_axis(panels[-1, 0], *_period(data), style.timezone)
        handles, labels = panels[0, 0].get_legend_handles_labels()
        figure.legend(
            handles,
            labels,
            loc="outside upper left",
            ncols=len(self.thresholds),
            frameon=False,
            labelcolor=display.MUTED,
            title=f"Share of members with total {display.label(self.variable).lower()}"
            " so far of",
            title_fontproperties={"size": 10},
            alignment="left",
        )
        return figure


def _names(names: Sequence[str]) -> tuple[str, ...]:
    if isinstance(names, str) or not names:
        msg = "variables must be a list of names"
        raise ValueError(msg)
    unknown = [name for name in names if name not in VARIABLES]
    if unknown:
        msg = f"unknown variables: {', '.join(unknown)}"
        raise ValueError(msg)
    return tuple(names)


def _amount(name: str) -> str:
    _names([name])
    if VARIABLES.get(name).step != "amount":
        msg = f"{name} is not an amount, so it has no totals"
        raise ValueError(msg)
    return name


def _check(data: Mapping[str, xr.Dataset]) -> None:
    for name, ds in data.items():
        if set(ds.dims) - {"lead_time", "member"} or "lead_time" not in ds.dims:
            msg = f"{name}: this view draws only forecasts at a point"
            raise MackerelskyError(msg)


def _period(data: Mapping[str, xr.Dataset]) -> tuple[np.datetime64, np.datetime64]:
    """Return the first start and the last end over all datasets."""
    starts = [(ds["init_time"] + ds["step_start"]).values[0] for ds in data.values()]
    ends = [(ds["init_time"] + ds["step_end"]).values[-1] for ds in data.values()]
    return min(starts), max(ends)


def _at_valid_time(ds: xr.Dataset, name: str) -> xr.DataArray:
    values = ds[name]
    return (
        values.drop_vars(["lead_time", "valid_time"])
        .rename(lead_time="time")
        .assign_coords(time=ds["valid_time"].values)
    )


def _line(axes: Axes, values: xr.DataArray, ds: xr.Dataset, color: str) -> None:
    times = mdates.date2num(values["time"].values)
    if "member" in values.dims:
        low, middle, high = values.quantile([LOW, 0.5, HIGH], "member", skipna=False)
        axes.fill_between(times, low, high, color=color, alpha=0.2, linewidth=0)
        values = middle
    axes.plot(times, values, color=color, linewidth=2, label=display.run_label(ds))
