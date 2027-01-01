"""The small interfaces that sources, transforms, views and outputs satisfy."""

from __future__ import annotations

import dataclasses
import datetime as dt
from typing import TYPE_CHECKING, Literal, Protocol

from .registry import Registry

if TYPE_CHECKING:
    from collections.abc import Callable, Collection, Mapping, Sequence
    from pathlib import Path

    import xarray as xr
    from matplotlib.figure import Figure

    from .places import Area, Point, Route

type Needs = frozenset[str | frozenset[str]]
"""Variables a part needs. A nested set means any one of its members."""


@dataclasses.dataclass(frozen=True, kw_only=True)
class SourceInfo:
    """What a source offers.

    Parameters
    ----------
    title
        Name to print in reports.
    kind
        Forecasts have model runs. Observations and reference data do not.
    variables
        Names of the variables it can supply.
    credit, license
        Text that reports must print.
    members
        Number of ensemble members, or 1.
    horizon
        How far ahead a run reaches.
    max_age
        The oldest run or observation to accept, unless a recipe says otherwise.
    publish_delay
        The usual wait between a run's start and its data being available.
    """

    title: str
    kind: Literal["forecast", "observation", "reference"]
    variables: frozenset[str]
    credit: str
    license: str
    members: int = 1
    horizon: dt.timedelta = dt.timedelta(0)
    max_age: dt.timedelta = dt.timedelta(hours=24)
    publish_delay: dt.timedelta = dt.timedelta(0)


@dataclasses.dataclass(frozen=True, kw_only=True)
class Request:
    """The data one report wants from one source.

    ``start`` and ``end`` are valid times with a time zone. ``run`` is the start
    time of the chosen model run, or None before one is chosen and for sources
    that have no runs.
    """

    place: Point | Area | Route
    variables: frozenset[str]
    start: dt.datetime
    end: dt.datetime
    run: dt.datetime | None = None


@dataclasses.dataclass(frozen=True, kw_only=True)
class Style:
    """Display choices that a report shares between its views."""

    timezone: str = "UTC"
    units: Mapping[str, str] = dataclasses.field(default_factory=dict)
    figure_size: tuple[float, float] = (10.0, 5.5)


@dataclasses.dataclass(frozen=True, kw_only=True)
class Page:
    """One page of a report. Notes carry credits, run times and warnings."""

    title: str
    figures: tuple[Figure, ...]
    notes: tuple[str, ...] = ()


class Source(Protocol):
    """Finds and opens data, already converted to the data model."""

    def describe(self) -> SourceInfo:
        """Say what the source offers, without using the network."""
        ...

    def runs(self, now: dt.datetime) -> Sequence[dt.datetime]:
        """List the start times of recent model runs, newest first."""
        ...

    def is_ready(self, run: dt.datetime, request: Request) -> bool:
        """Say whether a run has everything requested.

        Check up to the end of the request or of the model's range, whichever
        comes first.
        """
        ...

    def open(self, request: Request) -> xr.Dataset:
        """Return the requested data."""
        ...


class Transform(Protocol):
    """Derives new variables from a dataset."""

    @property
    def needs(self) -> Needs:
        """Variables the dataset must have."""
        ...

    @property
    def provides(self) -> frozenset[str]:
        """Variables the transform adds."""
        ...

    def __call__(self, ds: xr.Dataset) -> xr.Dataset:
        """Return a new dataset with the added variables."""
        ...


class View(Protocol):
    """Draws one figure. It does no fetching and no science."""

    @property
    def needs(self) -> Needs | Mapping[str, Needs]:
        """Variables every dataset must have, or a set for each named role."""
        ...

    @property
    def needs_members(self) -> bool:
        """Whether every dataset must be an ensemble."""
        ...

    def render(self, data: Mapping[str, xr.Dataset], style: Style) -> Figure:
        """Draw the figure from datasets keyed by name or by role."""
        ...


class Output(Protocol):
    """Writes a report in one file format."""

    def write(self, pages: Sequence[Page], path: Path) -> Path:
        """Write the pages and return the path of the file."""
        ...


SOURCES: Registry[Callable[[], Source]] = Registry("source")
TRANSFORMS: Registry[Callable[..., Transform]] = Registry("transform")
VIEWS: Registry[Callable[..., View]] = Registry("view")
OUTPUTS: Registry[Callable[[], Output]] = Registry("output")


def missing(needs: Needs, available: Collection[str]) -> list[str]:
    """List the needs that the available variables do not meet."""
    unmet = []
    for need in needs:
        options = {need} if isinstance(need, str) else need
        if options.isdisjoint(available):
            unmet.append(" or ".join(sorted(options)))
    return sorted(unmet)
