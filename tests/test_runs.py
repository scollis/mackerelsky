from __future__ import annotations

import dataclasses
import datetime as dt
from typing import TYPE_CHECKING, Literal

import pytest

from mackerelsky.core.errors import RunNotAvailableError
from mackerelsky.core.interfaces import Request, SourceInfo
from mackerelsky.core.places import Point
from mackerelsky.core.runs import choose_run

if TYPE_CHECKING:
    from collections.abc import Sequence

    import xarray as xr

NOW = dt.datetime(2026, 12, 31, 15, tzinfo=dt.UTC)
REQUEST = Request(
    place=Point(name="Leadville", latitude=39.22, longitude=-106.32),
    variables=frozenset({"snowfall"}),
    start=NOW,
    end=NOW + dt.timedelta(hours=48),
)


def run_at(hours_ago: float) -> dt.datetime:
    return NOW - dt.timedelta(hours=hours_ago)


@dataclasses.dataclass
class FakeSource:
    """Runs every 6 hours, listed oldest first to test the sorting."""

    unready: frozenset[float] = frozenset()
    kind: Literal["forecast", "observation"] = "forecast"
    ages: tuple[float, ...] = (27, 21, 15, 9, 3)

    def describe(self) -> SourceInfo:
        return SourceInfo(
            title="Fake",
            kind=self.kind,
            variables=frozenset({"snowfall"}),
            credit="",
            license="",
            max_age=dt.timedelta(hours=18),
            publish_delay=dt.timedelta(hours=6),
        )

    def runs(self, now: dt.datetime) -> Sequence[dt.datetime]:
        return [now - dt.timedelta(hours=age) for age in self.ages]

    def is_ready(self, run: dt.datetime, request: Request) -> bool:
        assert request.variables
        return run not in {run_at(age) for age in self.unready}

    def open(self, request: Request) -> xr.Dataset:
        raise NotImplementedError(request)


def test_newest_run_is_used() -> None:
    assert choose_run(FakeSource(), REQUEST, NOW).run == run_at(3)


def test_half_filled_runs_are_passed_over() -> None:
    source = FakeSource(unready=frozenset({3, 9}))
    assert choose_run(source, REQUEST, NOW).run == run_at(15)


def test_age_limit() -> None:
    source = FakeSource(unready=frozenset({3, 9, 15}))
    with pytest.raises(RunNotAvailableError, match="in the 18 hours before 2026-12-31"):
        choose_run(source, REQUEST, NOW)
    chosen = choose_run(source, REQUEST, NOW, max_age=dt.timedelta(hours=24))
    assert chosen.run == run_at(21)


def test_exact_run_is_never_swapped() -> None:
    source = FakeSource(unready=frozenset({9}))
    old = dataclasses.replace(REQUEST, run=run_at(27))
    assert choose_run(source, old, NOW).run == run_at(27)
    unready = dataclasses.replace(REQUEST, run=run_at(9))
    with pytest.raises(RunNotAvailableError, match="06:00 UTC run does not have"):
        choose_run(source, unready, NOW)


def test_past_report_skips_unpublished_runs() -> None:
    assert choose_run(FakeSource(), REQUEST, NOW, as_of=True).run == run_at(9)


def test_future_runs_are_ignored() -> None:
    assert choose_run(FakeSource(ages=(-3, 3)), REQUEST, NOW).run == run_at(3)


def test_observations_have_no_run() -> None:
    assert choose_run(FakeSource(kind="observation"), REQUEST, NOW) is REQUEST
