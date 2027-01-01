"""Choosing which model run a report uses."""

from __future__ import annotations

import dataclasses
import datetime as dt
from typing import TYPE_CHECKING

from .errors import RunNotAvailableError

if TYPE_CHECKING:
    from .interfaces import Request, Source


def choose_run(
    source: Source,
    request: Request,
    now: dt.datetime,
    *,
    max_age: dt.timedelta | None = None,
    as_of: bool = False,
) -> Request:
    """Return the request with its model run filled in.

    The newest run that is ready is used, stepping back to older ones up to an
    age limit. If the request already names a run, that run is used or refused,
    never swapped for another. Sources without runs get the request back as is.

    Parameters
    ----------
    source
        Where the data will come from.
    request
        What the report needs from it.
    now
        The report time, the same for every source in the report.
    max_age
        The oldest run to accept. Defaults to the source's own limit.
    as_of
        The report recreates a past moment, so skip runs that would not have
        been published by ``now``.

    Raises
    ------
    RunNotAvailableError
        If no run qualifies.
    """
    info = source.describe()
    if info.kind != "forecast":
        return request
    if request.run is not None:
        if not source.is_ready(request.run, request):
            msg = f"{info.title}: the {_label(request.run)} run does not have all the data"
            raise RunNotAvailableError(msg)
        return request

    limit = info.max_age if max_age is None else max_age
    cutoff = now - info.publish_delay if as_of else now
    for run in sorted(source.runs(now), reverse=True):
        if run > cutoff:
            continue
        if now - run > limit:
            break
        if source.is_ready(run, request):
            return dataclasses.replace(request, run=run)
    hours = limit.total_seconds() / 3600
    msg = f"{info.title}: no complete run in the {hours:g} hours before {_label(now)}"
    raise RunNotAvailableError(msg)


def _label(time: dt.datetime) -> str:
    return f"{time.astimezone(dt.UTC):%Y-%m-%d %H:%M} UTC"
