"""The three kinds of place a forecast can cover."""

from __future__ import annotations

import itertools
import zoneinfo
from typing import Annotated, Literal, Self

import pydantic

Latitude = Annotated[float, pydantic.Field(ge=-90, le=90)]
Longitude = Annotated[float, pydantic.Field(ge=-180, le=180)]


class _Place(pydantic.BaseModel):
    model_config = pydantic.ConfigDict(extra="forbid", frozen=True)

    name: str
    timezone: str = "UTC"

    @pydantic.field_validator("timezone")
    @classmethod
    def _known_timezone(cls, value: str) -> str:
        try:
            zoneinfo.ZoneInfo(value)
        except (zoneinfo.ZoneInfoNotFoundError, ValueError, OSError):
            msg = f"{value!r} is not a known time zone"
            raise ValueError(msg) from None
        return value


class Point(_Place):
    """A single location."""

    type: Literal["point"] = "point"
    latitude: Latitude
    longitude: Longitude


class Area(_Place):
    """A box in latitude and longitude. It cannot cross the 180° meridian."""

    type: Literal["area"] = "area"
    south: Latitude
    north: Latitude
    west: Longitude
    east: Longitude

    @pydantic.model_validator(mode="after")
    def _ordered(self) -> Self:
        if self.south >= self.north or self.west >= self.east:
            msg = "south must be below north, and west must be left of east"
            raise ValueError(msg)
        return self


class Waypoint(pydantic.BaseModel):
    """A location on a route, with the time it is reached."""

    model_config = pydantic.ConfigDict(extra="forbid", frozen=True)

    time: pydantic.AwareDatetime
    latitude: Latitude
    longitude: Longitude


class Route(_Place):
    """A path through space and time, such as a bike ride or a drive."""

    type: Literal["route"] = "route"
    waypoints: Annotated[tuple[Waypoint, ...], pydantic.Field(min_length=2)]

    @pydantic.model_validator(mode="after")
    def _in_time_order(self) -> Self:
        times = [waypoint.time for waypoint in self.waypoints]
        if any(b <= a for a, b in itertools.pairwise(times)):
            msg = "waypoints must be in time order without repeats"
            raise ValueError(msg)
        return self


Place = Annotated[Point | Area | Route, pydantic.Field(discriminator="type")]
"""Any kind of place, told apart by its ``type``."""
