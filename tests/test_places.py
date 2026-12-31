from __future__ import annotations

from typing import Any

import pydantic
import pytest

from mackerelsky.core.places import Area, Place, Point, Route

PLACE: pydantic.TypeAdapter[Any] = pydantic.TypeAdapter(Place)
POINT = {"type": "point", "name": "Leadville", "latitude": 39.2, "longitude": -106.3}
AREA = {
    "type": "area",
    "name": "Iowa",
    "south": 40.4,
    "north": 43.5,
    "west": -96.6,
    "east": -90.1,
}
ROUTE = {
    "type": "route",
    "name": "Ride",
    "waypoints": [
        {"time": "2026-12-31T15:00Z", "latitude": 39.0, "longitude": -106.0},
        {"time": "2026-12-31T16:00Z", "latitude": 39.1, "longitude": -106.1},
    ],
}


@pytest.mark.parametrize(
    ("content", "kind"), [(POINT, Point), (AREA, Area), (ROUTE, Route)]
)
def test_type_selects_the_place(content: dict[str, Any], kind: type) -> None:
    assert isinstance(PLACE.validate_python(content), kind)


@pytest.mark.parametrize(
    ("content", "message"),
    [
        (POINT | {"latitude": 91}, "less than or equal to 90"),
        (POINT | {"longitude": 253.7}, "less than or equal to 180"),
        (POINT | {"timezone": "Colorado"}, "not a known time zone"),
        (POINT | {"altitude": 3000}, "Extra inputs"),
        (AREA | {"south": 50}, "south must be below north"),
        (ROUTE | {"waypoints": ROUTE["waypoints"][:1]}, "at least 2 items"),
        (ROUTE | {"waypoints": ROUTE["waypoints"][::-1]}, "time order"),
    ],
)
def test_bad_places_are_refused(content: dict[str, Any], message: str) -> None:
    with pytest.raises(pydantic.ValidationError, match=message):
        PLACE.validate_python(content)


def test_waypoint_time_needs_a_zone() -> None:
    first, second = ROUTE["waypoints"]
    naive = {**first, "time": "2026-12-31T15:00"}  # type: ignore[dict-item]
    with pytest.raises(pydantic.ValidationError, match="timezone"):
        PLACE.validate_python(ROUTE | {"waypoints": [naive, second]})
