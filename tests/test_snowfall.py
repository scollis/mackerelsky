from __future__ import annotations

from typing import TYPE_CHECKING

import numpy as np
import pytest

import mackerelsky.transforms  # noqa: F401  Registers the transform.
from mackerelsky.core.errors import MackerelskyError
from mackerelsky.core.interfaces import TRANSFORMS, missing
from mackerelsky.core.model import check_dataset
from mackerelsky.transforms.snowfall import SnowfallFromPrecipitation

if TYPE_CHECKING:
    import xarray as xr

UNITS = {"precipitation": "kg m-2", "temperature_2m": "degC"}


def wet(point: xr.Dataset, **values: list[float]) -> xr.Dataset:
    """Give each of the five steps the same values for every member."""
    ds = point.drop_vars("snowfall")
    for name, row in values.items():
        data = np.tile(np.array(row, dtype=float), (3, 1))
        units = UNITS.get(name, "1")
        ds[name] = (("member", "lead_time"), data, {"units": units})
    return ds


def depth_cm(ds: xr.Dataset, **settings: float) -> list[float]:
    result = SnowfallFromPrecipitation(snow_ratio=10, **settings)(ds)
    check_dataset(result, check_values=True)
    return [round(float(value), 6) for value in 100 * result["snowfall"].isel(member=0)]


def test_precipitation_types(point: xr.Dataset) -> None:
    # Rain, snow, wet snow, a mix, and freezing rain.
    ds = wet(
        point,
        precipitation=[2, 2, 2, 2, 2],
        precipitation_type=[1, 5, 6, 7, 3],
        temperature_2m=[-1, 2, 2, 2, -10],
    )
    assert depth_cm(ds) == [0, 2, 2, 1, 0]


def test_blank_type_falls_back_to_temperature(point: xr.Dataset) -> None:
    ds = wet(
        point,
        precipitation=[2, 2, 2, 2, 0],
        precipitation_type=[0, 0, np.nan, np.nan, 0],
        temperature_2m=[1, 1.1, 0, 5, -5],
    )
    assert depth_cm(ds) == [2, 0, 2, 0, 0]


def test_frozen_fraction(point: xr.Dataset) -> None:
    # The second is a fraction that the source spoiled by interpolation.
    ds = wet(
        point,
        precipitation=[2, 2, 2, 2, 2],
        frozen_fraction=[0.5, 0.08, np.nan, np.nan, 0.08],
        temperature_2m=[0, -10, 0, 3, 2],
    )
    assert depth_cm(ds) == [1, 2, 2, 0, 0.16]
    assert depth_cm(ds, all_snow_below_c=-20, snow_below_c=5)[1:4] == [0.16, 2, 2]


def test_missing_data_stays_missing(point: xr.Dataset) -> None:
    ds = wet(
        point,
        precipitation=[np.nan, 2, 0, 2, 2],
        frozen_fraction=[1, 1, 1, 1, 1],
        temperature_2m=[-5, np.nan, np.nan, -5, -5],
    )
    assert np.isnan(depth_cm(ds)).tolist() == [True, True, False, False, False]


def test_says_how_it_was_made_and_leaves_the_input(point: xr.Dataset) -> None:
    ds = wet(point, precipitation=[1] * 5, precipitation_type=[5] * 5)
    result = TRANSFORMS.get("snowfall_from_precipitation")(snow_ratio=15)(ds)
    assert "snow ratio of 15" in result["snowfall"].attrs["comment"]
    assert result.attrs == ds.attrs
    assert "snowfall" not in ds


def test_settings() -> None:
    with pytest.raises(TypeError, match="snow_ratio"):
        TRANSFORMS.get("snowfall_from_precipitation")()
    for ratio in (0, -5, 1000):
        with pytest.raises(ValueError, match="between 1 and 100"):
            SnowfallFromPrecipitation(snow_ratio=ratio)


def test_needs() -> None:
    needs = SnowfallFromPrecipitation(snow_ratio=10).needs
    assert missing(needs, {"precipitation", "temperature_2m"}) == [
        "frozen_fraction or precipitation_type"
    ]


def test_refuses_to_replace_snowfall(point: xr.Dataset) -> None:
    with pytest.raises(MackerelskyError, match="already has snowfall"):
        SnowfallFromPrecipitation(snow_ratio=10)(point)
