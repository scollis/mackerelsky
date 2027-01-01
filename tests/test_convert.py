from __future__ import annotations

import numpy as np
import pytest
import xarray as xr
from metpy.units import units

from mackerelsky.convert import estimate_snow_fraction, liquid_to_snow, to_units
from mackerelsky.core.errors import UnitsError
from mackerelsky.core.model import VARIABLES


def field(values: list[float], unit: str) -> xr.DataArray:
    return xr.DataArray(values, dims="lead_time", attrs={"units": unit}, name="field")


@pytest.mark.parametrize(
    ("liquid", "unit"), [(2.54, "kg m-2"), (2.54, "mm"), (0.1, "inch"), (0.00254, "m")]
)
def test_any_unit_of_water_gives_the_same_snow(liquid: float, unit: str) -> None:
    snow = liquid_to_snow(field([liquid, 0, np.nan], unit), 10)
    np.testing.assert_allclose(snow, [0.0254, 0, np.nan])
    assert snow.name == "snowfall"
    assert snow.attrs["units"] == VARIABLES.get("snowfall").units
    assert snow.attrs["standard_name"] == "thickness_of_snowfall_amount"
    assert "snow ratio of 10" in snow.attrs["comment"]


def test_snow_ratio_can_vary() -> None:
    liquid = field([1, 1], "mm")
    snow = liquid_to_snow(liquid, xr.DataArray([10, 25], dims="lead_time"))
    np.testing.assert_allclose(snow, [0.01, 0.025])
    assert "varying snow ratio" in snow.attrs["comment"]
    np.testing.assert_allclose(
        liquid_to_snow(liquid, units.Quantity(1200, "percent")), 0.012
    )


def test_snow_ratio_must_make_sense() -> None:
    liquid = field([1, 1], "mm")
    with pytest.raises(ValueError, match="at least 1"):
        liquid_to_snow(liquid, 0.1)
    with pytest.raises(UnitsError, match="without a unit"):
        liquid_to_snow(liquid, units.Quantity(10, "cm"))


@pytest.mark.parametrize("unit", ["degC", "kg m-2 s-1", "nonsense"])
def test_refuses_what_is_not_water(unit: str) -> None:
    with pytest.raises(UnitsError, match="cannot become 'm'"):
        liquid_to_snow(field([1], unit), 10)


def test_refuses_a_field_without_units() -> None:
    with pytest.raises(UnitsError, match="has no 'units'"):
        liquid_to_snow(xr.DataArray([1.0]), 10)


def test_to_units_keeps_the_rest() -> None:
    warm = field([0, 100], "degC").assign_attrs(standard_name="air_temperature")
    kelvin = to_units(warm, "K")
    np.testing.assert_allclose(kelvin, [273.15, 373.15])
    assert kelvin.attrs == {"units": "K", "standard_name": "air_temperature"}
    assert kelvin.name == "field"
    assert warm.attrs["units"] == "degC"
    np.testing.assert_allclose(to_units(field([5], "mm"), "kg m-2"), [5])


def test_snow_fraction_accepts_other_units() -> None:
    share = estimate_snow_fraction(
        field([263.15, 273.15, 274.15, 283.15], "K"),
        frozen_fraction=field([8, 50, np.nan, np.nan], "percent"),
    )
    np.testing.assert_allclose(share, [1, 0.5, 1, 0])
    by_temperature = estimate_snow_fraction(field([0, 5, np.nan], "degC"))
    np.testing.assert_allclose(by_temperature, [1, 0, np.nan])
