"""Functions that make new fields, with units checked and converted.

Each function takes fields whose ``units`` attribute follows the CF
conventions, in any suitable unit, and returns a field in the units of the data
model with its CF standard name where one exists. MetPy and Pint do the unit
work, so a field in the wrong kind of unit is an error and not a wrong number.

They work on any shape of data, in a notebook as well as in a recipe. To use
one in a recipe, wrap it in a transform, as `mackerelsky.transforms.snowfall`
does.
"""

from __future__ import annotations

from typing import TYPE_CHECKING

# This import adds ``.metpy`` to xarray objects.
import metpy.xarray  # noqa: F401  pylint: disable=unused-import
import pint
import xarray as xr
from metpy.units import units

from .core.errors import UnitsError
from .core.model import VARIABLES

if TYPE_CHECKING:
    from collections.abc import Mapping

WATER_DENSITY = units.Quantity(1000, "kg m-3")
"""The density that makes 1 kg of water on a square metre 1 mm deep."""

SNOW_SHARE: Mapping[int, float] = {5: 1.0, 6: 1.0, 7: 0.5}
"""How much counts as snow for WMO types 5 (snow), 6 (wet snow) and 7 (rain and
snow mixed). Other types, such as freezing rain or ice pellets, add no snow."""

_NOTHING_FALLS = 0


def to_units(field: xr.DataArray, unit: str) -> xr.DataArray:
    """Convert a field to another unit.

    Water given as mass per area, such as ``kg m-2``, can also become a depth,
    such as ``mm``, and the other way round.

    Parameters
    ----------
    field
        The field, with its unit in the ``units`` attribute.
    unit
        The unit to convert to, such as ``"inch"`` or ``"m s-1"``.

    Raises
    ------
    UnitsError
        If the field cannot be expressed in that unit.
    """
    name = _name(field)
    try:
        quantity = _quantify(field)
        target = units.Unit(unit)
        change = quantity.data.dimensionality / target.dimensionality
        if change == WATER_DENSITY.dimensionality:
            quantity = quantity / WATER_DENSITY
        elif 1 / change == WATER_DENSITY.dimensionality:
            quantity = quantity * WATER_DENSITY
        values = quantity.metpy.convert_units(target).metpy.dequantify()
    except pint.PintError as error:
        msg = f"{name} in {field.attrs.get('units')!r} cannot become {unit!r}: {error}"
        raise UnitsError(msg) from error
    values.attrs = {**field.attrs, "units": unit}
    result: xr.DataArray = values.rename(field.name)
    return result


def liquid_to_snow(
    liquid: xr.DataArray,
    snow_ratio: float | xr.DataArray | pint.Quantity,
    *,
    snow_fraction: float | xr.DataArray = 1.0,
) -> xr.DataArray:
    """Turn liquid precipitation into the depth of new snow.

    Parameters
    ----------
    liquid
        Precipitation as mass per area or as a depth of water, such as
        ``kg m-2``, ``mm`` or ``inch``.
    snow_ratio
        Depth of new snow divided by the depth of its melted water. About 10 is
        common for wet snow, and 15 to 30 for cold mountain snow. It can be a
        field, so that it changes with time, place or ensemble member.
    snow_fraction
        The share of the precipitation that is snow, from 0 to 1. See
        `estimate_snow_fraction`.

    Returns
    -------
    xarray.DataArray
        Snow depth in metres, named ``snowfall``. Its ``comment`` attribute
        says which ratio was used.

    Raises
    ------
    UnitsError
        If ``liquid`` is not an amount of water or ``snow_ratio`` has a unit.
    ValueError
        If a snow ratio is below 1, which would make snow denser than water.
    """
    variable = VARIABLES.get("snowfall")
    ratio = _ratio(snow_ratio)
    if bool((ratio < 1).any()):
        msg = f"snow_ratio must be at least 1, not {float(ratio.min()):g}"
        raise ValueError(msg)
    depth = to_units(liquid, variable.units) * ratio * snow_fraction
    used = "a varying snow ratio"
    if ratio.ndim == 0:
        used = f"a snow ratio of {float(ratio):g}"
    depth.attrs = {
        "units": variable.units,
        "standard_name": variable.standard_name,
        "comment": f"Estimated from precipitation with {used}",
    }
    return depth.rename("snowfall")


def estimate_snow_fraction(
    temperature: xr.DataArray,
    *,
    frozen_fraction: xr.DataArray | None = None,
    precipitation_type: xr.DataArray | None = None,
    all_snow_below_c: float = -3.0,
    snow_below_c: float = 1.0,
) -> xr.DataArray:
    """Estimate how much of the precipitation is snow.

    Models give the kind of precipitation for a moment, but its amount over
    hours. So the kind can be blank although something fell. The temperature
    then decides.

    It also decides over the frozen fraction in cold air. GEFS marks "nothing
    falls" with a negative number and then interpolates it into nearby cells,
    which leaves fractions such as 0.08 at -10 degrees C. Treating cold
    precipitation as all snow avoids that, but counts freezing rain in such air
    as snow.

    Parameters
    ----------
    temperature
        Air temperature near the ground, in any temperature unit.
    frozen_fraction
        The model's frozen share of precipitation, as a fraction or in percent.
    precipitation_type
        WMO precipitation type codes. They are used instead of the frozen
        fraction when both are given.
    all_snow_below_c
        At or below this temperature, in degrees C, a frozen fraction is taken
        as 1.
    snow_below_c
        At or below this temperature, in degrees C, precipitation of no stated
        kind is snow.

    Returns
    -------
    xarray.DataArray
        The share from 0 to 1. It is missing where the temperature is missing.
    """
    celsius = to_units(temperature, "degC")
    share = (celsius <= snow_below_c).astype(float)
    if precipitation_type is not None:
        kind = precipitation_type
        stated = xr.zeros_like(kind, dtype=float)
        for code, value in SNOW_SHARE.items():
            stated = stated.where(kind != code, value)
        stated = stated.where(kind.notnull() & (kind != _NOTHING_FALLS))
        share = stated.fillna(share)
    elif frozen_fraction is not None:
        stated = to_units(frozen_fraction, "1")
        share = stated.where(celsius > all_snow_below_c, 1.0).fillna(share)
    share = share.where(celsius.notnull())
    share.attrs = {"units": "1", "long_name": "share of precipitation that is snow"}
    return share.rename("snow_fraction")


def _name(field: xr.DataArray) -> str:
    return "the field" if field.name is None else str(field.name)


def _quantify(field: xr.DataArray) -> xr.DataArray:
    if "units" not in field.attrs and not isinstance(field.data, pint.Quantity):
        msg = f"{_name(field)} has no 'units' attribute"
        raise UnitsError(msg)
    quantity: xr.DataArray = field.metpy.quantify()
    return quantity


def _ratio(value: float | xr.DataArray | pint.Quantity) -> xr.DataArray:
    if isinstance(value, xr.DataArray):
        # A plain field of numbers is fine, because a ratio has no unit.
        return to_units(value.assign_attrs(units=value.attrs.get("units", "1")), "1")
    try:
        return xr.DataArray(units.Quantity(value).to("dimensionless").magnitude)
    except pint.PintError as error:
        msg = f"snow_ratio is a plain number, without a unit: {error}"
        raise UnitsError(msg) from error
