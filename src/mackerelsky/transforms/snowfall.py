"""Snow depth from precipitation, for models that do not forecast snowfall."""

from __future__ import annotations

import dataclasses
from typing import TYPE_CHECKING

import xarray as xr

from ..core.errors import MackerelskyError
from ..core.interfaces import TRANSFORMS, Needs
from ..core.model import VARIABLES

if TYPE_CHECKING:
    from collections.abc import Mapping

NOTHING_FALLS = 0
SNOW_SHARE: Mapping[int, float] = {5: 1.0, 6: 1.0, 7: 0.5}
"""How much counts as snow for WMO types 5 (snow), 6 (wet snow) and 7 (rain and
snow mixed). Other types, such as freezing rain or ice pellets, add no snow."""


@TRANSFORMS.register("snowfall_from_precipitation")
@dataclasses.dataclass(frozen=True, kw_only=True)
class SnowfallFromPrecipitation:
    """Turn precipitation into snow depth with one fixed snow ratio.

    Models give the precipitation type for a moment, but the precipitation as
    a total over hours. So the type can be blank although something fell. The
    temperature then decides.

    The frozen fraction also decides nothing in cold air. GEFS marks "nothing
    falls" with a negative number and then interpolates it into nearby cells,
    which leaves fractions such as 0.08 at -10 degrees C. Treating cold
    precipitation as all snow avoids that, but counts freezing rain in such
    air as snow.

    Parameters
    ----------
    snow_ratio
        Depth of new snow divided by the depth of its melted water. It has no
        default because it changes the answer in proportion. About 10 is
        common for wet snow, and 15 to 30 for cold mountain snow.
    all_snow_below_c
        At or below this temperature the frozen fraction is taken as 1.
    snow_below_c
        At or below this temperature precipitation of no stated type is snow.
    """

    snow_ratio: float
    all_snow_below_c: float = -3.0
    snow_below_c: float = 1.0

    def __post_init__(self) -> None:
        """Refuse a ratio that cannot be right."""
        if not 1 <= self.snow_ratio <= 100:
            msg = f"snow_ratio must be between 1 and 100, not {self.snow_ratio}"
            raise ValueError(msg)

    @property
    def needs(self) -> Needs:
        """Variables the dataset must have."""
        kind = frozenset({"frozen_fraction", "precipitation_type"})
        return frozenset({"precipitation", "temperature_2m", kind})

    @property
    def provides(self) -> frozenset[str]:
        """Variables the transform adds."""
        return frozenset({"snowfall"})

    def __call__(self, ds: xr.Dataset) -> xr.Dataset:
        """Return a new dataset with the added variables."""
        if "snowfall" in ds:
            msg = f"{ds.attrs.get('source')} already has snowfall"
            raise MackerelskyError(msg)
        temperature = ds["temperature_2m"]
        by_temperature = (temperature <= self.snow_below_c).astype(float)
        if "precipitation_type" in ds:
            kind = ds["precipitation_type"]
            share = xr.zeros_like(kind, dtype=float)
            for code, value in SNOW_SHARE.items():
                share = share.where(kind != code, value)
            share = share.where(kind.notnull() & (kind != NOTHING_FALLS))
        else:
            share = ds["frozen_fraction"]
            share = share.where(temperature > self.all_snow_below_c, 1.0)
        share = share.fillna(by_temperature)
        # One kg of water on a square metre is 1 mm deep.
        depth = ds["precipitation"] * share * self.snow_ratio / 1000
        # A missing temperature must not turn into "no snow".
        depth = depth.where(temperature.notnull() | (ds["precipitation"] == 0))
        variable = VARIABLES.get("snowfall")
        depth.attrs = {
            "units": variable.units,
            "standard_name": variable.standard_name,
            "comment": (
                f"Estimated from precipitation with a snow ratio of {self.snow_ratio:g}"
            ),
        }
        return ds.assign(snowfall=depth)
