"""Snow depth from precipitation, for models that do not forecast snowfall."""

from __future__ import annotations

import dataclasses
from typing import TYPE_CHECKING

from ..core.errors import MackerelskyError
from ..core.interfaces import TRANSFORMS, Needs

if TYPE_CHECKING:
    import xarray as xr


@TRANSFORMS.register("snowfall_from_precipitation")
@dataclasses.dataclass(frozen=True, kw_only=True)
class SnowfallFromPrecipitation:
    """Add snowfall with `mackerelsky.convert.liquid_to_snow`.

    Parameters
    ----------
    snow_ratio
        Depth of new snow divided by the depth of its melted water. It has no
        default because it changes the answer in proportion.
    all_snow_below_c, snow_below_c
        Temperature limits, explained at `mackerelsky.convert.estimate_snow_fraction`.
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
        # Slow to import, and a recipe is checked without using it.
        from ..convert import estimate_snow_fraction, liquid_to_snow  # noqa: PLC0415

        if "snowfall" in ds:
            msg = f"{ds.attrs.get('source')} already has snowfall"
            raise MackerelskyError(msg)
        liquid = ds["precipitation"]
        share = estimate_snow_fraction(
            ds["temperature_2m"],
            frozen_fraction=ds.get("frozen_fraction"),
            precipitation_type=ds.get("precipitation_type"),
            all_snow_below_c=self.all_snow_below_c,
            snow_below_c=self.snow_below_c,
        )
        # Nothing fell, so a missing temperature does not matter.
        share = share.where(liquid != 0, 0)
        return ds.assign(
            snowfall=liquid_to_snow(liquid, self.snow_ratio, snow_fraction=share)
        )
