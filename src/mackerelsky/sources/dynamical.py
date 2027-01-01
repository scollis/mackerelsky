"""Forecasts from the dynamical.org catalog, read a few cells at a time.

The catalog serves each model as one large Zarr dataset, so a point needs only
a small download. Each source here is the same class with a different
`Product`, which says where the fields are and how to convert them.
"""

from __future__ import annotations

import dataclasses
import datetime as dt
from typing import TYPE_CHECKING

import numpy as np
import pyproj
import xarray as xr

from ..core.errors import MackerelskyError
from ..core.interfaces import SOURCES, Request, SourceInfo
from ..core.model import VARIABLES, check_dataset
from ..core.places import Point

if TYPE_CHECKING:
    from collections.abc import Callable, Mapping, Sequence

RECENT_RUNS = 40
_CREDIT = "{model} data processed by dynamical.org"
_WINDS = {"wind_east_10m", "wind_north_10m"}


@dataclasses.dataclass(frozen=True, kw_only=True)
class Product:
    """One dataset in the catalog and how it maps to the data model.

    Parameters
    ----------
    dataset
        The dataset's name in the catalog.
    info
        What the source offers.
    fields
        The catalog field, or fields, behind each variable.
    may_be_blank
        Variables that are blank for good reason, such as a frozen fraction
        when nothing falls. They do not count when judging whether a run is
        ready.
    grid_winds
        Whether winds follow the model grid instead of true east and north.
    """

    dataset: str
    info: SourceInfo
    fields: Mapping[str, tuple[str, ...]]
    may_be_blank: frozenset[str] = frozenset({"frozen_fraction"})
    grid_winds: bool = False


@dataclasses.dataclass(frozen=True)
class Opened:
    """A catalog dataset and the version of it that was opened."""

    dataset: xr.Dataset
    version: str


def open_catalog(name: str) -> Opened:
    """Open the current version of a catalog dataset, without reading fields."""
    import dynamical_catalog  # noqa: PLC0415  Slow to import, and only used here.

    repository = dynamical_catalog.get_repository(name)
    session = repository.readonly_session("main")
    dataset = xr.open_zarr(session.store, consolidated=False, chunks=None)
    return Opened(dataset, session.snapshot_id)


class DynamicalSource:
    """A forecast from the dynamical.org catalog.

    One instance reads one version of the dataset, so every field in a report
    comes from the same state of it. Make a new instance to see newer runs.

    Parameters
    ----------
    product
        Which dataset to read.
    opener
        Opens a dataset by name. Tests replace it to avoid the network.
    """

    def __init__(
        self, product: Product, opener: Callable[[str], Opened] = open_catalog
    ) -> None:
        self.product = product
        self._opener = opener
        self._opened: Opened | None = None
        self._loaded: dict[tuple[dt.datetime, Point, frozenset[str]], xr.Dataset] = {}

    def describe(self) -> SourceInfo:
        """Say what the source offers, without using the network."""
        return self.product.info

    def runs(self, now: dt.datetime) -> Sequence[dt.datetime]:
        """List the start times of recent model runs, newest first."""
        times = self._catalog().dataset["init_time"].values
        past = np.sort(times[times <= _to_numpy(now)])[::-1]
        return [_from_numpy(time) for time in past[:RECENT_RUNS]]

    def is_ready(self, run: dt.datetime, request: Request) -> bool:
        """Say whether a run is filled in at the place, for every member and step."""
        if _to_numpy(run) not in self._catalog().dataset["init_time"].values:
            return False
        ds = _within(self._load(run, request), request)
        if ds.sizes["lead_time"] == 0:
            return False
        fields = {
            field
            for name in request.variables - self.product.may_be_blank
            for field in self.product.fields[name]
        }
        return all(bool(ds[field].notnull().all()) for field in fields)

    def open(self, request: Request) -> xr.Dataset:
        """Return the requested data for the request's run.

        Steps cut by the start or end of the request keep only the share of
        precipitation or snowfall that falls inside it. The catalog gives these
        as an average rate over each step, so that share is exact for the data.
        """
        if request.run is None:
            msg = f"{self.product.info.title}: choose a model run before opening it"
            raise MackerelskyError(msg)
        raw = _within(self._load(request.run, request), request)
        ds = xr.Dataset(coords=raw.coords)
        seconds = (raw["step_end"] - raw["step_start"]) / np.timedelta64(1, "s")
        for name in sorted(request.variables - _WINDS):
            [field] = self.product.fields[name]
            ds[name] = _convert(name, raw[field], seconds)
        for name in sorted(request.variables & _WINDS):
            ds[name] = self._wind(name, raw)
        for name in request.variables:
            variable = VARIABLES.get(name)
            ds[name].attrs = {"units": variable.units}
            if variable.standard_name:
                ds[name].attrs["standard_name"] = variable.standard_name
        info = self.product.info
        ds.attrs = {
            "source": info.title,
            "credit": info.credit,
            "license": info.license,
            "fetched_at": f"{dt.datetime.now(dt.UTC):%Y-%m-%dT%H:%MZ}",
            "dataset": self.product.dataset,
            "dataset_version": self._catalog().version,
        }
        return check_dataset(ds, check_values=True)

    def _catalog(self) -> Opened:
        if self._opened is None:
            self._opened = self._opener(self.product.dataset)
        return self._opened

    def _load(self, run: dt.datetime, request: Request) -> xr.Dataset:
        """Download one run at the place. Repeat calls reuse the download."""
        place = request.place
        if not isinstance(place, Point):
            msg = f"{self.product.info.title}: only points are supported so far"
            raise MackerelskyError(msg)
        key = (run, place, request.variables)
        if key not in self._loaded:
            fields = sorted(
                {f for name in request.variables for f in self.product.fields[name]}
            )
            ds = self._catalog().dataset.sel(init_time=_to_numpy(run))
            ds = ds[fields].isel(_nearest_cell(ds, place)).load()
            self._loaded[key] = _with_steps(ds)
        return self._loaded[key]

    def _wind(self, name: str, raw: xr.Dataset) -> xr.DataArray:
        u, v = (raw[field] for field in self.product.fields[name])
        if self.product.grid_winds:
            north_x, north_y = _grid_north(
                raw, float(raw["latitude"]), float(raw["longitude"])
            )
        else:
            north_x, north_y = 0.0, 1.0
        if name == "wind_north_10m":
            return u * north_x + v * north_y
        return u * north_y - v * north_x


def _with_steps(raw: xr.Dataset) -> xr.Dataset:
    """Keep the coordinates of the data model and add the time steps."""
    names = {"ensemble_member": "member"} if "ensemble_member" in raw.dims else {}
    keep = {"init_time", "lead_time", "ensemble_member", "latitude", "longitude"}
    ds = raw.drop_vars(set(raw.coords) - keep - {"spatial_ref"}).rename(names)
    lead = ds["lead_time"].astype("timedelta64[ns]").values
    ds = ds.assign_coords(
        lead_time=lead,
        step_start=("lead_time", np.concatenate([lead[:1], lead[:-1]])),
        step_end=("lead_time", lead),
    )
    return ds.assign_coords(valid_time=ds["init_time"] + ds["lead_time"])


def _within(ds: xr.Dataset, request: Request) -> xr.Dataset:
    """Keep the steps that overlap the request, and cut the ones at its edges."""
    start = _to_numpy(request.start) - ds["init_time"].values
    end = _to_numpy(request.end) - ds["init_time"].values
    begins, ends = ds["step_start"].values, ds["step_end"].values
    # A run's first moment has no length, so it is left out as well.
    ds = ds.isel(lead_time=(ends > start) & (begins < end) & (ends > begins))
    return ds.assign_coords(
        step_start=ds["step_start"].clip(min=start),
        step_end=ds["step_end"].clip(max=end),
    )


def _convert(name: str, field: xr.DataArray, seconds: xr.DataArray) -> xr.DataArray:
    if VARIABLES.get(name).step == "amount":
        return field * seconds
    if name == "frozen_fraction":
        # Negative percentages mean that nothing falls. Tiny ones are rounding.
        return (field.where(field >= -0.1) / 100).clip(0, 1)
    if name == "precipitation_type":
        return field.where(field != 255)
    return field


def _nearest_cell(ds: xr.Dataset, place: Point) -> dict[str, int]:
    if "x" not in ds.dims:
        # Longitude wraps, so 179.9 is close to -180.
        east = (ds["longitude"].values - place.longitude + 180) % 360 - 180
        return {
            "latitude": int(np.abs(ds["latitude"].values - place.latitude).argmin()),
            "longitude": int(np.abs(east).argmin()),
        }
    x, y = _projection(ds).transform(place.longitude, place.latitude)
    cell = {}
    for dim, value in (("x", x), ("y", y)):
        distance = np.abs(ds[dim].values - value)
        spacing = abs(float(ds[dim][1] - ds[dim][0]))
        if not distance.min() <= spacing:
            msg = f"{place.name} is outside the area this model covers"
            raise MackerelskyError(msg)
        cell[dim] = int(distance.argmin())
    return cell


def _projection(ds: xr.Dataset) -> pyproj.Transformer:
    crs = pyproj.CRS.from_wkt(ds["spatial_ref"].attrs["crs_wkt"])
    return pyproj.Transformer.from_crs("EPSG:4326", crs, always_xy=True)


def _grid_north(
    ds: xr.Dataset, latitude: float, longitude: float
) -> tuple[float, float]:
    """Return true north as a direction on the model grid."""
    x, y = _projection(ds).transform(
        [longitude, longitude], [latitude, latitude + 0.01]
    )
    length = np.hypot(x[1] - x[0], y[1] - y[0])
    return float((x[1] - x[0]) / length), float((y[1] - y[0]) / length)


def _to_numpy(time: dt.datetime) -> np.datetime64:
    return np.datetime64(time.astimezone(dt.UTC).replace(tzinfo=None), "ns")


def _from_numpy(time: np.datetime64) -> dt.datetime:
    seconds = (time - np.datetime64(0, "s")) / np.timedelta64(1, "s")
    return dt.datetime.fromtimestamp(float(seconds), dt.UTC)


def _fields(gust: str, **more: tuple[str, ...]) -> dict[str, tuple[str, ...]]:
    winds = ("wind_u_10m", "wind_v_10m")
    return {
        "temperature_2m": ("temperature_2m",),
        "precipitation": ("precipitation_surface",),
        "wind_gust": (gust,),
        "wind_east_10m": winds,
        "wind_north_10m": winds,
        **more,
    }


_FROZEN = ("percent_frozen_precipitation_surface",)
_HRRR = _fields(
    "wind_gust_surface", frozen_fraction=_FROZEN, snowfall=("snowfall_surface",)
)
_GEFS = _fields("wind_gust_surface", frozen_fraction=_FROZEN)
_ENS = _fields(
    "wind_gust_10m", precipitation_type=("categorical_precipitation_type_surface",)
)

PRODUCTS: dict[str, Product] = {
    "dynamical.hrrr_48h": Product(
        dataset="noaa-hrrr-forecast-48-hour",
        info=SourceInfo(
            title="HRRR",
            kind="forecast",
            variables=frozenset(_HRRR),
            credit=_CREDIT.format(model="NOAA HRRR"),
            license="CC BY 4.0",
            horizon=dt.timedelta(hours=48),
            max_age=dt.timedelta(hours=18),
            publish_delay=dt.timedelta(hours=2),
        ),
        fields=_HRRR,
        grid_winds=True,
    ),
    "dynamical.gefs_35day": Product(
        dataset="noaa-gefs-forecast-35-day",
        info=SourceInfo(
            title="GEFS",
            kind="forecast",
            variables=frozenset(_GEFS),
            credit=_CREDIT.format(model="NOAA GEFS"),
            license="CC BY 4.0",
            members=31,
            horizon=dt.timedelta(days=35),
            max_age=dt.timedelta(hours=48),
            publish_delay=dt.timedelta(hours=7),
        ),
        fields=_GEFS,
    ),
    "dynamical.ecmwf_ens_15day": Product(
        dataset="ecmwf-ifs-ens-forecast-15-day-0-25-degree",
        info=SourceInfo(
            title="ECMWF ENS",
            kind="forecast",
            variables=frozenset(_ENS),
            credit=_CREDIT.format(model="ECMWF IFS ENS open"),
            license="CC BY 4.0 and the ECMWF Terms of Use",
            members=51,
            horizon=dt.timedelta(days=15),
            max_age=dt.timedelta(hours=48),
            publish_delay=dt.timedelta(hours=9),
        ),
        fields=_ENS,
    ),
}
"""The built-in products, by source name. Delays were measured in December 2026."""


def _factory(product: Product) -> Callable[[], DynamicalSource]:
    return lambda: DynamicalSource(product)


for _name, _product in PRODUCTS.items():
    SOURCES.add(_name, _factory(_product))
