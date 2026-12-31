"""Save the small samples of real data that the source tests read.

Run it by hand to refresh them: ``python tools/make_samples.py``. Then
update the times and expected values in ``tests/test_dynamical.py``.
"""

from __future__ import annotations

from pathlib import Path

import numpy as np
import zarr

from mackerelsky.core.places import Point
from mackerelsky.sources.dynamical import PRODUCTS, _nearest_cell, open_catalog

PLACE = Point(name="Leadville airport", latitude=39.22, longitude=-106.32)
HERE = Path(__file__).parents[1] / "tests" / "data"


def save(name: str) -> None:
    """Save two runs of three by three cells, with up to five members."""
    product = PRODUCTS[name]
    opened = open_catalog(product.dataset)
    fields = sorted({field for group in product.fields.values() for field in group})
    ds = opened.dataset[fields].isel(init_time=slice(-2, None))
    ds = ds.isel(
        {dim: slice(i - 1, i + 2) for dim, i in _nearest_cell(ds, PLACE).items()}
    )
    if "ensemble_member" in ds.dims:
        ds = ds.isel(ensemble_member=slice(5))
    ds = ds.drop_vars(["expected_forecast_length", "ingested_forecast_length"]).load()
    for variable in ds.variables.values():
        variable.encoding = {}
    ds.attrs = {
        "credit": product.info.credit,
        "license": product.info.license,
        "dataset": product.dataset,
        "dataset_version": opened.version,
        "note": "Cut down for tests",
    }
    path = HERE / f"{name.removeprefix('dynamical.')}.zarr.zip"
    path.unlink(missing_ok=True)
    chunks = {str(v): {"chunks": ds[v].shape} for v in ds.data_vars}
    with zarr.storage.ZipStore(path, mode="w") as store:
        ds.to_zarr(store, encoding=chunks, consolidated=False)
    print(path.name, path.stat().st_size, np.datetime_as_string(ds.init_time, "h"))


if __name__ == "__main__":
    for source in PRODUCTS:
        save(source)
