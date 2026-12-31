# Sample data

The `.zarr.zip` files are small pieces of real forecasts, so that the tests need
no network. Each holds two model runs from December 2026 at three by three grid
cells around Leadville airport, Colorado. The ensembles are cut to five members.

They come from the [dynamical.org catalog](https://dynamical.org/catalog/) under
[CC BY 4.0](https://creativecommons.org/licenses/by/4.0/):

- `hrrr_48h`: NOAA HRRR data processed by dynamical.org
- `gefs_35day`: NOAA GEFS data processed by dynamical.org
- `ecmwf_ens_15day`: ECMWF IFS ENS open data processed by dynamical.org, also
  under the ECMWF Terms of Use

Run `python tools/make_samples.py` to replace them with newer runs.
