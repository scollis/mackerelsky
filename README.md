# mackerelsky

[![Actions Status][actions-badge]][actions-link]
[![Documentation Status][rtd-badge]][rtd-link]

[![PyPI version][pypi-version]][pypi-link]
[![Conda-Forge][conda-badge]][conda-link]
[![PyPI platforms][pypi-platforms]][pypi-link]

[![GitHub Discussion][github-discussions-badge]][github-discussions-link]

[![Coverage][coverage-badge]][coverage-link]

<!-- SPHINX-START -->

MackerelSky makes forecast graphics and reports from public weather data. Each
report is described by one YAML file, called a recipe.

## Make a report

MackerelSky is at an early stage and has one recipe so far: the chances of snow
at a point over the next 14 days, from HRRR, GEFS and ECMWF ENS.

```bash
pip install git+https://github.com/scollis/mackerelsky
mackerelsky run snow_chances_14day
```

That writes a PDF for Leadville, Colorado, and a copy of the recipe that records
which model runs were used. To use another place and snow ratio:

```bash
mackerelsky run snow_chances_14day \
  --place "Burlington, Vermont" 44.47 -73.15 America/New_York \
  --set snow_ratio=12
```

The snow ratio is the depth of new snow for each unit of melted water. GEFS and
ECMWF ENS do not forecast snow depth, so their totals are in proportion to it.
The recipe's value of 15 is only a starting point.

`--as-of 2026-12-20T08:00Z` makes the report as it would have been at a past
time, and `--run gefs=2026-12-31T00:00Z` uses one exact model run. To make your
own report, copy a recipe file, change it, and give its path to
`mackerelsky run`.

<!-- prettier-ignore-start -->
[actions-badge]:            https://github.com/potofgrass/mackerelsky/actions/workflows/ci.yml/badge.svg
[actions-link]:             https://github.com/potofgrass/mackerelsky/actions
[conda-badge]:              https://img.shields.io/conda/vn/conda-forge/mackerelsky
[conda-link]:               https://github.com/conda-forge/mackerelsky-feedstock
[github-discussions-badge]: https://img.shields.io/static/v1?label=Discussions&message=Ask&color=blue&logo=github
[github-discussions-link]:  https://github.com/potofgrass/mackerelsky/discussions
[pypi-link]:                https://pypi.org/project/mackerelsky/
[pypi-platforms]:           https://img.shields.io/pypi/pyversions/mackerelsky
[pypi-version]:             https://img.shields.io/pypi/v/mackerelsky
[rtd-badge]:                https://readthedocs.org/projects/mackerelsky/badge/?version=latest
[rtd-link]:                 https://mackerelsky.readthedocs.io/en/latest/?badge=latest
[coverage-badge]:           https://codecov.io/github/potofgrass/mackerelsky/branch/main/graph/badge.svg
[coverage-link]:            https://codecov.io/github/potofgrass/mackerelsky

<!-- prettier-ignore-end -->
