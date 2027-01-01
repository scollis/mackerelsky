from __future__ import annotations

from typing import TYPE_CHECKING

import numpy as np
import pytest
import xarray as xr

from mackerelsky.core.errors import DataModelError
from mackerelsky.core.model import VARIABLES, Variable, add_variable, check_dataset

if TYPE_CHECKING:
    from collections.abc import Callable


def problems(ds: xr.Dataset, *, check_values: bool = False) -> str:
    with pytest.raises(DataModelError) as error:
        check_dataset(ds, check_values=check_values)
    return "\n".join(error.value.problems)


def test_every_kind_of_data_passes_unchanged(sample: xr.Dataset) -> None:
    before = sample.copy(deep=True)
    assert check_dataset(sample, check_values=True) is sample
    xr.testing.assert_identical(sample, before)


def test_all_problems_are_listed_together(point: xr.Dataset) -> None:
    point["snowfall"].attrs["units"] = "mm"
    del point.attrs["credit"]
    found = problems(point.drop_vars("latitude"))
    assert "'snowfall' is in 'mm', not 'm'" in found
    assert "'credit' is missing" in found
    assert "a point needs a single 'latitude'" in found


def test_unknown_variable(point: xr.Dataset) -> None:
    assert "'asnow' is not a registered variable" in problems(
        point.rename(snowfall="asnow")
    )


def test_added_variable_is_accepted(point: xr.Dataset) -> None:
    add_variable(Variable(name="made_up", units="1"))
    try:
        point["made_up"] = ("lead_time", np.zeros(5), {"units": "1"})
        check_dataset(point)
    finally:
        VARIABLES.remove("made_up")


def test_extra_dimension_needs_a_coordinate(point: xr.Dataset) -> None:
    deep = point.expand_dims(height=[10.0, 100.0])
    check_dataset(deep)
    assert "'height' has no coordinate" in problems(deep.drop_vars("height"))


def test_amount_needs_steps(point: xr.Dataset) -> None:
    assert "needs 'step_start'" in problems(point.drop_vars("step_start"))


def test_run_total_at_every_hour_is_refused(point: xr.Dataset) -> None:
    # A total since the start of the run makes every step begin at zero.
    totals = point.assign_coords(step_start=point["step_start"] * 0)
    assert "counted twice" in problems(totals)


def test_step_cannot_end_before_it_starts(point: xr.Dataset) -> None:
    swapped = point.assign_coords(
        step_start=point["step_end"], step_end=point["step_start"]
    )
    assert "ends before it starts" in problems(swapped)


def test_missing_data_marker_is_found(point: xr.Dataset) -> None:
    point["snowfall"][0, 0] = -9999
    check_dataset(point)
    assert "1 values outside" in problems(point, check_values=True)


def test_nan_is_accepted(point: xr.Dataset) -> None:
    point["snowfall"][0, 0] = np.nan
    check_dataset(point, check_values=True)


def test_wrong_valid_time(point: xr.Dataset) -> None:
    late = point.assign_coords(valid_time=point["valid_time"] + np.timedelta64(1, "h"))
    assert "'valid_time' is not" in problems(late)


def test_forecast_holds_one_run(point: xr.Dataset) -> None:
    runs = point.drop_vars("init_time").expand_dims(init_time=[0, 1])
    assert "a single 'init_time'" in problems(runs)


def test_repeated_observation_time(observation: xr.Dataset) -> None:
    repeated = observation.isel(time=[0, 0, 1])
    assert "must increase without repeats" in problems(repeated)


def test_area_needs_projection(area: xr.Dataset) -> None:
    assert "map projection" in problems(area.drop_vars("spatial_ref"))


def test_area_needs_both_dimensions(area: xr.Dataset) -> None:
    assert "needs the dimension 'x'" in problems(area.isel(x=0))


def test_route_needs_times(route: xr.Dataset) -> None:
    assert "a route needs 'time'" in problems(route.drop_vars("time"))


@pytest.mark.parametrize(
    ("change", "message"),
    [
        (lambda ds: ds.swap_dims(lead_time="step"), "'lead_time' along 'lead_time'"),
        (lambda ds: ds.expand_dims(time=[0]), "not a 'time' dimension"),
        (lambda ds: ds.drop_vars("valid_time"), "needs 'valid_time'"),
        (lambda ds: ds.assign_coords(step_end=0), "do not line up"),
    ],
)
def test_forecast_layout(
    point: xr.Dataset, change: Callable[[xr.Dataset], xr.Dataset], message: str
) -> None:
    point = point.assign_coords(step=("lead_time", np.arange(5)))
    assert message in problems(change(point))
