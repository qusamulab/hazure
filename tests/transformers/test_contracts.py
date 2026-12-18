"""Transformer configuration, backends and edge cases."""

from __future__ import annotations

from typing import TYPE_CHECKING

import numpy as np
import pandas as pd
import pytest

from hazure import TimeSeries
from hazure.transformers import (
    CustomizedTransformer,
    DoubleRollingAggregate,
    PcaColumnError,
    PcaProjection,
    PcaReconstruction,
    PcaReconstructionError,
    RegressionResidual,
    Retrospect,
    RollingAggregate,
    SeasonalDecomposition,
    StandardScale,
    SumAll,
)
from tests.helpers import BACKENDS, make_native
from tests.transformers.helpers import (
    PROFILE,
    daily,
    daily_frame,
    flat,
    rank_one_frame,
)

if TYPE_CHECKING:
    from hazure import Transformer

# ---------------------------------------------------------------------------
# parameters
# ---------------------------------------------------------------------------


def configured_transformers() -> list[Transformer]:
    """One instance of every transformer, with non-default parameters."""
    return [
        RollingAggregate(
            window="7d",
            agg="quantile",
            agg_params={"q": [0.1, 0.9]},
            center=True,
            min_periods=2,
            closed="both",
        ),
        DoubleRollingAggregate(
            window=(3, 5),
            agg=("mean", "median"),
            agg_params=({"unused": 1}, None),
            center=False,
            min_periods=(1, 2),
            diff="abs_rel_diff",
        ),
        Retrospect(n_steps=3, step_size=2, till=1),
        StandardScale(),
        SeasonalDecomposition(period=7, trend=True, component="seasonal"),
        SumAll(),
        RegressionResidual(target="y"),
        PcaProjection(k=2),
        PcaReconstruction(k=3),
        PcaReconstructionError(k=4),
        PcaColumnError(k=5),
        CustomizedTransformer(
            transform_func=np.abs, transform_func_params={"out": None}
        ),
    ]


def test_clone_round_trips_every_transformer_parameter() -> None:
    for original in configured_transformers():
        copy = original.clone()
        assert copy.get_params() == original.get_params()
        assert repr(copy) == repr(original)


def test_get_params_names_every_constructor_parameter() -> None:
    assert set(RollingAggregate(window=2).get_params()) == {
        "window",
        "agg",
        "agg_params",
        "center",
        "min_periods",
        "closed",
    }
    assert set(DoubleRollingAggregate(window=2).get_params()) == {
        "window",
        "agg",
        "agg_params",
        "center",
        "min_periods",
        "diff",
    }


def test_clone_produces_an_unfitted_copy() -> None:
    original = SeasonalDecomposition(period=4).fit(daily(np.tile(PROFILE, 6)))
    assert original.fitted
    assert not original.clone().fitted


# ---------------------------------------------------------------------------
# backend independence
# ---------------------------------------------------------------------------


def test_a_widened_native_series_comes_back_as_a_native_frame() -> None:
    index = pd.date_range("2024-01-01", periods=4, freq="h", name="time")
    series = pd.Series([1.0, 2.0, 3.0, 4.0], index=index, name="x")
    lagged = Retrospect(n_steps=2).transform(series)
    assert list(lagged.columns) == ["t-0", "t-1"]
    assert lagged.index.equals(index)
    np.testing.assert_array_equal(lagged["t-1"], [np.nan, 1.0, 2.0, 3.0])


@pytest.mark.parametrize("backend", BACKENDS)
def test_a_transformer_returns_the_backend_it_was_given(backend: str) -> None:
    native = make_native(backend, np.arange(10.0))
    assert type(RollingAggregate(window=3).transform(native)) is type(native)


def test_every_backend_produces_the_same_rolling_aggregate() -> None:
    values = np.concatenate([np.zeros(8), np.full(4, 5.0)])
    results = [
        TimeSeries.from_any(
            DoubleRollingAggregate(window=3, diff="diff").transform(
                make_native(backend, values)
            )
        )
        for backend in BACKENDS
    ]
    for other in results[1:]:
        np.testing.assert_array_equal(other.values, results[0].values)
    assert int(np.nanargmax(results[0].values[:, 0])) == 8


def test_every_backend_produces_the_same_seasonal_residual() -> None:
    values = np.tile(PROFILE, 8)
    values[9] += 3.0
    results = [
        TimeSeries.from_any(
            SeasonalDecomposition(period=4).fit_transform(
                make_native(backend, values, freq="D")
            )
        )
        for backend in BACKENDS
    ]
    for other in results[1:]:
        np.testing.assert_allclose(other.values, results[0].values)
    assert int(np.argmax(np.abs(results[0].values[:, 0]))) == 9


def test_every_backend_produces_the_same_reconstruction_error() -> None:
    base = np.arange(12.0)
    other = 2.0 * base
    other[5] += 4.0
    frame = daily_frame({"a": base, "b": other})
    results = [
        TimeSeries.from_any(
            PcaReconstructionError(k=1).fit_transform(frame.to_native(backend=backend))
        )
        for backend in BACKENDS
    ]
    for other_result in results[1:]:
        np.testing.assert_allclose(other_result.values, results[0].values)
    assert int(np.argmax(results[0].values[:, 0])) == 5


# ---------------------------------------------------------------------------
# degenerate inputs
# ---------------------------------------------------------------------------


def empty_series(columns: int = 1) -> TimeSeries:
    """A series with no observations at all."""
    return TimeSeries.from_arrays(
        np.array([], dtype="datetime64[D]"),
        np.zeros((0, columns)),
        [f"c{i}" for i in range(columns)],
    )


def test_an_empty_series_survives_the_window_end_shift() -> None:
    result = DoubleRollingAggregate(window=2, center=False).run(empty_series())
    assert result.n_rows == 0


def test_an_empty_frame_sums_to_an_empty_series() -> None:
    assert SumAll().run(empty_series(2)).n_rows == 0


def test_a_seasonal_model_rejects_an_irregular_series_at_transform_time() -> None:
    model = SeasonalDecomposition(period=4).fit(daily(np.tile(PROFILE, 6)))
    irregular = TimeSeries.from_arrays(
        np.array(
            ["2024-03-01", "2024-03-02", "2024-03-05", "2024-03-06"],
            dtype="datetime64[D]",
        ),
        np.tile(PROFILE, 1),
    )
    with pytest.raises(ValueError, match="needs a regular time axis"):
        model.run(irregular)


def test_a_regression_residual_is_missing_where_no_row_is_complete() -> None:
    frame = daily_frame({"a": [1.0, 2.0, 3.0], "b": [2.0, 4.0, 6.0]})
    model = RegressionResidual(target="b").fit(frame)
    gappy = daily_frame({"a": [np.nan, np.nan], "b": [1.0, 2.0]})
    assert np.isnan(flat(model.run(gappy))).all()


def test_pca_is_missing_everywhere_when_no_row_is_complete() -> None:
    model = PcaReconstructionError(k=1).fit(rank_one_frame())
    gappy = daily_frame({"a": [np.nan, np.nan], "b": [1.0, 2.0]})
    assert np.isnan(flat(model.run(gappy))).all()
