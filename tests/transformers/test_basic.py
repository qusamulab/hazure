"""Lags, scaling, sums and custom transformations."""

from __future__ import annotations

import numpy as np
import pytest

from hazure import TimeSeries
from hazure.transformers import (
    CustomizedTransformer,
    Retrospect,
    StandardScale,
    SumAll,
)
from tests.transformers.helpers import (
    applied,
    daily,
    daily_frame,
    flat,
)


def test_retrospect_produces_the_exact_lag_matrix() -> None:
    result = Retrospect(n_steps=3, step_size=2, till=1).run(
        daily([0.0, 1.0, 2.0, 3.0, 4.0, 5.0])
    )
    assert result.columns == ("t-1", "t-3", "t-5")
    np.testing.assert_array_equal(
        result.values,
        [
            [np.nan, np.nan, np.nan],
            [0.0, np.nan, np.nan],
            [1.0, np.nan, np.nan],
            [2.0, 0.0, np.nan],
            [3.0, 1.0, np.nan],
            [4.0, 2.0, 0.0],
        ],
    )


def test_retrospect_defaults_to_the_current_observation() -> None:
    result = Retrospect().run(daily([1.0, 2.0, 3.0]))
    assert result.columns == ("t-0",)
    np.testing.assert_array_equal(flat(result), [1.0, 2.0, 3.0])


def test_retrospect_can_look_ahead() -> None:
    """A negative lag is a forward shift, and says so in the column name."""
    result = Retrospect(n_steps=2, till=-1).run(daily([1.0, 2.0, 3.0]))
    assert result.columns == ("t+1", "t-0")
    np.testing.assert_array_equal(
        result.values, [[2.0, 1.0], [3.0, 2.0], [np.nan, 3.0]]
    )


def test_a_lag_longer_than_the_series_is_all_missing() -> None:
    result = Retrospect(n_steps=1, till=9).run(daily([1.0, 2.0, 3.0]))
    assert np.isnan(flat(result)).all()


def test_retrospect_needs_a_regular_time_axis() -> None:
    irregular = TimeSeries.from_arrays(
        np.array(["2024-01-01", "2024-01-02", "2024-01-05"], dtype="datetime64[D]"),
        np.array([1.0, 2.0, 3.0]),
    )
    with pytest.raises(ValueError, match="needs a regular time axis"):
        Retrospect().run(irregular)


def test_retrospect_rejects_a_non_positive_step() -> None:
    with pytest.raises(ValueError, match="step_size must be at least 1"):
        Retrospect(n_steps=2, step_size=0).run(daily([1.0, 2.0, 3.0]))


def test_retrospect_rejects_a_non_positive_number_of_steps() -> None:
    with pytest.raises(ValueError, match="n_steps must be at least 1"):
        Retrospect(n_steps=0).run(daily([1.0, 2.0, 3.0]))


def test_retrospect_qualifies_its_column_names_under_fan_out() -> None:
    frame = daily_frame({"a": [1.0, 2.0, 3.0], "b": [4.0, 5.0, 6.0]})
    result = Retrospect(n_steps=2).run(frame)
    assert result.columns == ("a_t-0", "a_t-1", "b_t-0", "b_t-1")


# ---------------------------------------------------------------------------
# StandardScale
# ---------------------------------------------------------------------------


def test_standard_scale_centres_and_scales_by_the_sample_deviation() -> None:
    result = StandardScale().run(daily([1.0, 2.0, 3.0, 4.0, 5.0]))
    expected = (np.arange(1.0, 6.0) - 3.0) / np.sqrt(2.5)
    np.testing.assert_allclose(flat(result), expected)


def test_standard_scale_leaves_a_constant_series_at_zero() -> None:
    """A series with no spread is centred but not divided by zero."""
    result = StandardScale().run(daily([7.0, 7.0, 7.0]))
    np.testing.assert_array_equal(flat(result), [0.0, 0.0, 0.0])


def test_standard_scale_handles_a_single_observation() -> None:
    result = StandardScale().run(daily([7.0]))
    np.testing.assert_array_equal(flat(result), [0.0])


def test_standard_scale_ignores_missing_observations() -> None:
    result = StandardScale().run(daily([1.0, np.nan, 5.0]))
    np.testing.assert_allclose(
        flat(result), [-1.0 / np.sqrt(2), np.nan, 1 / np.sqrt(2)]
    )


def test_standard_scale_passes_an_all_missing_series_through() -> None:
    result = StandardScale().run(daily([np.nan, np.nan]))
    assert np.isnan(flat(result)).all()


def test_standard_scale_has_no_parameters_and_needs_no_fitting() -> None:
    assert StandardScale().get_params() == {}
    assert StandardScale().fitted
    assert repr(StandardScale()) == "StandardScale()"


def test_standard_scale_scales_each_column_separately() -> None:
    frame = daily_frame({"small": [1.0, 2.0, 3.0], "large": [100.0, 200.0, 300.0]})
    result = StandardScale().run(frame)
    np.testing.assert_allclose(result.values[:, 0], result.values[:, 1])


# ---------------------------------------------------------------------------
# SumAll
# ---------------------------------------------------------------------------


def test_sum_all_adds_the_columns() -> None:
    frame = daily_frame({"a": [1.0, 2.0], "b": [10.0, 20.0], "c": [100.0, 200.0]})
    result = SumAll().run(frame)
    assert result.columns == ("sum",)
    np.testing.assert_array_equal(flat(result), [111.0, 222.0])


def test_sum_all_propagates_a_missing_observation() -> None:
    frame = daily_frame({"a": [1.0, 2.0], "b": [np.nan, 20.0]})
    np.testing.assert_array_equal(flat(SumAll().run(frame)), [np.nan, 22.0])


def test_sum_all_has_no_parameters_and_needs_no_fitting() -> None:
    assert SumAll().get_params() == {}
    assert SumAll().fitted


# ---------------------------------------------------------------------------
# CustomizedTransformer
# ---------------------------------------------------------------------------


def test_a_customized_transformer_receives_the_value_matrix() -> None:
    seen: list[tuple[int, ...]] = []

    def spread(values: np.ndarray) -> np.ndarray:
        seen.append(values.shape)
        return values.max(axis=1) - values.min(axis=1)

    frame = daily_frame({"a": [1.0, 2.0], "b": [4.0, 8.0]})
    result = CustomizedTransformer(transform_func=spread).run(frame)
    assert seen == [(2, 2)]
    np.testing.assert_array_equal(flat(result), [3.0, 6.0])


def test_a_customized_transformer_needs_no_fitting_without_a_fit_func() -> None:
    assert CustomizedTransformer(transform_func=lambda values: values).fitted


def test_a_customized_transformer_learns_parameters_from_fit_func() -> None:
    frame = daily_frame({"a": [1.0, 3.0], "b": [5.0, 7.0]})
    model = CustomizedTransformer(
        transform_func=lambda values, centre: values.sum(axis=1) - centre,
        fit_func=lambda values: {"centre": float(values.mean())},
    )
    np.testing.assert_array_equal(flat(applied(model, frame)), [2.0, 6.0])
    assert model.learned_params_ == {"centre": 4.0}


def test_an_explicit_parameter_beats_a_learned_one() -> None:
    frame = daily_frame({"a": [1.0, 3.0], "b": [5.0, 7.0]})
    model = CustomizedTransformer(
        transform_func=lambda values, centre: values.sum(axis=1) - centre,
        transform_func_params={"centre": 0.0},
        fit_func=lambda values: {"centre": 4.0},
    )
    np.testing.assert_array_equal(flat(applied(model, frame)), [6.0, 10.0])


def test_a_customized_transformer_needs_fitting_when_it_has_a_fit_func() -> None:
    model = CustomizedTransformer(
        transform_func=lambda values, centre: values.sum(axis=1) - centre,
        fit_func=lambda values: {"centre": 0.0},
    )
    with pytest.raises(RuntimeError, match="must be fitted"):
        model.transform(daily_frame({"a": [1.0], "b": [2.0]}))


def test_a_customized_transformer_rejects_a_non_dict_from_fit_func() -> None:
    model = CustomizedTransformer(
        transform_func=lambda values: values, fit_func=lambda values: 1.0
    )
    with pytest.raises(TypeError, match="must return a dict"):
        model.fit(daily_frame({"a": [1.0], "b": [2.0]}))


def test_a_customized_transformer_rejects_a_changed_row_count() -> None:
    model = CustomizedTransformer(transform_func=lambda values: values[:1, 0])
    with pytest.raises(ValueError, match="must have shape"):
        model.transform(daily_frame({"a": [1.0, 2.0], "b": [3.0, 4.0]}))
