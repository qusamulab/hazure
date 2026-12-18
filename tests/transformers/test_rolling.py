"""Rolling and adjacent-window aggregates."""

from __future__ import annotations

import numpy as np
import pytest

from hazure import TimeSeries
from hazure.transformers import (
    DoubleRollingAggregate,
    RollingAggregate,
)
from tests.transformers.helpers import (
    daily,
    daily_frame,
    flat,
)


def test_a_rolling_mean_averages_the_trailing_window() -> None:
    result = RollingAggregate(window=2).run(daily([1.0, 2.0, 3.0, 4.0, 5.0]))
    np.testing.assert_array_equal(flat(result), [np.nan, 1.5, 2.5, 3.5, 4.5])


def test_a_centred_rolling_window_looks_both_ways() -> None:
    result = RollingAggregate(window=3, center=True).run(daily([1.0, 2.0, 3.0, 4.0]))
    np.testing.assert_array_equal(flat(result), [np.nan, 2.0, 3.0, np.nan])


def test_min_periods_decides_how_much_data_a_result_needs() -> None:
    series = daily([1.0, 2.0, 3.0])
    lenient = RollingAggregate(window=3, min_periods=1).run(series)
    np.testing.assert_array_equal(flat(lenient), [1.0, 1.5, 2.0])
    strict = RollingAggregate(window=3).run(series)
    np.testing.assert_array_equal(flat(strict), [np.nan, np.nan, 2.0])


def test_a_duration_window_measures_the_window_in_time() -> None:
    result = RollingAggregate(window="2d", agg="sum").run(daily([1.0, 2.0, 3.0, 4.0]))
    np.testing.assert_array_equal(flat(result), [1.0, 3.0, 5.0, 7.0])


def test_closed_moves_the_window_boundary() -> None:
    series = daily([1.0, 2.0, 3.0, 4.0])
    trailing = RollingAggregate(window=2, agg="max").run(series)
    np.testing.assert_array_equal(flat(trailing), [np.nan, 2.0, 3.0, 4.0])
    exclusive = RollingAggregate(window=2, agg="max", closed="left").run(series)
    np.testing.assert_array_equal(flat(exclusive), [np.nan, np.nan, 2.0, 3.0])


def test_a_rolling_aggregate_keeps_the_column_name() -> None:
    frame = daily_frame({"sensor": [1.0, 2.0, 3.0]})
    assert RollingAggregate(window=2).run(frame).columns == ("sensor",)


def test_a_rolling_aggregate_needs_no_fitting() -> None:
    assert RollingAggregate(window=2).fitted


def test_an_all_missing_series_rolls_to_all_missing() -> None:
    result = RollingAggregate(window=2, agg="median").run(daily([np.nan] * 4))
    assert np.isnan(flat(result)).all()


def test_an_empty_series_rolls_to_an_empty_series() -> None:
    empty = TimeSeries.from_arrays(
        np.array([], dtype="datetime64[D]"), np.zeros((0, 1))
    )
    assert RollingAggregate(window=2).run(empty).n_rows == 0


# -- quantiles --------------------------------------------------------------


def test_a_single_quantile_gives_one_column() -> None:
    result = RollingAggregate(window=3, agg="quantile", agg_params={"q": 0.5}).run(
        daily([1.0, 2.0, 9.0, 4.0])
    )
    np.testing.assert_array_equal(flat(result), [np.nan, np.nan, 2.0, 4.0])


def test_a_list_of_quantiles_gives_one_column_per_quantile() -> None:
    result = RollingAggregate(
        window=3, agg="quantile", agg_params={"q": [0.0, 0.5, 1.0]}
    ).run(daily([1.0, 2.0, 9.0, 4.0]))
    assert result.columns == ("q0.0", "q0.5", "q1.0")
    np.testing.assert_array_equal(
        result.values[2:],
        [[1.0, 2.0, 9.0], [2.0, 4.0, 9.0]],
    )


def test_a_quantile_aggregation_without_a_quantile_is_reported() -> None:
    with pytest.raises(ValueError, match="needs a quantile"):
        RollingAggregate(window=2, agg="quantile").run(daily([1.0, 2.0]))


def test_an_empty_quantile_list_is_reported() -> None:
    with pytest.raises(ValueError, match="asks for no columns"):
        RollingAggregate(window=2, agg="quantile", agg_params={"q": []}).run(
            daily([1.0, 2.0])
        )


# -- histograms -------------------------------------------------------------


def test_a_histogram_counts_each_bin_of_each_window() -> None:
    result = RollingAggregate(
        window=2, agg="hist", agg_params={"bins": [0, 1, 2, 3]}
    ).run(daily([0.5, 1.5, 2.5, 0.5]))
    assert result.columns == ("[0, 1)", "[1, 2)", "[2, 3]")
    np.testing.assert_array_equal(
        result.values,
        [
            [np.nan, np.nan, np.nan],
            [1.0, 1.0, 0.0],
            [0.0, 1.0, 1.0],
            [1.0, 0.0, 1.0],
        ],
    )


def test_a_histogram_closes_its_last_bin_on_the_right() -> None:
    """An observation exactly on the top edge belongs to the last bin."""
    result = RollingAggregate(window=1, agg="hist", agg_params={"bins": [0, 1, 2]}).run(
        daily([2.0, 1.0, 0.0])
    )
    np.testing.assert_array_equal(result.values, [[0.0, 1.0], [0.0, 1.0], [1.0, 0.0]])


def test_a_histogram_ignores_observations_outside_the_bins() -> None:
    result = RollingAggregate(window=1, agg="hist", agg_params={"bins": [0, 1]}).run(
        daily([-5.0, 0.5, 99.0])
    )
    np.testing.assert_array_equal(flat(result), [0.0, 1.0, 0.0])


def test_a_bin_count_spans_the_observed_range() -> None:
    result = RollingAggregate(window=1, agg="hist", agg_params={"bins": 2}).run(
        daily([0.0, 1.0, 2.0])
    )
    assert result.columns == ("[0, 1)", "[1, 2]")
    np.testing.assert_array_equal(result.values, [[1.0, 0.0], [0.0, 1.0], [0.0, 1.0]])


def test_a_histogram_blanks_a_window_that_fails_min_periods() -> None:
    result = RollingAggregate(
        window=3, agg="hist", agg_params={"bins": [0, 10]}, min_periods=2
    ).run(daily([1.0, 2.0, 3.0]))
    np.testing.assert_array_equal(flat(result), [np.nan, 2.0, 3.0])


def test_a_histogram_without_bins_is_reported() -> None:
    with pytest.raises(ValueError, match="needs bins"):
        RollingAggregate(window=2, agg="hist").run(daily([1.0, 2.0]))


def test_histogram_bin_edges_must_increase() -> None:
    with pytest.raises(ValueError, match="strictly increasing"):
        RollingAggregate(window=2, agg="hist", agg_params={"bins": [0, 2, 1]}).run(
            daily([1.0, 2.0])
        )


def test_a_histogram_needs_at_least_two_edges() -> None:
    with pytest.raises(ValueError, match="at least 2 edges"):
        RollingAggregate(window=2, agg="hist", agg_params={"bins": [0]}).run(
            daily([1.0, 2.0])
        )


def test_a_histogram_needs_a_positive_bin_count() -> None:
    with pytest.raises(ValueError, match="bins must be at least 1"):
        RollingAggregate(window=2, agg="hist", agg_params={"bins": 0}).run(
            daily([1.0, 2.0])
        )


def test_bins_cannot_be_chosen_for_a_series_with_no_observations() -> None:
    with pytest.raises(ValueError, match="Cannot choose bins"):
        RollingAggregate(window=2, agg="hist", agg_params={"bins": 3}).run(
            daily([np.nan, np.nan, np.nan])
        )


# -- fan-out ----------------------------------------------------------------


def test_a_widening_rolling_aggregate_qualifies_its_column_names() -> None:
    frame = daily_frame({"a": [1.0, 2.0, 3.0], "b": [4.0, 5.0, 6.0]})
    result = RollingAggregate(
        window=2, agg="quantile", agg_params={"q": [0.5, 1.0]}
    ).run(frame)
    assert result.columns == ("a_q0.5", "a_q1.0", "b_q0.5", "b_q1.0")


def test_a_rolling_aggregate_fans_out_over_a_frame() -> None:
    frame = daily_frame({"a": [1.0, 3.0, 5.0], "b": [10.0, 30.0, 50.0]})
    result = RollingAggregate(window=2).run(frame)
    assert result.columns == ("a", "b")
    np.testing.assert_array_equal(
        result.values, [[np.nan, np.nan], [2.0, 20.0], [4.0, 40.0]]
    )


# ---------------------------------------------------------------------------
# DoubleRollingAggregate
# ---------------------------------------------------------------------------


def test_double_rolling_peaks_at_a_level_shift() -> None:
    result = DoubleRollingAggregate(window=2, diff="diff").run(
        daily([0.0, 0.0, 0.0, 5.0, 5.0, 5.0])
    )
    np.testing.assert_array_equal(flat(result), [np.nan, np.nan, 2.5, 5.0, 2.5, np.nan])
    assert int(np.nanargmax(flat(result))) == 3


def test_double_rolling_reports_at_the_window_end_when_not_centred() -> None:
    """The same numbers, moved to the last observation of the right window."""
    result = DoubleRollingAggregate(window=2, diff="diff", center=False).run(
        daily([0.0, 0.0, 0.0, 5.0, 5.0, 5.0])
    )
    np.testing.assert_array_equal(flat(result), [np.nan, np.nan, np.nan, 2.5, 5.0, 2.5])


def test_double_rolling_shifts_a_duration_window_to_its_end() -> None:
    result = DoubleRollingAggregate(window="2d", diff="diff", center=False).run(
        daily([0.0, 0.0, 0.0, 5.0, 5.0, 5.0])
    )
    np.testing.assert_array_equal(flat(result), [np.nan, np.nan, 0.0, 2.5, 5.0, 0.0])


def test_double_rolling_accepts_a_different_window_per_side() -> None:
    """A long left window describes normal; a short right one catches a blip."""
    values = np.zeros(8)
    values[6] = 10.0
    result = DoubleRollingAggregate(window=(4, 1), agg="mean", diff="diff").run(
        daily(values)
    )
    assert int(np.nanargmax(flat(result))) == 6
    assert flat(result)[6] == 10.0


def test_double_rolling_accepts_a_different_aggregation_per_side() -> None:
    result = DoubleRollingAggregate(window=2, agg=("min", "max"), diff="diff").run(
        daily([1.0, 2.0, 3.0, 4.0])
    )
    np.testing.assert_array_equal(flat(result), [np.nan, np.nan, 3.0, np.nan])


def test_double_rolling_accepts_min_periods_per_side() -> None:
    result = DoubleRollingAggregate(
        window=3, agg="mean", min_periods=(1, 3), diff="diff"
    ).run(daily([0.0, 0.0, 3.0, 3.0, 3.0]))
    np.testing.assert_array_equal(flat(result), [np.nan, 2.0, 3.0, np.nan, np.nan])


def test_double_rolling_shares_one_quantile_between_the_sides() -> None:
    result = DoubleRollingAggregate(
        window=2, agg="quantile", agg_params={"q": 1.0}, diff="diff"
    ).run(daily([1.0, 2.0, 3.0, 4.0]))
    np.testing.assert_array_equal(flat(result), [np.nan, np.nan, 2.0, np.nan])


def test_double_rolling_rejects_a_vector_aggregation() -> None:
    with pytest.raises(ValueError, match="returns a vector per window"):
        DoubleRollingAggregate(window=2, agg="hist", agg_params={"bins": [0, 1]}).run(
            daily([1.0, 2.0])
        )


def test_double_rolling_rejects_several_quantiles() -> None:
    with pytest.raises(ValueError, match="several quantiles"):
        DoubleRollingAggregate(
            window=2, agg="quantile", agg_params={"q": [0.1, 0.9]}
        ).run(daily([1.0, 2.0]))


def test_double_rolling_rejects_disagreeing_quantiles() -> None:
    with pytest.raises(ValueError, match="different quantiles"):
        DoubleRollingAggregate(
            window=2,
            agg="quantile",
            agg_params=({"q": 0.1}, {"q": 0.9}),
        ).run(daily([1.0, 2.0]))


def test_double_rolling_needs_a_quantile_for_a_quantile_aggregation() -> None:
    with pytest.raises(ValueError, match="on the left window needs a quantile"):
        DoubleRollingAggregate(window=2, agg="quantile").run(daily([1.0, 2.0]))


def test_double_rolling_rejects_a_tuple_that_is_not_a_pair() -> None:
    with pytest.raises(ValueError, match="left, right"):
        DoubleRollingAggregate(window=2, agg=("min", "max", "mean")).run(  # type: ignore[arg-type]
            daily([1.0, 2.0])
        )


def test_clone_preserves_the_diff_parameter() -> None:
    """``diff`` is a constructor parameter, so get_params and clone carry it."""
    original = DoubleRollingAggregate(window=2, diff="rel_diff")
    assert original.get_params()["diff"] == "rel_diff"

    copy = original.clone()
    assert copy.diff == "rel_diff"

    series = daily([2.0, 2.0, 8.0, 8.0])
    np.testing.assert_array_equal(flat(copy.run(series)), flat(original.run(series)))
    # And the parameter actually changes the answer, so carrying it matters.
    magnitude = DoubleRollingAggregate(window=2, diff="l1").run(series)
    assert not np.allclose(
        flat(copy.run(series))[2:3], flat(magnitude)[2:3], equal_nan=True
    )
