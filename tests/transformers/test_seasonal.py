"""Seasonal decomposition."""

from __future__ import annotations

import numpy as np
import pytest

from hazure import TimeSeries
from hazure.transformers import (
    SeasonalDecomposition,
)
from tests.transformers.helpers import (
    PROFILE,
    applied,
    daily,
    flat,
)


def test_seasonal_decomposition_recovers_a_planted_profile_exactly() -> None:
    model = SeasonalDecomposition(period=4).fit(daily(np.tile(PROFILE, 6)))
    assert model.period_ == 4
    np.testing.assert_array_equal(model.seasonal_, PROFILE)


def test_a_pure_cycle_leaves_no_residual() -> None:
    series = daily(np.tile(PROFILE, 6))
    residual = applied(SeasonalDecomposition(period=4), series)
    np.testing.assert_allclose(flat(residual), np.zeros(24))


def test_the_seasonal_profile_carries_the_level_without_a_trend() -> None:
    """With trend=False there is nowhere else for the level to live."""
    model = SeasonalDecomposition(period=4).fit(daily(np.tile(PROFILE + 10.0, 6)))
    np.testing.assert_array_equal(model.seasonal_, PROFILE + 10.0)


def test_seasonal_decomposition_flags_a_planted_anomaly() -> None:
    values = np.tile(PROFILE, 6)
    values[13] += 5.0
    residual = applied(SeasonalDecomposition(period=4), daily(values))
    assert int(np.nanargmax(np.abs(flat(residual)))) == 13


def test_seasonal_decomposition_returns_the_seasonal_component() -> None:
    series = daily(np.tile(PROFILE, 6))
    seasonal = applied(SeasonalDecomposition(period=4, component="seasonal"), series)
    np.testing.assert_array_equal(flat(seasonal), np.tile(PROFILE, 6))


def test_a_trend_is_recovered_by_the_centred_moving_average() -> None:
    values = 0.5 * np.arange(24) + np.tile(PROFILE, 6)
    series = daily(values)
    trend = applied(
        SeasonalDecomposition(period=4, trend=True, component="trend"), series
    )
    # A cycle-wide average cancels the cycle, leaving the straight line, and
    # cannot be centred on the two observations at either end.
    np.testing.assert_allclose(flat(trend)[2:22], 0.5 * np.arange(2, 22))
    assert np.isnan(flat(trend)[[0, 1, 22, 23]]).all()


def test_removing_a_trend_leaves_a_zero_centred_profile() -> None:
    values = 0.5 * np.arange(24) + np.tile(PROFILE, 6)
    model = SeasonalDecomposition(period=4, trend=True).fit(daily(values))
    np.testing.assert_allclose(model.seasonal_, PROFILE)
    residual = flat(model.run(daily(values)))
    np.testing.assert_allclose(residual[2:22], np.zeros(20))
    assert np.isnan(residual[[0, 1, 22, 23]]).all()


def test_seasonal_decomposition_detects_a_known_period() -> None:
    cycle = np.sin(2 * np.pi * np.arange(120) / 12)
    assert SeasonalDecomposition().fit(daily(cycle)).period_ == 12


def test_seasonal_decomposition_detects_a_short_period() -> None:
    assert SeasonalDecomposition().fit(daily(np.tile(PROFILE, 30))).period_ == 4


def test_a_window_far_after_training_is_still_in_phase() -> None:
    """The phase comes from arithmetic on the timestamps, not from a search."""
    model = SeasonalDecomposition(period=4).fit(daily(np.tile(PROFILE, 6)))
    offset = int(
        (np.datetime64("2030-01-01") - np.datetime64("2024-01-01")).astype(int)
    )
    future = daily(PROFILE[(offset + np.arange(8)) % 4], start="2030-01-01")
    np.testing.assert_allclose(flat(model.run(future)), np.zeros(8))


def test_a_window_before_training_is_still_in_phase() -> None:
    model = SeasonalDecomposition(period=4).fit(daily(np.tile(PROFILE, 6)))
    offset = int(
        (np.datetime64("2020-01-01") - np.datetime64("2024-01-01")).astype(int)
    )
    past = daily(PROFILE[(offset + np.arange(8)) % 4], start="2020-01-01")
    np.testing.assert_allclose(flat(model.run(past)), np.zeros(8))


def test_an_out_of_phase_window_is_rejected() -> None:
    model = SeasonalDecomposition(period=4).fit(daily(np.tile(PROFILE, 6)))
    shifted = TimeSeries.from_arrays(
        np.datetime64("2024-02-01T12") + np.arange(8) * np.timedelta64(1, "D"),
        np.tile(PROFILE, 2),
    )
    with pytest.raises(ValueError, match="out of phase with training"):
        model.run(shifted)


def test_a_differently_sampled_window_is_rejected() -> None:
    model = SeasonalDecomposition(period=4).fit(daily(np.tile(PROFILE, 6)))
    hourly = TimeSeries.from_arrays(
        np.datetime64("2024-01-01") + np.arange(8) * np.timedelta64(1, "h"),
        np.tile(PROFILE, 2),
    )
    with pytest.raises(ValueError, match="sampled every"):
        model.run(hourly)


def test_seasonal_decomposition_needs_a_regular_time_axis() -> None:
    irregular = TimeSeries.from_arrays(
        np.array(
            ["2024-01-01", "2024-01-02", "2024-01-05", "2024-01-06"],
            dtype="datetime64[D]",
        ),
        np.tile(PROFILE, 1),
    )
    with pytest.raises(ValueError, match="needs a regular time axis"):
        SeasonalDecomposition(period=2).fit(irregular)


def test_seasonal_decomposition_rejects_an_unknown_component() -> None:
    with pytest.raises(ValueError, match="Unknown component"):
        SeasonalDecomposition(period=4, component="noise").fit(  # type: ignore[arg-type]
            daily(np.tile(PROFILE, 6))
        )


def test_a_trend_cannot_be_returned_if_it_was_never_estimated() -> None:
    with pytest.raises(ValueError, match="nothing to return while trend=False"):
        SeasonalDecomposition(period=4, component="trend").fit(
            daily(np.tile(PROFILE, 6))
        )


def test_seasonal_decomposition_needs_two_full_cycles() -> None:
    with pytest.raises(ValueError, match="at least two full cycles"):
        SeasonalDecomposition(period=4).fit(daily([1.0, 2.0, 3.0, 4.0, 5.0]))


def test_a_period_below_two_is_rejected() -> None:
    with pytest.raises(ValueError, match="at least 2 observations"):
        SeasonalDecomposition(period=1).fit(daily(np.tile(PROFILE, 6)))


def test_a_constant_series_has_no_period_to_detect() -> None:
    with pytest.raises(ValueError, match="constant"):
        SeasonalDecomposition().fit(daily(np.zeros(20)))


def test_a_series_without_a_cycle_has_no_period_to_detect() -> None:
    """A ramp autocorrelates strongly but never peaks, so nothing is claimed."""
    with pytest.raises(ValueError, match="No autocorrelation peak"):
        SeasonalDecomposition().fit(daily(np.arange(40.0)))


def test_period_detection_needs_a_few_observations() -> None:
    with pytest.raises(ValueError, match="at least 4 observations"):
        SeasonalDecomposition().fit(daily([1.0, 2.0, 3.0]))


def test_a_phase_with_no_training_observation_is_reported() -> None:
    values = np.tile(PROFILE, 3).astype(float)
    values[1::4] = np.nan
    with pytest.raises(ValueError, match=r"Phases \[1\]"):
        SeasonalDecomposition(period=4).fit(daily(values))
