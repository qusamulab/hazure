"""Detection delays and their summaries."""

from __future__ import annotations

import math

import numpy as np
import pytest

from hazure.evaluation import (
    detection_delay,
    detection_delays,
)
from tests.evaluation.helpers import HOUR, labels, two_column


def test_a_planted_delay_is_the_exact_nanosecond_gap() -> None:
    # A five-hour outage opening at 01:00, first flagged at 04:00: three hours,
    # to the nanosecond, and not the four hours of overlap that follow.
    truth = labels([0, 1, 1, 1, 1, 1, 0, 0])
    guess = labels([0, 0, 0, 0, 1, 1, 0, 0])
    delays = detection_delays(truth, guess)
    assert isinstance(delays, np.ndarray)
    assert delays.tolist() == [3 * HOUR]
    assert detection_delay(truth, guess) == 3.0 * HOUR


def test_a_delay_is_measured_from_the_start_of_the_whole_outage() -> None:
    # Consecutive flags are one event, so the run's first sample is the start:
    # flagging the last hour of a six-hour outage is five hours late, not zero.
    truth = labels([1, 1, 1, 1, 1, 1, 0])
    guess = labels([0, 0, 0, 0, 0, 1, 0])
    assert detection_delay(truth, guess) == 5.0 * HOUR


def test_one_delay_comes_back_per_true_event_in_event_order() -> None:
    truth = [(0, 100), (200, 300), (400, 500)]
    guess = [(10, 20), (250, 260), (490, 495)]
    delays = detection_delays(truth, guess)
    assert isinstance(delays, np.ndarray)
    assert delays.tolist() == [10.0, 50.0, 90.0]


def test_an_undetected_event_has_no_delay_rather_than_a_large_one() -> None:
    delays = detection_delays([(0, 100), (200, 300)], [(50, 60)])
    assert isinstance(delays, np.ndarray)
    assert delays[0] == 50.0
    assert math.isnan(delays[1])
    # The missed event is left out of the reduction, not counted as zero and not
    # counted as the event's own duration.
    assert detection_delay([(0, 100), (200, 300)], [(50, 60)]) == 50.0


def test_a_delay_is_undefined_when_nothing_at_all_was_detected() -> None:
    assert math.isnan(float(detection_delay([(0, 100)], [(200, 300)])))
    assert math.isnan(float(detection_delay([(0, 100)], [])))


def test_a_delay_is_undefined_when_there_were_no_events_to_detect() -> None:
    delays = detection_delays([], [(0, 10)])
    assert isinstance(delays, np.ndarray)
    assert delays.size == 0
    assert math.isnan(float(detection_delay([], [(0, 10)])))


def test_an_alert_opening_before_the_event_is_not_early_but_zero() -> None:
    # Firing at 00:00 for an outage that starts at 02:00 is a false positive that
    # happens to run into it; the delay clamps to 0 rather than going negative.
    truth = labels([0, 0, 1, 1, 0])
    guess = labels([1, 1, 1, 0, 0])
    delays = detection_delays(truth, guess)
    assert isinstance(delays, np.ndarray)
    assert delays.tolist() == [0.0]
    assert detection_delay(truth, guess) == 0.0


def test_an_instantaneous_event_is_detected_with_no_delay() -> None:
    assert detection_delay([5], [(0, 10)]) == 0.0


@pytest.mark.parametrize(
    ("statistic", "expected"),
    [("mean", 50.0), ("median", 50.0), ("max", 90.0)],
)
def test_each_statistic_reduces_the_detected_delays(
    statistic: str, expected: float
) -> None:
    # Delays of 10, 50 and 90 ns, plus one event nobody found.
    truth = [(0, 100), (200, 300), (400, 500), (600, 700)]
    guess = [(10, 20), (250, 260), (490, 495)]
    assert detection_delay(truth, guess, statistic=statistic) == expected


def test_an_unknown_statistic_is_rejected() -> None:
    with pytest.raises(ValueError, match="statistic must be one of"):
        detection_delay([(0, 100)], [(0, 100)], statistic="p95")


def test_delays_are_computed_key_by_key_for_a_dict() -> None:
    truth = {"spike": [(0, 100)], "shift": [(0, 100)]}
    guess = {"spike": [(50, 60)], "shift": [(200, 300)]}
    delays = detection_delays(truth, guess)
    assert isinstance(delays, dict)
    assert delays["spike"].tolist() == [50.0]
    assert math.isnan(delays["shift"][0])
    summary = detection_delay(truth, guess)
    assert isinstance(summary, dict)
    assert summary["spike"] == 50.0
    assert math.isnan(summary["shift"])


def test_delays_are_computed_column_by_column_for_a_frame() -> None:
    truth = two_column([0, 1, 1, 0], [1, 1, 0, 0])
    guess = two_column([0, 0, 1, 0], [1, 0, 0, 0])
    assert detection_delay(truth, guess) == {"a": float(HOUR), "b": 0.0}


def test_delays_reject_mismatched_time_axes() -> None:
    truth = labels([1, 1, 0])
    guess = labels([1, 1, 0], start="2024-01-02")
    with pytest.raises(ValueError, match="must share a time axis"):
        detection_delays(truth, guess)


def test_delays_reject_mixing_events_with_labels() -> None:
    with pytest.raises(TypeError, match="y_true is events but y_pred is labels"):
        detection_delay([(0, 10)], labels([1, 0, 0]))
