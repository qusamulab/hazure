"""Threshold-free ranking metrics."""

from __future__ import annotations

import math
from typing import Any

import numpy as np
import pytest

from hazure.evaluation import (
    average_precision,
    roc_auc,
)
from hazure.events import Events
from tests.evaluation.helpers import hourly, labels, two_column
from tests.helpers import BACKENDS, make_native


def sklearn_metrics() -> tuple[Any, Any]:
    """The two scikit-learn functions to cross-check against.

    scikit-learn is the ``sklearn`` extra rather than a bare dev dependency, the
    same as statsmodels, so these tests skip themselves when it is absent.
    """
    pytest.importorskip("sklearn")
    from sklearn.metrics import average_precision_score, roc_auc_score

    return average_precision_score, roc_auc_score


def test_a_perfectly_separating_score_ranks_perfectly() -> None:
    truth = labels([0, 0, 1, 1])
    scores = hourly([0.1, 0.2, 0.8, 0.9])
    assert average_precision(truth, scores) == 1.0
    assert roc_auc(truth, scores) == 1.0


def test_an_inverted_score_is_zero_for_the_roc_but_not_for_average_precision() -> None:
    truth = labels([0, 0, 0, 1, 1])
    scores = hourly([0.9, 0.8, 0.7, 0.2, 0.1])
    assert roc_auc(truth, scores) == 0.0
    # Sweeping thresholds downwards, the two positives are only reached last, at
    # precision 1/4 and 2/5. Average precision averages those, so the worst
    # possible ranking is the base-rate-ish 0.325, never 0.0.
    assert average_precision(truth, scores) == pytest.approx((1 / 4 + 2 / 5) / 2)


def test_a_score_that_ties_everything_is_worth_a_coin_toss() -> None:
    truth = labels([0, 0, 1, 1])
    tied = hourly([0.5, 0.5, 0.5, 0.5])
    # One threshold, one point: precision is the base rate at full recall, and
    # the ROC is the diagonal through the single tied block.
    assert average_precision(truth, tied) == 0.5
    assert roc_auc(truth, tied) == 0.5


def test_ties_are_scored_as_half_a_win_each() -> None:
    # One anomaly ranked top, the other tied with a normal sample: three winning
    # pairs out of four, plus half of the one tie -> 3.5/4.
    truth = labels([0, 0, 1, 1])
    assert roc_auc(truth, hourly([0.5, 0.1, 0.5, 0.9])) == 0.875


def test_ranking_metrics_agree_with_sklearn_on_a_clean_case() -> None:
    sk_average_precision, sk_roc_auc = sklearn_metrics()
    flags = [0.0, 0.0, 0.0, 1.0, 1.0, 0.0, 1.0, 0.0]
    values = [0.1, 0.0, 0.3, 0.95, 0.9, 0.2, 0.8, 0.05]
    assert average_precision(labels(flags), hourly(values)) == pytest.approx(
        sk_average_precision(flags, values)
    )
    assert roc_auc(labels(flags), hourly(values)) == pytest.approx(
        sk_roc_auc(flags, values)
    )


def test_ranking_metrics_agree_with_sklearn_on_a_random_case() -> None:
    sk_average_precision, sk_roc_auc = sklearn_metrics()
    rng = np.random.default_rng(11)
    flags = rng.integers(0, 2, size=250).astype(float)
    values = rng.normal(size=250)
    assert average_precision(
        labels(list(flags)), hourly(list(values))
    ) == pytest.approx(sk_average_precision(flags, values))
    assert roc_auc(labels(list(flags)), hourly(list(values))) == pytest.approx(
        sk_roc_auc(flags, values)
    )


def test_ranking_metrics_agree_with_sklearn_when_scores_are_heavily_tied() -> None:
    # Four distinct score values over 300 samples, so every threshold cuts a
    # large tied block. This is the case an arbitrary tie-break gets wrong.
    sk_average_precision, sk_roc_auc = sklearn_metrics()
    rng = np.random.default_rng(3)
    flags = rng.integers(0, 2, size=300).astype(float)
    values = rng.integers(0, 4, size=300).astype(float)
    assert average_precision(
        labels(list(flags)), hourly(list(values))
    ) == pytest.approx(sk_average_precision(flags, values))
    assert roc_auc(labels(list(flags)), hourly(list(values))) == pytest.approx(
        sk_roc_auc(flags, values)
    )


def test_ranking_metrics_agree_with_sklearn_when_anomalies_are_rare_and_tied() -> None:
    sk_average_precision, sk_roc_auc = sklearn_metrics()
    rng = np.random.default_rng(7)
    flags = np.zeros(200)
    flags[[13, 88, 150]] = 1.0
    values = np.round(rng.normal(size=200), 1)
    assert average_precision(
        labels(list(flags)), hourly(list(values))
    ) == pytest.approx(sk_average_precision(flags, values))
    assert roc_auc(labels(list(flags)), hourly(list(values))) == pytest.approx(
        sk_roc_auc(flags, values)
    )


def test_a_nan_score_is_dropped_rather_than_ranked_last() -> None:
    # The unscored sample is a true anomaly. Dropped, the rest of the ranking is
    # perfect; ranked last it would be the worst possible entry.
    truth = labels([1, 0, 1])
    dropped = average_precision(truth, hourly([np.nan, 0.1, 0.9]))
    lowest = average_precision(truth, hourly([-1e9, 0.1, 0.9]))
    assert dropped == 1.0
    assert lowest == pytest.approx((1 / 1 + 2 / 3) / 2)
    assert roc_auc(truth, hourly([np.nan, 0.1, 0.9])) == 1.0
    assert roc_auc(truth, hourly([-1e9, 0.1, 0.9])) == 0.5


def test_ranking_metrics_read_nan_truth_as_normal() -> None:
    # Same rule as the point-based metrics: unknown never invents a positive.
    scores = hourly([0.9, 0.5, 0.1])
    assert average_precision(labels([1, np.nan, 0]), scores) == average_precision(
        labels([1, 0, 0]), scores
    )
    assert roc_auc(labels([1, np.nan, 0]), scores) == roc_auc(labels([1, 0, 0]), scores)


def test_ranking_metrics_are_undefined_without_both_classes() -> None:
    scores = hourly([0.1, 0.5, 0.9])
    assert math.isnan(float(average_precision(labels([0, 0, 0]), scores)))
    assert math.isnan(float(roc_auc(labels([0, 0, 0]), scores)))
    assert math.isnan(float(average_precision(labels([1, 1, 1]), scores)))
    assert math.isnan(float(roc_auc(labels([1, 1, 1]), scores)))


def test_ranking_metrics_are_undefined_when_no_score_can_be_ranked() -> None:
    unscored = hourly([np.nan, np.nan, np.nan])
    assert math.isnan(float(average_precision(labels([0, 1, 1]), unscored)))
    assert math.isnan(float(roc_auc(labels([0, 1, 1]), unscored)))
    # Dropping the unscored rows can leave one class behind, which is undefined
    # for the same reason.
    assert math.isnan(float(roc_auc(labels([0, 1, 1]), hourly([np.nan, 0.4, 0.6]))))


def test_ranking_metrics_score_a_dict_key_by_key() -> None:
    truth = {"a": labels([0, 0, 1, 1]), "b": labels([0, 0, 1, 1])}
    scores = {
        "a": hourly([0.1, 0.2, 0.8, 0.9]),
        "b": hourly([0.9, 0.8, 0.2, 0.1]),
    }
    assert roc_auc(truth, scores) == {"a": 1.0, "b": 0.0}
    inverted = average_precision(truth, scores)
    assert isinstance(inverted, dict)
    assert inverted["a"] == 1.0
    assert inverted["b"] == pytest.approx((1 / 3 + 2 / 4) / 2)


def test_ranking_metrics_score_a_frame_column_by_column() -> None:
    truth = two_column([0, 0, 1, 1], [0, 0, 1, 1])
    scores = two_column([0.1, 0.2, 0.8, 0.9], [0.9, 0.8, 0.2, 0.1])
    assert roc_auc(truth, scores) == {"a": 1.0, "b": 0.0}


@pytest.mark.parametrize("backend", BACKENDS)
def test_ranking_metrics_give_the_same_number_on_every_backend(backend: str) -> None:
    truth = make_native(backend, [0.0, 0.0, 1.0, 1.0])
    scores = make_native(backend, [0.1, 0.4, 0.3, 0.9])
    # Ranked 0.9, 0.4, 0.3, 0.1: one negative outranks one positive.
    assert roc_auc(truth, scores) == 0.75
    assert average_precision(truth, scores) == pytest.approx((1 / 1 + 2 / 3) / 2)


def test_ranking_metrics_reject_event_input() -> None:
    with pytest.raises(TypeError, match="sample-based only"):
        roc_auc([(0, 100)], [(0, 100)])
    with pytest.raises(TypeError, match="sample-based only"):
        average_precision(Events.from_bounds([[0, 10]]), Events.from_bounds([[0, 10]]))


def test_ranking_metrics_reject_mismatched_time_axes() -> None:
    with pytest.raises(ValueError, match="must share a time axis"):
        roc_auc(labels([1, 0, 0]), hourly([0.1, 0.2, 0.3], start="2024-02-01"))


def test_ranking_metrics_name_the_score_argument_in_their_errors() -> None:
    with pytest.raises(TypeError, match="y_true is labels but scores is mapping"):
        roc_auc(labels([1, 0]), {"a": hourly([0.1, 0.2])})
