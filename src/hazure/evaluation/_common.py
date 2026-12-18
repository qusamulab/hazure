"""Input validation, per-column dispatch and event matching for metrics."""

from __future__ import annotations

from typing import TYPE_CHECKING, Any, TypeVar

import numpy as np

from hazure._core import TimeSeries
from hazure.events import Events

if TYPE_CHECKING:
    from collections.abc import Callable

    from numpy.typing import NDArray


_Result = TypeVar("_Result")


def dispatch(
    y_true: Any,
    y_pred: Any,
    on_labels: Callable[[TimeSeries, TimeSeries], _Result],
    on_events: Callable[[Events, Events], _Result],
    *,
    guess_name: str = "y_pred",
) -> _Result | dict[str, _Result]:
    """Score matching inputs, passing each kernel one aligned pair at a time."""
    true_kind = _kind(y_true)
    pred_kind = _kind(y_pred)
    if true_kind != pred_kind:
        msg = (
            f"y_true is {true_kind} but {guess_name} is {pred_kind}. Both must "
            f"be label series, both Events (or lists of intervals), or both "
            f"dicts."
        )
        raise TypeError(msg)

    if true_kind == "mapping":
        _check_keys(set(y_true), set(y_pred), "key", guess_name)
        scores: dict[str, _Result] = {}
        for key in y_true:
            score = dispatch(
                y_true[key], y_pred[key], on_labels, on_events, guess_name=guess_name
            )
            if isinstance(score, dict):
                msg = (
                    f"Key {key!r} must hold a single anomaly type, but it "
                    f"expanded into {sorted(score)}. Pass a one-column label "
                    f"series, an Events, or a list of intervals."
                )
                raise TypeError(msg)
            scores[key] = score
        return scores

    if true_kind == "events":
        return on_events(Events.from_any(y_true), Events.from_any(y_pred))

    truth = TimeSeries.from_any(y_true)
    guess = TimeSeries.from_any(y_pred)
    multiple = truth.n_columns > 1 or guess.n_columns > 1
    if multiple:
        _check_keys(set(truth.columns), set(guess.columns), "column", guess_name)
    _check_axis(truth, guess)
    if multiple:
        return {
            name: on_labels(truth.select(name), guess.select(name))
            for name in truth.columns
        }
    return on_labels(truth, guess)


def _check_axis(truth: TimeSeries, guess: TimeSeries) -> None:
    """Check the whole frame once, computing the union only for diagnostics."""
    if not np.array_equal(truth.time, guess.time):
        count = np.union1d(truth.time, guess.time).size
        msg = (
            f"The two label series must share a time axis, but the union of "
            f"their axes has {count} timestamps where the series have "
            f"{truth.n_rows} and {guess.n_rows}. Reindex or resample them onto "
            f"one axis first."
        )
        raise ValueError(msg)


def _kind(value: Any) -> str:
    """Classify an input as ``mapping``, ``events`` or ``labels``."""
    if isinstance(value, dict):
        return "mapping"
    if isinstance(value, Events | list | tuple):
        return "events"
    return "labels"


def _check_keys(
    left: set[str], right: set[str], noun: str, guess_name: str = "y_pred"
) -> None:
    """Require both inputs to describe the same set of anomaly types."""
    if left != right:
        msg = (
            f"y_true and {guess_name} must describe the same {noun}s, but "
            f"{sorted(left ^ right)} appear in only one of them."
        )
        raise ValueError(msg)


def owning_event(truth: Events, overlap: Events) -> NDArray[np.intp]:
    """Say which true event each piece of an intersection belongs to.

    Parameters
    ----------
    truth
        The true events, sorted and disjoint as every ``Events`` is.
    overlap
        ``truth.intersect(...)``, so every piece lies inside exactly one true
        event.

    Returns
    -------
    numpy.ndarray
        Index into ``truth`` for each piece of ``overlap``, in the order the
        pieces come in. A piece can only belong to the last event that starts at
        or before it — the events do not overlap each other, so no earlier one is
        still open — which is what searchsorted-right minus one finds.
    """
    owner: NDArray[np.intp] = (
        np.searchsorted(truth.bounds[:, 0], overlap.bounds[:, 0], side="right") - 1
    )
    return owner
