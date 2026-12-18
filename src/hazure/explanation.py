"""Inspect the actual computations behind a fitted model's verdict."""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import TYPE_CHECKING, Any

import numpy as np

from hazure._core import Component, Detector, TimeSeries
from hazure._core.fanout import column_inputs, join_columns, resolve_input
from hazure._core.time import _timestamp_to_ns
from hazure.compose import Graph, Pipeline
from hazure.scorers import AsScorer
from hazure.transformers import PcaColumnError, PcaReconstructionError

if TYPE_CHECKING:
    from collections.abc import Callable

    from hazure._core.component import OutputKind

__all__ = ["Explanation", "explain"]


@dataclass(frozen=True)
class Explanation:
    """A tree of outputs from the model that actually made the prediction.

    Attributes
    ----------
    output
        This model's result as a TimeSeries, matching ``model.run(data)``.
    kind
        Whether output is labels, scores or a transformed series.
    scores
        A detector's pre-threshold scores, or a scorer's own output. Other
        components leave this None; inspect their steps instead.
    contributions
        Squared per-column reconstruction residuals for PCA error models,
        propagated through AsScorer and Detector. They sum to the PCA score.
        Generic models leave this None rather than invent an attribution.
    steps
        Named child explanations: pipeline steps, graph nodes, detector score
        and threshold, or independently fitted input columns.

    Notes
    -----
    PCA contributions locate a broken relationship; they do not identify a
    causal culprit. Their units are squared input units. After feature
    transformations, contributions describe the transformed columns.
    """

    output: TimeSeries
    kind: OutputKind
    scores: TimeSeries | None = None
    contributions: TimeSeries | None = None
    steps: dict[str, Explanation] = field(default_factory=dict)

    def at(self, time: Any) -> dict[str, Any]:
        """Return this tree's named values at one timestamp.

        Accept the same timestamp forms as Stream.update. Raise KeyError if
        the timestamp is absent from the final output. Child values unavailable
        at that timestamp are None. Unknown numbers remain NaN.
        """
        stamp = _timestamp_to_ns(time)
        if _row(self.output, stamp) is None:
            raise KeyError(f"No prediction at {time!r}.")
        return self._snapshot(stamp)

    def _snapshot(self, stamp: int) -> dict[str, Any]:
        """Render a row without losing the hierarchy or claiming causality."""
        return {
            "kind": self.kind,
            "output": _row(self.output, stamp),
            "scores": _row(self.scores, stamp),
            "contributions": _row(self.contributions, stamp),
            "steps": {name: step._snapshot(stamp) for name, step in self.steps.items()},
        }


def explain(model: Component, data: Any) -> Explanation:
    """Trace a fitted detector, pipeline, graph or other component.

    Parameters
    ----------
    model
        Component to inspect, already fitted when training is required. No
        surrogate model is trained and no component is refitted.
    data
        Input accepted by :class:`~hazure.TimeSeries`.

    Returns
    -------
    Explanation
        Actual scores, verdicts and intermediate series, plus exact PCA error
        contributions when available. ``at(timestamp)`` inspects one decision.

    Notes
    -----
    This executes the component on the supplied data. Custom components retain
    their normal run-time behaviour, including any side effects they implement.

    Examples
    --------
    >>> from hazure.detectors import limits
    >>> ts = TimeSeries.from_arrays(np.arange(3), [1, 9, 1])
    >>> detail = explain(limits(high=5), ts)
    >>> detail.at(1)["output"]
    {'value': 1.0}
    >>> detail.at(1)["scores"]
    {'value': 9.0}
    """
    if not isinstance(model, Component):
        raise TypeError("explain needs a hazure component.")
    return _trace(model, TimeSeries.from_any(data))


def _trace(model: Component, ts: TimeSeries) -> Explanation:
    """Follow the same composition and column routing as component execution."""
    if not model.fitted:
        raise RuntimeError(f"{type(model).__name__} must be fitted before explanation.")
    model, ts = resolve_input(model, ts)
    if not model.is_multivariate and not ts.is_univariate:
        return _trace_columns(model, ts)
    if isinstance(model, Graph | Pipeline | Detector):
        return _trace_steps(model, ts)
    if isinstance(model, AsScorer) and not (model.is_trainable and not model.trained_):
        child = _trace(model.transformer, ts)
        return Explanation(
            child.output,
            "score",
            child.output,
            child.contributions,
            {"transformer": child},
        )
    output = model.run(ts)
    contributions = None
    if isinstance(model, PcaReconstructionError | PcaColumnError):
        contributions = ts.wrap(model._column_error(ts))
    return Explanation(
        output,
        model.output_kind,
        output if model.output_kind == "score" else None,
        contributions,
    )


def _trace_steps(model: Graph | Pipeline | Detector, ts: TimeSeries) -> Explanation:
    """Record children while the model itself chooses their inputs and order."""
    steps: dict[str, Explanation] = {}

    def visit(name: str, component: Component, incoming: TimeSeries) -> TimeSeries:
        steps[name] = _trace(component, incoming)
        return steps[name].output

    output = model._execute(ts, visit)
    if isinstance(model, Detector):
        score = steps.get("score")
        return Explanation(
            output,
            "labels",
            scores=ts if score is None else score.output,
            contributions=None if score is None else score.contributions,
            steps=steps,
        )
    return Explanation(
        output,
        model.output_kind,
        scores=output if model.output_kind == "score" else None,
        steps=steps,
    )


def _trace_columns(model: Component, ts: TimeSeries) -> Explanation:
    """Use the same per-column models and output names as Component.run."""
    parts = {
        name: _trace(child, column) for name, child, column in column_inputs(model, ts)
    }

    def optional(get: Callable[[Explanation], TimeSeries | None]) -> TimeSeries | None:
        """Combine diagnostics only if every column supplies them."""
        pieces = []
        for name, part in parts.items():
            series = get(part)
            if series is None:
                return None
            pieces.append((name, series))
        return join_columns(pieces)

    return Explanation(
        join_columns((name, part.output) for name, part in parts.items()),
        model.output_kind,
        scores=optional(lambda part: part.scores),
        contributions=optional(lambda part: part.contributions),
        steps=parts,
    )


def _row(series: TimeSeries | None, stamp: int) -> dict[str, float] | None:
    """Read a timestamp without silently selecting a neighbouring observation."""
    if series is None:
        return None
    position = int(np.searchsorted(series.time, stamp))
    if position == series.n_rows or series.time[position] != stamp:
        return None
    return {
        name: float(series.values[position, i]) for i, name in enumerate(series.columns)
    }
